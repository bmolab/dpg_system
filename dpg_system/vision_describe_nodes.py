import os
import shutil
import threading
import traceback
import numpy as np
from PIL import Image
from dpg_system.node import Node
from dpg_system.conversion_utils import *

# Allow MPS to use all available memory instead of capping at ~36 GiB
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '0.0')


def register_vision_describe_nodes():
    Node.app.register_node('vision_describe', MoondreamDescribeNode.factory)
    Node.app.register_node('vision_describe_smol', SmolVLMDescribeNode.factory)
    Node.app.register_node('vision_describe_qwen', QwenVLDescribeNode.factory)
    Node.app.register_node('vision_describe_gemma', GemmaVLDescribeNode.factory)
    Node.app.register_node('vision_describe_mlx', MLXVisionDescribeNode.factory)


# ═══════════════════════════════════════════════════════════════════════════════
#  Base class — shared threading, image prep, and execute logic
# ═══════════════════════════════════════════════════════════════════════════════

class VisionDescribeBase(Node):
    """
    Abstract base for vision description nodes.  Subclasses implement
    _load_model() and _run_inference() for their specific VLM backend.

    Common features:
      • background worker thread with drop-frame strategy
      • image downscaling / RGBA→RGB
      • device auto-detection (CUDA → MPS → CPU)
    """

    # Subclasses MUST define their own class-level singletons:
    #   _model, _processor, _model_loaded, _model_lock, _device

    # ------------------------------------------------------------------ init
    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        # --- inputs ---
        self.image_input = self.add_input('image', triggers_execution=True)
        self.prompt_input = self.add_input(
            'prompt', widget_type='text_input',
            default_value='Describe this scene concisely.',
        )
        self.max_tokens_input = self.add_input(
            'max_tokens', widget_type='drag_int',
            default_value=150, min=16, max=1024,
        )
        self.max_image_dim_input = self.add_input(
            'max_image_dim', widget_type='drag_int',
            default_value=384, min=128, max=1024,
        )

        # --- outputs ---
        self.description_output = self.add_output('description')

        # --- options ---
        self.device_option = self.add_option(
            'device', widget_type='combo', default_value='auto',
        )
        self.device_option.widget.combo_items = ['auto', 'cpu', 'mps', 'cuda']

        # Subclass hook — add model-specific options
        self._add_options()

        # --- threading state ---
        self._pending_frame = None
        self._pending_lock = threading.Lock()
        self._worker_event = threading.Event()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True
        )
        self._worker_thread.start()

    # ---------------------------------------------- subclass hooks (override)
    def _add_options(self):
        """Override to add model-specific options (mode, model size, etc.)."""
        pass

    def _load_model(self, device, dtype):
        """Load the model/processor into cls._model. Must set cls._model_loaded = True."""
        raise NotImplementedError

    def _run_inference(self, pil_image, prompt, max_tokens):
        """Run inference and return the description string."""
        raise NotImplementedError

    def _get_extra_params(self):
        """Return dict of model-specific params from options (for execute)."""
        return {}

    # --------------------------------------------------------- device helpers
    @classmethod
    def _detect_device(cls, requested_device='auto'):
        import torch
        if requested_device == 'auto':
            if torch.cuda.is_available():
                cls._device = 'cuda'
                return torch.float16
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                cls._device = 'mps'
                return torch.float16
            else:
                cls._device = 'cpu'
                return torch.float32
        else:
            cls._device = requested_device
            if requested_device == 'cuda':
                return torch.float16
            elif requested_device == 'mps':
                return torch.float16
            else:
                return torch.float32

    # --------------------------------------------------------- image helpers
    @staticmethod
    def _prepare_image(image_array, max_dim):
        """Downscale numpy image and convert to PIL."""
        if image_array.ndim not in (2, 3) or image_array.size == 0:
            return None
        if image_array.ndim == 3 and image_array.shape[2] == 4:
            image_array = image_array[:, :, :3]
        if image_array.dtype != np.uint8:
            if image_array.max() <= 1.0:
                image_array = (image_array * 255).astype(np.uint8)
            else:
                image_array = image_array.astype(np.uint8)

        pil_image = Image.fromarray(image_array)

        w, h = pil_image.size
        if w == 0 or h == 0:
            return None
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)

        return pil_image

    # ------------------------------------------------------- execute (UI thread)
    def execute(self):
        image_data = self.image_input()
        if image_data is None or not isinstance(image_data, np.ndarray):
            return

        prompt = self.prompt_input()
        if not isinstance(prompt, str) or prompt.strip() == '':
            prompt = 'Describe this scene concisely.'

        max_tokens = int(self.max_tokens_input())
        max_dim = int(self.max_image_dim_input())
        extra = self._get_extra_params()

        with self._pending_lock:
            self._pending_frame = (image_data.copy(), prompt, max_tokens, max_dim, extra)
        self._worker_event.set()

    # ------------------------------------------------------- background worker
    def _worker_loop(self):
        while not self._stop_event.is_set():
            self._worker_event.wait(timeout=0.5)
            if self._stop_event.is_set():
                break
            self._worker_event.clear()

            with self._pending_lock:
                pending = self._pending_frame
                self._pending_frame = None
            if pending is None:
                continue

            image_array, prompt, max_tokens, max_dim, extra = pending

            try:
                import torch

                # Ensure model is loaded
                cls = self.__class__
                if not cls._model_loaded:
                    requested_device = self.device_option()
                    dtype = cls._detect_device(requested_device)
                    self._load_model(cls._device, dtype)

                # Clear MPS cache before inference
                if cls._device == 'mps':
                    torch.mps.empty_cache()

                pil_image = self._prepare_image(image_array, max_dim)
                if pil_image is None:
                    continue

                with torch.no_grad():
                    answer = self._run_inference(pil_image, prompt, max_tokens, **extra)

                self.description_output.send(answer)

                if cls._device == 'mps':
                    torch.mps.empty_cache()

            except Exception as e:
                node_name = self.__class__.__name__
                print(f'[{node_name}] Inference error: {e}')
                traceback.print_exc()

    # ------------------------------------------------------- cleanup
    def cleanup(self):
        self._stop_event.set()
        self._worker_event.set()
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
            if self._worker_thread.is_alive():
                print(f'[{self.__class__.__name__}] worker thread did not exit within 2s')


# ═══════════════════════════════════════════════════════════════════════════════
#  Moondream2 (2B) — existing, uses custom query() / caption() API
# ═══════════════════════════════════════════════════════════════════════════════

class MoondreamDescribeNode(VisionDescribeBase):
    """Vision description using Moondream2 (vikhyatk/moondream2, ~2B params)."""

    _model = None
    _processor = None
    _model_loaded = False
    _model_lock = threading.Lock()
    _device = None

    @staticmethod
    def factory(name, data, args=None):
        return MoondreamDescribeNode(name, data, args)

    def _add_options(self):
        self.mode_option = self.add_option(
            'mode', widget_type='combo', default_value='query',
        )
        self.mode_option.widget.combo_items = ['query', 'caption']

        self.caption_length_option = self.add_option(
            'caption_length', widget_type='combo', default_value='normal',
        )
        self.caption_length_option.widget.combo_items = ['short', 'normal', 'long']

    def _get_extra_params(self):
        return {
            'mode': self.mode_option(),
            'caption_length': self.caption_length_option(),
        }

    def _load_model(self, device, dtype):
        cls = self.__class__
        with cls._model_lock:
            if cls._model_loaded:
                return
            from transformers import AutoModelForCausalLM

            model_id = 'vikhyatk/moondream2'
            local_model_dir = os.path.join(
                os.path.dirname(__file__), 'models', 'moondream2'
            )

            load_kwargs = dict(trust_remote_code=True, torch_dtype=dtype)

            if os.path.isdir(local_model_dir) and os.listdir(local_model_dir):
                print(f'[Moondream] Loading from local: {local_model_dir} …')
                # Copy dynamic modules to HF cache if needed
                modules_cache = os.path.join(
                    os.path.expanduser('~'), '.cache', 'huggingface',
                    'modules', 'transformers_modules', 'moondream2'
                )
                if not os.path.isdir(modules_cache) or not os.path.exists(
                    os.path.join(modules_cache, 'layers.py')
                ):
                    os.makedirs(modules_cache, exist_ok=True)
                    for f in os.listdir(local_model_dir):
                        if f.endswith('.py'):
                            shutil.copy2(os.path.join(local_model_dir, f), modules_cache)
                cls._model = AutoModelForCausalLM.from_pretrained(
                    local_model_dir, **load_kwargs
                ).to(device)
            else:
                print(f'[Moondream] Loading {model_id} from HuggingFace …')
                try:
                    cls._model = AutoModelForCausalLM.from_pretrained(
                        model_id, **load_kwargs
                    ).to(device)
                except (OSError, Exception) as e:
                    print(f'[Moondream] Online load failed ({e}), using HF cache …')
                    cls._model = AutoModelForCausalLM.from_pretrained(
                        model_id, local_files_only=True, **load_kwargs
                    ).to(device)

            cls._model.eval()
            cls._model_loaded = True
            print(f'[Moondream] Model ready on {device} ({dtype})')

    def _run_inference(self, pil_image, prompt, max_tokens, mode='query', caption_length='normal'):
        cls = self.__class__
        settings = {"max_tokens": max_tokens}
        if mode == 'caption':
            result = cls._model.caption(pil_image, length=caption_length, settings=settings)
            key = "caption"
        else:
            result = cls._model.query(pil_image, question=prompt, settings=settings)
            key = "answer"
        if isinstance(result, dict):
            return result.get(key, "")
        if isinstance(result, str):
            return result
        return ""


# ═══════════════════════════════════════════════════════════════════════════════
#  SmolVLM — lightweight VLM (256M / 500M / 2.2B)
# ═══════════════════════════════════════════════════════════════════════════════

class SmolVLMDescribeNode(VisionDescribeBase):
    """Vision description using SmolVLM (HuggingFace, 256M–2.2B params)."""

    _model = None
    _processor = None
    _model_loaded = False
    _model_lock = threading.Lock()
    _device = None
    _current_size = None

    MODELS = {
        '256M': 'HuggingFaceTB/SmolVLM-256M-Instruct',
        '500M': 'HuggingFaceTB/SmolVLM-500M-Instruct',
        '2.2B': 'HuggingFaceTB/SmolVLM-Instruct',
    }

    @staticmethod
    def factory(name, data, args=None):
        return SmolVLMDescribeNode(name, data, args)

    def _add_options(self):
        self.model_size_option = self.add_option(
            'model_size', widget_type='combo', default_value='500M',
        )
        self.model_size_option.widget.combo_items = ['256M', '500M', '2.2B']

    def _get_extra_params(self):
        return {}

    def _load_model(self, device, dtype):
        cls = self.__class__
        size = self.model_size_option()
        with cls._model_lock:
            if cls._model_loaded and cls._current_size == size:
                return
            from transformers import AutoProcessor
            try:
                # transformers 5 renamed this; the Gemma node here already uses
                # the new name. Without the fallback SmolVLM could not load at
                # all on transformers 5 -- ImportError on every inference.
                from transformers import AutoModelForImageTextToText \
                    as AutoModelForVision2Seq
            except ImportError:
                from transformers import AutoModelForVision2Seq

            model_id = cls.MODELS.get(size, cls.MODELS['500M'])
            print(f'[SmolVLM] Loading {model_id} ({size}) …')

            try:
                cls._processor = AutoProcessor.from_pretrained(model_id)
                cls._model = AutoModelForVision2Seq.from_pretrained(
                    model_id, torch_dtype=dtype,
                ).to(device)
            except (OSError, Exception) as e:
                print(f'[SmolVLM] Online load failed ({e}), trying HF cache …')
                cls._processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                cls._model = AutoModelForVision2Seq.from_pretrained(
                    model_id, torch_dtype=dtype, local_files_only=True,
                ).to(device)

            cls._model.eval()
            cls._model_loaded = True
            cls._current_size = size
            print(f'[SmolVLM] Model ready on {device} ({dtype})')

    def _run_inference(self, pil_image, prompt, max_tokens):
        cls = self.__class__

        # Build chat-format messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text_prompt = cls._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = cls._processor(
            text=text_prompt, images=[pil_image], return_tensors="pt"
        ).to(cls._device)

        generated_ids = cls._model.generate(**inputs, max_new_tokens=max_tokens)
        # Decode only the generated tokens (skip the input)
        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        answer = cls._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return answer.strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  Qwen2.5-VL-3B — higher quality VLM
# ═══════════════════════════════════════════════════════════════════════════════

class QwenVLDescribeNode(VisionDescribeBase):
    """Vision description using Qwen2.5-VL-3B-Instruct (high quality)."""

    _model = None
    _processor = None
    _model_loaded = False
    _model_lock = threading.Lock()
    _device = None

    @staticmethod
    def factory(name, data, args=None):
        return QwenVLDescribeNode(name, data, args)

    def _add_options(self):
        pass  # no extra options for Qwen

    def _load_model(self, device, dtype):
        import torch
        cls = self.__class__
        # Qwen2.5-VL-3B has tensors exceeding MPS's 4 GB NDArray limit
        if device == 'mps':
            print('[QwenVL] MPS not supported for Qwen2.5-VL-3B (tensor > 4 GB), falling back to CPU')
            device = 'cpu'
            dtype = torch.float32
            cls._device = 'cpu'
        with cls._model_lock:
            if cls._model_loaded:
                return
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

            model_id = 'Qwen/Qwen2.5-VL-3B-Instruct'
            print(f'[QwenVL] Loading {model_id} …')

            try:
                cls._processor = AutoProcessor.from_pretrained(model_id)
                cls._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=dtype,
                ).to(device)
            except (OSError, Exception) as e:
                print(f'[QwenVL] Online load failed ({e}), trying HF cache …')
                cls._processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                cls._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=dtype, local_files_only=True,
                ).to(device)

            cls._model.eval()
            cls._model_loaded = True
            print(f'[QwenVL] Model ready on {device} ({dtype})')

    def _run_inference(self, pil_image, prompt, max_tokens):
        cls = self.__class__

        # Build Qwen VL message format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        # Use qwen_vl_utils to process the messages
        from qwen_vl_utils import process_vision_info

        text_prompt = cls._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = cls._processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(cls._device)

        generated_ids = cls._model.generate(**inputs, max_new_tokens=max_tokens)
        generated_ids = generated_ids[:, inputs["input_ids"].shape[1]:]
        answer = cls._processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return answer.strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  Gemma 4 — Google DeepMind multimodal VLM (E2B / E4B)
# ═══════════════════════════════════════════════════════════════════════════════

class GemmaVLDescribeNode(VisionDescribeBase):
    """Vision description using Gemma 4 (google/gemma-4-*-it, E2B–E4B)."""

    _model = None
    _processor = None
    _model_loaded = False
    _model_lock = threading.Lock()
    _device = None
    _current_size = None

    MODELS = {
        'E2B': 'google/gemma-4-E2B-it',
        'E4B': 'google/gemma-4-E4B-it',
    }

    @staticmethod
    def factory(name, data, args=None):
        return GemmaVLDescribeNode(name, data, args)

    def _add_options(self):
        self.model_size_option = self.add_option(
            'model_size', widget_type='combo', default_value='E4B',
        )
        self.model_size_option.widget.combo_items = ['E2B', 'E4B']

    def _get_extra_params(self):
        return {}

    def _load_model(self, device, dtype):
        import torch
        cls = self.__class__
        size = self.model_size_option()

        # MPS does not support bfloat16; use float16 instead
        if device == 'mps':
            dtype = torch.float16

        with cls._model_lock:
            if cls._model_loaded and cls._current_size == size:
                return
            from transformers import AutoProcessor, AutoModelForImageTextToText

            model_id = cls.MODELS.get(size, cls.MODELS['E4B'])
            print(f'[Gemma4] Loading {model_id} ({size}) …')

            load_kwargs = dict(torch_dtype=dtype)
            # Use device_map='auto' on CUDA for multi-GPU, manual .to() otherwise
            if device == 'cuda':
                load_kwargs['device_map'] = 'auto'

            try:
                cls._processor = AutoProcessor.from_pretrained(model_id)
                cls._model = AutoModelForImageTextToText.from_pretrained(
                    model_id, **load_kwargs,
                )
                if device != 'cuda':  # device_map already handled placement
                    cls._model = cls._model.to(device)
            except (OSError, Exception) as e:
                print(f'[Gemma4] Online load failed ({e}), trying HF cache …')
                cls._processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                cls._model = AutoModelForImageTextToText.from_pretrained(
                    model_id, local_files_only=True, **load_kwargs,
                )
                if device != 'cuda':
                    cls._model = cls._model.to(device)

            cls._model.eval()
            cls._model_loaded = True
            cls._current_size = size
            print(f'[Gemma4] Model ready on {device} ({dtype})')

    def _run_inference(self, pil_image, prompt, max_tokens):
        import torch
        cls = self.__class__

        # Build Gemma 4 chat message format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = cls._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(cls._model.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generated_ids = cls._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)

        # Decode only the generated portion
        answer = cls._processor.decode(generated_ids[0][input_len:], skip_special_tokens=True)
        return answer.strip()


# ═══════════════════════════════════════════════════════════════════════════════
#  MLX — mlx-vlm models on Apple Silicon (Qwen3.5, LFM2.5-VL, Qwen3-VL, Gemma 4)
# ═══════════════════════════════════════════════════════════════════════════════

class MLXVisionThread:
    """Every MLX call this node family makes happens on this one thread.

    MLX streams are per-thread (mlx-vlm creates its generation stream with
    new_thread_local_stream), so a model loaded on one thread cannot safely be
    run from another; qwen_moe hit "There is no Stream(gpu, 1) in current thread"
    the same way.  Loaded models are shared by every vision_describe_mlx node
    that names the same repo.

    Nodes are queued, not frames: each node holds only its latest frame, so a
    30 fps camera never builds a backlog — a frame that arrives while the
    previous caption is running replaces any frame still waiting.
    """

    lock = threading.Lock()
    wake = threading.Event()
    waiting = []            # nodes with a pending frame, in arrival order
    thread = None
    models = {}             # repo -> (model, processor, config)

    @classmethod
    def request(cls, node):
        with cls.lock:
            if node not in cls.waiting:
                cls.waiting.append(node)
            if cls.thread is None:
                cls.thread = threading.Thread(target=cls.run, daemon=True,
                                              name='vision_describe_mlx')
                cls.thread.start()
        cls.wake.set()

    @classmethod
    def forget(cls, node):
        with cls.lock:
            if node in cls.waiting:
                cls.waiting.remove(node)

    @classmethod
    def run(cls):
        while True:
            cls.wake.wait()
            with cls.lock:
                node = cls.waiting.pop(0) if cls.waiting else None
                if not cls.waiting:
                    cls.wake.clear()
            if node is not None:
                node._process_pending()

    @classmethod
    def get_model(cls, repo):
        """Called on the MLX thread only."""
        entry = cls.models.get(repo)
        if entry is None:
            from mlx_vlm import load
            import time
            print(f'[vision_describe_mlx] loading {repo} (downloaded on first use) …')
            t0 = time.perf_counter()
            model, processor = load(repo)
            entry = (model, processor, model.config)
            cls.models[repo] = entry
            print(f'[vision_describe_mlx] {repo} ready in {time.perf_counter() - t0:.1f} s')
        return entry

    @classmethod
    def release_unused(cls, in_use):
        """Drop models no live node names any more.  MLX thread only."""
        for repo in [r for r in cls.models if r not in in_use]:
            del cls.models[repo]
            print(f'[vision_describe_mlx] unloaded {repo}')
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


class MLXVisionDescribeNode(Node):
    """Image captioning with small vision-language models on MLX.

    Benchmarked on webcam frames (M1 Max, 384 px, ~25-word captions), median per
    caption: lfm2.5-vl-450m 0.11 s, qwen3.5-0.8b 0.17 s, qwen3.5-2b 0.32 s,
    gemma4-e2b 0.59 s, qwen3.5-4b 0.66 s — 4-9x faster than the same models
    through transformers.  See vlm_benchmark/bench_vlm.py.
    """

    MODELS = {
        'lfm2.5-vl-450m': 'LiquidAI/LFM2.5-VL-450M-MLX-4bit',
        'qwen3.5-0.8b': 'mlx-community/Qwen3.5-0.8B-4bit',
        'qwen3.5-2b': 'mlx-community/Qwen3.5-2B-4bit',
        'qwen3.5-4b': 'mlx-community/Qwen3.5-4B-4bit',
        'qwen3-vl-2b': 'mlx-community/Qwen3-VL-2B-Instruct-4bit',
        'qwen3-vl-4b': 'mlx-community/Qwen3-VL-4B-Instruct-4bit',
        'gemma4-e2b': 'mlx-community/gemma-4-e2b-it-4bit',
    }
    DEFAULT_MODEL = 'qwen3.5-2b'
    live_nodes = set()

    @staticmethod
    def factory(name, data, args=None):
        return MLXVisionDescribeNode(name, data, args)

    DESCRIBE_PROMPT = 'Describe this scene in one sentence.'
    CHANGE_PROMPT = (
        'The first image is earlier, the second is now, from the same camera. Describe '
        'the second image in one sentence, mentioning only what is different from the '
        'first. If nothing is different, answer exactly: no change')
    # models that cannot compare two images (tested: answers ignore the first image)
    SINGLE_IMAGE_ONLY = {'LiquidAI/LFM2.5-VL-450M-MLX-4bit'}

    def __init__(self, label: str, data, args):
        super().__init__(label, data, args)

        model_name = self.DEFAULT_MODEL
        if args:
            # a known short name, or any mlx-vlm repo id ('org/name')
            if args[0] in self.MODELS or '/' in args[0]:
                model_name = args[0]

        # internal state first: widget callbacks can fire during patch load
        self._pending = None
        self._pending_lock = threading.Lock()
        self._results = []                  # (outlet name, value), sent in order
        self._results_lock = threading.Lock()
        # 'changes' mode state, touched only on the MLX thread (except the flag)
        self._key_image = None              # frame the last report was about
        self._key_setting = None            # (repo, mode) the key belongs to
        self._reset_requested = False
        self._warned_single_image = False

        self.image_input = self.add_input('image', triggers_execution=True)
        self.prompt_input = self.add_input(
            'prompt', widget_type='text_input', default_value=self.DESCRIBE_PROMPT)
        self.max_tokens_input = self.add_input(
            'max_tokens', widget_type='drag_int', default_value=60, min=8, max=1024)
        self.max_image_dim_input = self.add_input(
            'max_image_dim', widget_type='drag_int', default_value=384, min=128, max=1024)
        self.reset_input = self.add_input('reset', widget_type='button', widget_width=0,
                                          callback=self.reset)

        self.description_output = self.add_output('description')
        self.seconds_output = self.add_output('seconds')
        self.image_change_output = self.add_output('image change')

        self.model_option = self.add_option('model', widget_type='combo',
                                            default_value=model_name)
        self.model_option.widget.combo_items = list(self.MODELS.keys())
        self.mode_option = self.add_option('mode', widget_type='combo',
                                           default_value='describe')
        self.mode_option.widget.combo_items = ['describe', 'changes']
        self.change_prompt_option = self.add_option(
            'change_prompt', widget_type='text_input', default_value=self.CHANGE_PROMPT)
        self.min_image_change_option = self.add_option(
            'min_image_change', widget_type='drag_float', default_value=0.0,
            min=0.0, max=1.0)

        MLXVisionDescribeNode.live_nodes.add(self)
        self.add_frame_task()

    def _repo(self):
        name = self.model_option()
        if not isinstance(name, str) or not name:
            name = self.DEFAULT_MODEL
        return self.MODELS.get(name, name)

    def _mode(self):
        mode = self.mode_option()
        return mode if mode in ('describe', 'changes') else 'describe'

    # ------------------------------------------------------- UI thread
    def reset(self, *args):
        """Forget what has been said: the next frame gets a full description."""
        self._reset_requested = True

    def execute(self):
        image = self.image_input()
        if not isinstance(image, np.ndarray):
            return
        prompt = self.prompt_input()
        if not isinstance(prompt, str) or not prompt.strip():
            prompt = self.DESCRIBE_PROMPT
        change_prompt = self.change_prompt_option()
        if not isinstance(change_prompt, str) or not change_prompt.strip():
            change_prompt = self.CHANGE_PROMPT
        try:
            min_change = float(self.min_image_change_option() or 0.0)
        except (TypeError, ValueError):
            min_change = 0.0
        job = dict(image=image.copy(), prompt=prompt, change_prompt=change_prompt,
                   max_tokens=int(self.max_tokens_input()),
                   max_dim=int(self.max_image_dim_input()),
                   repo=self._repo(), mode=self._mode(), min_change=min_change)
        with self._pending_lock:
            self._pending = job
        MLXVisionThread.request(self)

    def frame_task(self):
        # outputs go out on the main thread, never from the MLX thread
        with self._results_lock:
            results, self._results = self._results, []
        outlets = {'image change': self.image_change_output,
                   'seconds': self.seconds_output,
                   'description': self.description_output}
        for name, value in results:
            outlets[name].send(value)

    # ------------------------------------------------------- MLX thread
    @staticmethod
    def _image_change(a, b):
        """How much the most-changed part of the picture differs, 0..1.

        Grey 60x36 thumbnails are compared in 6x6 blocks and the largest block
        average is the score.  A whole-picture average hides small things: a cup
        appearing scored 0.004 that way and 0.14 this way.  The median difference
        is removed first, which reduces the effect of overall brightness.
        Measured: camera noise 0.004, brightness change 0.04, near-identical
        frames 0.05, small object 0.09-0.25, a person moving 0.35-0.65."""
        def grey(im):
            return np.asarray(im.convert('L').resize((60, 36)), np.float32) / 255.0
        d = grey(b) - grey(a)
        d = np.abs(d - np.median(d))
        return float(d.reshape(6, 6, 10, 6).mean(axis=(1, 3)).max())

    @staticmethod
    def _is_no_change(text):
        t = text.lower().strip().strip('.!"\' ')
        return t.startswith('no change') or t.startswith('nothing has changed') \
            or t.startswith('nothing changed') or 'identical to the first' in t

    @staticmethod
    def _is_echo(text, prompt):
        # small models sometimes repeat the question instead of answering it:
        # true when most of the answer's three-word runs come from the prompt
        def runs(s):
            w = ''.join(c if c.isalnum() else ' ' for c in s.lower()).split()
            return list(zip(w, w[1:], w[2:]))
        if 'no change' in text.lower():
            return False    # the answer the prompt asks for
        answer = runs(text)
        if len(answer) < 3:
            return False
        asked = set(runs(prompt))
        return sum(r in asked for r in answer) / len(answer) > 0.5

    def _generate(self, repo, prompt, images, max_tokens):
        import time
        model, processor, config = MLXVisionThread.get_model(repo)
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        try:
            formatted = apply_chat_template(processor, config, prompt,
                                            num_images=len(images), enable_thinking=False)
        except TypeError:
            formatted = apply_chat_template(processor, config, prompt, num_images=len(images))
        t0 = time.perf_counter()
        text = ''.join(r.text for r in stream_generate(
            model, processor, formatted, image=images,
            max_tokens=max_tokens, temperature=0.0))
        seconds = time.perf_counter() - t0
        if '</think>' in text:
            text = text.split('</think>', 1)[1]
        return text.strip(), seconds

    def _process_pending(self):
        with self._pending_lock:
            job, self._pending = self._pending, None
        if job is None:
            return
        repo, mode = job['repo'], job['mode']
        try:
            pil_image = VisionDescribeBase._prepare_image(job['image'], job['max_dim'])
            if pil_image is None:
                return
            MLXVisionThread.release_unused({n._repo() for n in MLXVisionDescribeNode.live_nodes})
            out = []

            if mode == 'describe':
                text, seconds = self._generate(repo, job['prompt'], [pil_image], job['max_tokens'])
                out += [('seconds', seconds), ('description', text)]

            else:
                # changes: compare with the frame the last report was about, so
                # slow drift accumulates into a reportable change instead of
                # being narrated frame by frame
                if (self._reset_requested or self._key_image is None
                        or self._key_setting != (repo, mode)):
                    self._reset_requested = False
                    text, seconds = self._generate(repo, job['prompt'], [pil_image],
                                                   job['max_tokens'])
                    self._key_image, self._key_setting = pil_image, (repo, mode)
                    out += [('image change', 0.0), ('seconds', seconds), ('description', text)]
                else:
                    if repo in self.SINGLE_IMAGE_ONLY and not self._warned_single_image:
                        self._warned_single_image = True
                        print(f'[vision_describe_mlx] {repo} cannot compare two images; '
                              'changes mode needs a qwen or gemma model')
                    change = self._image_change(self._key_image, pil_image)
                    out.append(('image change', change))
                    if change >= job['min_change']:
                        text, seconds = self._generate(
                            repo, job['change_prompt'], [self._key_image, pil_image],
                            job['max_tokens'])
                        # seconds goes out after EVERY model call, change or not:
                        # it is the sign the model is still running
                        out.append(('seconds', seconds))
                        # models sometimes hedge: 'he moved left.\n\nno change'.
                        # The first line is the answer.
                        # first line that is not the question repeated back
                        text = next((l.strip() for l in text.splitlines()
                                     if l.strip() and not self._is_echo(l, job['change_prompt'])), '')
                        if text and not self._is_no_change(text):
                            out.append(('description', text))
                            self._key_image = pil_image

            with self._results_lock:
                self._results += out
        except Exception as e:
            print(f'[vision_describe_mlx] {repo}: {type(e).__name__}: {e}')
            traceback.print_exc()

    def custom_cleanup(self):
        MLXVisionDescribeNode.live_nodes.discard(self)
        MLXVisionThread.forget(self)
