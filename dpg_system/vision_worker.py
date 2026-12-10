"""The vision model behind vision_describe_mlx, run in a process of its own.

mlx-vlm holds the interpreter for up to 7 ms at a time (mx.clear_cache, several
times per caption) and runs Python for every token. In the app's own process
that delays the Python audio callback and clicks: the audio watchdog caught the
caption being generated in 18 of 21 late blocks. Built by remote_worker, whose
loop is single-threaded, as MLX's per-thread streams need.
"""
import os
import time


class VisionWorker:
    def __init__(self):
        try:
            os.nice(5)          # give way to the app
        except OSError:
            pass
        self.models = {}        # repo -> (model, processor, config)

    def _get(self, repo):
        entry = self.models.get(repo)
        if entry is None:
            from mlx_vlm import load
            print(f'[vision_describe_mlx] loading {repo} (downloaded on first use) …', flush=True)
            t0 = time.perf_counter()
            model, processor = load(repo)
            entry = self.models[repo] = (model, processor, model.config)
            print(f'[vision_describe_mlx] {repo} ready in {time.perf_counter() - t0:.1f} s', flush=True)
        return entry

    def release_unused(self, in_use):
        """Drop models no live node names any more."""
        gone = [r for r in self.models if r not in in_use]
        for repo in gone:
            del self.models[repo]
            print(f'[vision_describe_mlx] unloaded {repo}', flush=True)
        if gone:
            import mlx.core as mx
            mx.clear_cache()

    def generate(self, repo, prompt, images, max_tokens):
        """images: RGB uint8 arrays. Returns (text, seconds)."""
        model, processor, config = self._get(repo)
        from PIL import Image
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        pil = [Image.fromarray(a) for a in images]
        try:
            formatted = apply_chat_template(processor, config, prompt, num_images=len(pil),
                                            enable_thinking=False)
        except TypeError:
            formatted = apply_chat_template(processor, config, prompt, num_images=len(pil))
        t0 = time.perf_counter()
        text = ''.join(r.text for r in stream_generate(
            model, processor, formatted, image=pil, max_tokens=max_tokens, temperature=0.0))
        seconds = time.perf_counter() - t0
        if '</think>' in text:
            text = text.split('</think>', 1)[1]
        return text.strip(), seconds
