#!/usr/bin/env python
"""
Webcam-captioning benchmark for small vision-language models.

Every model runs in its own fresh subprocess, so memory is released between
models and load times are not contaminated.  Transformers models run under the
python that launched this script (dpg_system_2025); MLX models run under the
isolated mlx_bench env (--mlx-python), keeping mlx-vlm away from the mlx pins
the ASR nodes depend on.

Typical use (from the repo root, dpg_system_2025 python):

    # 1. grab 12 webcam frames, one every 0.7 s
    python -u dpg_system/vlm_benchmark/bench_vlm.py capture --count 12 --interval 0.7

    # 2. run everything (downloads models on first use; download time is NOT timed)
    python -u dpg_system/vlm_benchmark/bench_vlm.py run

    # or a subset, by name glob
    python -u dpg_system/vlm_benchmark/bench_vlm.py run --models 'qwen3.5*' 'lfm*'

    python dpg_system/vlm_benchmark/bench_vlm.py list

Results land in vlm_benchmark/results/<timestamp>/: results.jsonl (one line per
model, with per-frame captions and timings) and report.html (stats table plus a
frame-by-frame caption grid for judging quality by eye).

Timing per frame: ttft = image in -> first text out (vision encode + prefill),
total = image in -> caption complete.  Frame 0 is a warm-up and is excluded.
"""

import argparse
import fnmatch
import html
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_FRAMES = HERE / 'frames'
RESULTS_ROOT = HERE / 'results'
DEFAULT_MLX_PYTHON = os.path.expanduser('~/miniforge3/envs/mlx_bench/bin/python')

DEFAULT_PROMPT = 'Describe this scene in one sentence.'

# name -> spec.  backend: 'hf' (transformers, dpg_system_2025) or 'mlx' (mlx-vlm, mlx_bench)
# kind:  'auto' = AutoModelForImageTextToText + processor chat template
#        'moondream' / 'fastvlm' = model-specific remote code
MODELS = {
    # --- baselines: what the existing vision_describe nodes run -------------
    'moondream2':          dict(backend='hf', kind='moondream', repo='vikhyatk/moondream2'),
    'smolvlm-256m':        dict(backend='hf', kind='auto', repo='HuggingFaceTB/SmolVLM-256M-Instruct'),
    'smolvlm-500m':        dict(backend='hf', kind='auto', repo='HuggingFaceTB/SmolVLM-500M-Instruct'),
    # the node forces CPU for this one (a >4 GB tensor broke MPS); kept as the node runs it
    'qwen2.5-vl-3b':       dict(backend='hf', kind='auto', repo='Qwen/Qwen2.5-VL-3B-Instruct', device='cpu'),
    'gemma4-e2b':          dict(backend='hf', kind='auto', repo='google/gemma-4-E2B-it'),
    'gemma4-e4b':          dict(backend='hf', kind='auto', repo='google/gemma-4-E4B-it'),

    # --- candidates, transformers ------------------------------------------
    'qwen3.5-0.8b':        dict(backend='hf', kind='auto', repo='Qwen/Qwen3.5-0.8B'),
    'qwen3.5-2b':          dict(backend='hf', kind='auto', repo='Qwen/Qwen3.5-2B'),
    'qwen3.5-4b':          dict(backend='hf', kind='auto', repo='Qwen/Qwen3.5-4B'),
    'qwen3-vl-2b':         dict(backend='hf', kind='auto', repo='Qwen/Qwen3-VL-2B-Instruct'),
    'qwen3-vl-4b':         dict(backend='hf', kind='auto', repo='Qwen/Qwen3-VL-4B-Instruct'),
    'lfm2.5-vl-450m':      dict(backend='hf', kind='auto', repo='LiquidAI/LFM2.5-VL-450M'),
    'lfm2.5-vl-1.6b':      dict(backend='hf', kind='auto', repo='LiquidAI/LFM2.5-VL-1.6B'),
    'fastvlm-0.5b':        dict(backend='hf', kind='fastvlm', repo='apple/FastVLM-0.5B'),
    'fastvlm-1.5b':        dict(backend='hf', kind='fastvlm', repo='apple/FastVLM-1.5B'),

    # --- candidates, MLX (mlx-vlm in the mlx_bench env) ---------------------
    'mlx-qwen3.5-0.8b':    dict(backend='mlx', repo='mlx-community/Qwen3.5-0.8B-4bit'),
    'mlx-qwen3.5-2b':      dict(backend='mlx', repo='mlx-community/Qwen3.5-2B-4bit'),
    'mlx-qwen3.5-4b':      dict(backend='mlx', repo='mlx-community/Qwen3.5-4B-4bit'),
    'mlx-qwen3-vl-2b':     dict(backend='mlx', repo='mlx-community/Qwen3-VL-2B-Instruct-4bit'),
    'mlx-qwen3-vl-4b':     dict(backend='mlx', repo='mlx-community/Qwen3-VL-4B-Instruct-4bit'),
    'mlx-lfm2.5-vl-450m':  dict(backend='mlx', repo='LiquidAI/LFM2.5-VL-450M-MLX-4bit'),
    'mlx-lfm2.5-vl-1.6b':  dict(backend='mlx', repo='mlx-community/LFM2.5-VL-1.6B-4bit'),
    'mlx-fastvlm-0.5b':    dict(backend='mlx', repo='mlx-community/FastVLM-0.5B-bf16'),
    'mlx-gemma4-e2b':      dict(backend='mlx', repo='mlx-community/gemma-4-e2b-it-4bit'),
    'mlx-smolvlm-500m':    dict(backend='mlx', repo='mlx-community/SmolVLM-500M-Instruct-bf16'),
}


# ═══════════════════════════════════════════════════════════════════════════
#  capture / frame prep  (orchestrator side)
# ═══════════════════════════════════════════════════════════════════════════

def cmd_capture(args):
    import cv2
    out = Path(args.frames)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f'could not open camera {args.camera} '
                 '(check System Settings > Privacy > Camera for your terminal)')
    for _ in range(10):          # let auto-exposure settle
        cap.read()
    n0 = len(list(out.glob('frame_*.png')))
    for i in range(args.count):
        ok, frame = cap.read()
        if not ok:
            print('camera read failed; stopping')
            break
        path = out / f'frame_{n0 + i:03d}.png'
        cv2.imwrite(str(path), frame)
        print(f'  saved {path}')
        time.sleep(args.interval)
    cap.release()
    print('Move around, change what is in view, and capture again to add variety.')


def prepare_frames(frames_dir, max_dim, out_dir):
    """Downscale every frame the way the node does (longest side = max_dim) so
    both backends see byte-identical inputs."""
    from PIL import Image
    src = sorted(p for p in Path(frames_dir).iterdir()
                 if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not src:
        sys.exit(f'no frames in {frames_dir}; run the capture command first')
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in src:
        im = Image.open(p).convert('RGB')
        im.thumbnail((max_dim, max_dim), Image.LANCZOS)
        dst = out_dir / (p.stem + '.png')
        im.save(dst)
        paths.append(str(dst))
    return paths


# ═══════════════════════════════════════════════════════════════════════════
#  worker side: one model, all frames
# ═══════════════════════════════════════════════════════════════════════════

def strip_thinking(text):
    if '</think>' in text:
        return text.split('</think>', 1)[1].strip(), True
    return text.strip(), False


class HFRunner:
    def __init__(self, spec, device, dtype_name):
        import torch
        from huggingface_hub import snapshot_download
        self.torch = torch
        self.kind = spec['kind']
        self.device = spec.get('device', device)
        if self.device == 'cpu':
            self.dtype = torch.float32
        else:
            self.dtype = getattr(torch, dtype_name)

        print(f'    fetching {spec["repo"]} (untimed) …', flush=True)
        local = snapshot_download(spec['repo'])

        t0 = time.perf_counter()
        if self.kind == 'auto':
            from transformers import AutoProcessor, AutoModelForImageTextToText
            self.processor = AutoProcessor.from_pretrained(local)
            self.model = AutoModelForImageTextToText.from_pretrained(
                local, dtype=self.dtype).to(self.device).eval()
            self.tokenizer = getattr(self.processor, 'tokenizer', self.processor)
        elif self.kind == 'moondream':
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(
                local, trust_remote_code=True, dtype=self.dtype).to(self.device).eval()
        elif self.kind == 'fastvlm':
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(local, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                local, trust_remote_code=True, dtype=self.dtype).to(self.device).eval()
        self._sync()
        self.load_s = time.perf_counter() - t0

    def _sync(self):
        if self.device == 'mps':
            self.torch.mps.synchronize()

    def peak_mem_gb(self):
        if self.device == 'mps':
            return self.torch.mps.driver_allocated_memory() / 1e9
        return None

    def _stream_generate(self, gen_kwargs, input_len, max_tokens):
        """generate() on a thread with a streamer, so time-to-first-token is real."""
        from transformers import TextIteratorStreamer
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True,
                                        skip_special_tokens=True)
        box = {}

        def target():
            with self.torch.inference_mode():
                box['out'] = self.model.generate(**gen_kwargs, streamer=streamer,
                                                 max_new_tokens=max_tokens, do_sample=False)

        t0 = time.perf_counter()
        th = threading.Thread(target=target)
        th.start()
        ttft, chunks = None, []
        for chunk in streamer:
            if ttft is None and chunk.strip():
                ttft = time.perf_counter() - t0
            chunks.append(chunk)
        th.join()
        total = time.perf_counter() - t0
        out = box['out']
        n_tok = int(out.shape[-1] - input_len) if input_len is not None else int(out.shape[-1])
        return ''.join(chunks), ttft, total, n_tok

    def caption(self, image_path, prompt, max_tokens):
        from PIL import Image
        img = Image.open(image_path).convert('RGB')

        if self.kind == 'moondream':
            t0 = time.perf_counter()
            res = self.model.query(img, question=prompt, settings={'max_tokens': max_tokens})
            total = time.perf_counter() - t0
            return res['answer'], None, total, None

        if self.kind == 'fastvlm':
            torch = self.torch
            messages = [{'role': 'user', 'content': '<image>\n' + prompt}]
            rendered = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False)
            pre, post = rendered.split('<image>', 1)
            pre_ids = self.tokenizer(pre, return_tensors='pt', add_special_tokens=False).input_ids
            post_ids = self.tokenizer(post, return_tensors='pt', add_special_tokens=False).input_ids
            img_tok = torch.tensor([[-200]], dtype=pre_ids.dtype)   # IMAGE_TOKEN_INDEX
            input_ids = torch.cat([pre_ids, img_tok, post_ids], dim=1).to(self.device)
            px = self.model.get_vision_tower().image_processor(
                images=img, return_tensors='pt')['pixel_values'].to(self.device, dtype=self.dtype)
            kw = dict(inputs=input_ids, attention_mask=torch.ones_like(input_ids), images=px)
            # remote-code generate returns only new tokens
            return self._stream_generate(kw, None, max_tokens)

        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': img},
            {'type': 'text', 'text': prompt},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors='pt', enable_thinking=False,
        ).to(self.device)
        for k, v in inputs.items():          # pixel tensors follow the model dtype
            if hasattr(v, 'is_floating_point') and v.is_floating_point():
                inputs[k] = v.to(self.dtype)
        return self._stream_generate(dict(inputs), inputs['input_ids'].shape[-1], max_tokens)


class MLXRunner:
    def __init__(self, spec, *_):
        from huggingface_hub import snapshot_download
        import mlx.core as mx
        from mlx_vlm import load
        self.mx = mx
        print(f'    fetching {spec["repo"]} (untimed) …', flush=True)
        local = snapshot_download(spec['repo'])
        t0 = time.perf_counter()
        self.model, self.processor = load(local)
        self.config = self.model.config
        self.load_s = time.perf_counter() - t0
        self.device = 'mlx'

    def peak_mem_gb(self):
        try:
            return self.mx.get_peak_memory() / 1e9
        except AttributeError:
            return self.mx.metal.get_peak_memory() / 1e9

    def caption(self, image_path, prompt, max_tokens):
        from mlx_vlm import stream_generate
        from mlx_vlm.prompt_utils import apply_chat_template
        try:
            formatted = apply_chat_template(self.processor, self.config, prompt,
                                            num_images=1, enable_thinking=False)
        except TypeError:
            formatted = apply_chat_template(self.processor, self.config, prompt, num_images=1)
        t0 = time.perf_counter()
        ttft, chunks, n_tok = None, [], 0
        for r in stream_generate(self.model, self.processor, formatted,
                                 image=[image_path], max_tokens=max_tokens, temperature=0.0):
            if ttft is None and r.text.strip():
                ttft = time.perf_counter() - t0
            chunks.append(r.text)
            n_tok = getattr(r, 'generation_tokens', n_tok + 1)
        total = time.perf_counter() - t0
        return ''.join(chunks), ttft, total, n_tok


def cmd_worker(args):
    spec = MODELS[args.name]
    frames = json.loads(Path(args.frames_json).read_text())
    rec = dict(name=args.name, repo=spec['repo'], backend=spec['backend'],
               prompt=args.prompt, max_tokens=args.max_tokens, frames=[])
    try:
        Runner = MLXRunner if spec['backend'] == 'mlx' else HFRunner
        runner = Runner(spec, args.device, args.dtype)
        rec['device'] = runner.device
        rec['load_s'] = runner.load_s
        print(f'    loaded in {runner.load_s:.1f} s on {runner.device}', flush=True)
        for i, f in enumerate(frames):
            try:
                text, ttft, total, n_tok = runner.caption(f, args.prompt, args.max_tokens)
                text, thought = strip_thinking(text)
                fr = dict(frame=f, caption=text, ttft_s=ttft, total_s=total,
                          tokens=n_tok, thinking_leaked=thought, warmup=(i == 0))
                print(f'    [{i}] {total:5.2f} s  {text[:90]!r}', flush=True)
            except Exception as e:
                fr = dict(frame=f, error=f'{type(e).__name__}: {e}', warmup=(i == 0))
                print(f'    [{i}] ERROR {fr["error"]}', flush=True)
                if i == 0:
                    traceback.print_exc()
            rec['frames'].append(fr)
        rec['peak_mem_gb'] = runner.peak_mem_gb()
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        traceback.print_exc()
    with open(args.out, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


# ═══════════════════════════════════════════════════════════════════════════
#  orchestrator: run + report
# ═══════════════════════════════════════════════════════════════════════════

def summarize(rec):
    good = [f for f in rec.get('frames', []) if not f.get('warmup') and 'error' not in f]
    s = dict(name=rec['name'], backend=rec['backend'], device=rec.get('device'),
             load_s=rec.get('load_s'), peak_mem_gb=rec.get('peak_mem_gb'),
             n=len(good), errors=sum('error' in f for f in rec.get('frames', [])),
             error=rec.get('error'))
    if good:
        totals = sorted(f['total_s'] for f in good)
        s['median_s'] = statistics.median(totals)
        s['p90_s'] = totals[min(len(totals) - 1, int(round(0.9 * (len(totals) - 1))))]
        s['fps'] = 1.0 / s['median_s']
        ttfts = [f['ttft_s'] for f in good if f.get('ttft_s') is not None]
        s['median_ttft_s'] = statistics.median(ttfts) if ttfts else None
        toks = [f['tokens'] for f in good if f.get('tokens')]
        s['median_tokens'] = statistics.median(toks) if toks else None
        rates = [(f['tokens'] - 1) / (f['total_s'] - f['ttft_s']) for f in good
                 if f.get('tokens') and f.get('ttft_s') is not None
                 and f['tokens'] > 1 and f['total_s'] > f['ttft_s']]
        s['decode_tps'] = statistics.median(rates) if rates else None
        s['median_words'] = statistics.median(len(f['caption'].split()) for f in good)
        s['thinking_leaked'] = any(f.get('thinking_leaked') for f in good)
    return s


def fmt(v, spec='{:.2f}'):
    return '—' if v is None else spec.format(v)


def print_table(summaries):
    hdr = f'{"model":22} {"dev":5} {"load":>6} {"median":>7} {"p90":>6} {"fps":>5} ' \
          f'{"ttft":>6} {"tok/s":>6} {"words":>5} {"mem GB":>6}'
    print('\n' + hdr + '\n' + '-' * len(hdr))
    for s in sorted(summaries, key=lambda s: s.get('median_s') or 1e9):
        if s.get('error') or not s.get('n'):
            print(f'{s["name"]:22} FAILED  {s.get("error") or "all frames errored"}')
            continue
        print(f'{s["name"]:22} {str(s["device"]):5} {fmt(s["load_s"], "{:.1f}"):>6} '
              f'{fmt(s["median_s"]):>7} {fmt(s["p90_s"]):>6} {fmt(s["fps"], "{:.1f}"):>5} '
              f'{fmt(s["median_ttft_s"]):>6} {fmt(s["decode_tps"], "{:.0f}"):>6} '
              f'{fmt(s["median_words"], "{:.0f}"):>5} {fmt(s["peak_mem_gb"], "{:.1f}"):>6}'
              + ('  (thinking leaked)' if s.get('thinking_leaked') else ''))


def write_report(run_dir, records, summaries, frames):
    e = html.escape
    rows = []
    for s in sorted(summaries, key=lambda s: s.get('median_s') or 1e9):
        if s.get('error') or not s.get('n'):
            rows.append(f'<tr><td>{e(s["name"])}</td><td colspan="9" class="err">'
                        f'{e(s.get("error") or "all frames errored")}</td></tr>')
            continue
        rows.append('<tr>' + ''.join(f'<td>{c}</td>' for c in [
            e(s['name']), e(str(s['device'])), fmt(s['load_s'], '{:.1f}'),
            fmt(s['median_s']), fmt(s['p90_s']), fmt(s['fps'], '{:.1f}'),
            fmt(s['median_ttft_s']), fmt(s['decode_tps'], '{:.0f}'),
            fmt(s['median_words'], '{:.0f}'), fmt(s['peak_mem_gb'], '{:.1f}')]) + '</tr>')
    order = [r for r in sorted(records, key=lambda r: next(
        (s.get('median_s') or 1e9 for s in summaries if s['name'] == r['name']), 1e9))]
    grid = []
    for i, f in enumerate(frames):
        rel = os.path.relpath(f, run_dir)
        caps = []
        for r in order:
            fr = r.get('frames', [])[i] if i < len(r.get('frames', [])) else None
            if fr is None:
                continue
            body = e(fr.get('caption') or fr.get('error', ''))
            t = fr.get('total_s')
            caps.append(f'<div class="cap"><b>{e(r["name"])}</b> '
                        f'<span class="t">{fmt(t)} s{" warm-up" if fr.get("warmup") else ""}</span>'
                        f'<br>{body}</div>')
        grid.append(f'<div class="frame"><img src="{e(rel)}"><div>{"".join(caps)}</div></div>')
    meta = records[0] if records else {}
    page = f'''<!doctype html><meta charset="utf-8"><title>VLM caption benchmark</title>
<style>
body{{font:14px -apple-system,system-ui,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse}} td,th{{padding:4px 10px;border-bottom:1px solid #ddd;text-align:right}}
td:first-child,th:first-child{{text-align:left}} .err{{color:#b00;text-align:left}}
.frame{{display:flex;gap:16px;margin:18px 0;border-top:1px solid #ccc;padding-top:12px}}
.frame img{{width:320px;height:auto;flex:none}} .cap{{margin:0 0 6px}} .t{{color:#888}}
</style>
<h1>VLM caption benchmark</h1>
<p>Prompt: <i>{e(meta.get("prompt", ""))}</i> · max tokens {meta.get("max_tokens")} ·
{len(frames)} frames (first is warm-up, excluded from stats). Sorted fastest first.</p>
<table><tr><th>model</th><th>device</th><th>load s</th><th>median s</th><th>p90 s</th>
<th>fps</th><th>first-token s</th><th>decode tok/s</th><th>words</th><th>peak mem GB</th></tr>
{"".join(rows)}</table>
{"".join(grid)}'''
    (run_dir / 'report.html').write_text(page)


def hf_cache_dir():
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE)


def repo_cache_path(repo):
    return hf_cache_dir() / ('models--' + repo.replace('/', '--'))


def fully_cached(repo):
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


def remote_size_bytes(repo):
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        return sum((s.size or 0) for s in info.siblings)
    except Exception as e:
        print(f'    (could not get size of {repo}: {e})')
        return None


def dir_size_bytes(path):
    # blobs only: snapshots are symlinks into blobs
    blobs = Path(path) / 'blobs'
    if not blobs.exists():
        return 0
    return sum(f.stat().st_size for f in blobs.iterdir() if f.is_file())


def remove_orphan_shared_blobs():
    """Newer huggingface_hub keeps file data in a shared hub/blobs/ store, with
    the per-model folder only linking into it, so deleting a model folder frees
    nothing.  Each shared blob has a .refs file naming the model folders that use
    it; delete a blob only when none of those folders still exists."""
    shared = hf_cache_dir() / 'blobs'
    freed = 0
    if not shared.is_dir():
        return 0
    for refs in shared.glob('*/*.refs'):
        users = [l.split('/', 1)[0] for l in refs.read_text().split() if l.strip()]
        if not users or any((hf_cache_dir() / u).exists() for u in users):
            continue
        blob = refs.with_suffix('')
        if blob.exists():
            freed += blob.stat().st_size
            blob.unlink()
        for extra in (refs, blob.with_name(blob.name + '.lock')):
            if extra.exists():
                extra.unlink()
        try:
            refs.parent.rmdir()
        except OSError:
            pass
    return freed


def stub_record(out, n, spec, args, error):
    with open(out, 'a') as fh:
        fh.write(json.dumps(dict(name=n, repo=spec['repo'], backend=spec['backend'],
                                 prompt=args.prompt, max_tokens=args.max_tokens,
                                 error=error, frames=[])) + '\n')


def cmd_run(args):
    import shutil
    names = [n for n in MODELS if any(fnmatch.fnmatch(n, pat) for pat in args.models)]
    if not names:
        sys.exit('no models match; see the list command')
    if args.backend != 'all':
        names = [n for n in names if MODELS[n]['backend'] == args.backend]

    if args.resume:
        run_dir = Path(args.resume)
        frames_json = run_dir / 'frames.json'
        frames = json.loads(frames_json.read_text())
        out = run_dir / 'results.jsonl'
        done = set()
        if out.exists():
            for l in out.read_text().splitlines():
                if l.strip():
                    r = json.loads(l)
                    if not r.get('error') and any('error' not in f for f in r.get('frames', [])):
                        done.add(r['name'])
        names = [n for n in names if n not in done]
        print(f'resuming {run_dir}: {len(done)} models already done')
    else:
        run_dir = RESULTS_ROOT / time.strftime('%Y%m%d_%H%M%S')
        run_dir.mkdir(parents=True)
        frames = prepare_frames(args.frames, args.max_dim, run_dir / f'frames_{args.max_dim}')
        if args.limit:
            frames = frames[:args.limit]
        frames_json = run_dir / 'frames.json'
        frames_json.write_text(json.dumps(frames))
        out = run_dir / 'results.jsonl'
    print(f'{len(frames)} frames; {len(names)} models to run; -> {run_dir}')

    floor = args.min_free_gb * 1e9
    for n in names:
        spec = MODELS[n]
        py = args.mlx_python if spec['backend'] == 'mlx' else sys.executable
        if spec['backend'] == 'mlx' and not Path(py).exists():
            print(f'\n=== {n}: skipped, no MLX python at {py}')
            continue
        print(f'\n=== {n}  ({spec["repo"]})', flush=True)

        # --- disk guard: never let a download push free space below the floor
        # a snapshot folder can exist for a partial download, so compare bytes on
        # disk to the repo size; fall back to the snapshot check if size is unknown
        size = remote_size_bytes(spec['repo'])
        have = dir_size_bytes(repo_cache_path(spec['repo']))
        was_cached = (have >= 0.95 * size) if size else fully_cached(spec['repo'])
        if not was_cached:
            free = shutil.disk_usage(hf_cache_dir()).free
            need = None if size is None else max(0, size - have)
            if need is None or free - need < floor:
                msg = (f'skipped: needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free, '
                       f'floor {args.min_free_gb} GB' if need is not None
                       else 'skipped: unknown download size')
                print('    ' + msg)
                stub_record(out, n, spec, args, msg)
                continue
            print(f'    will download {need / 1e9:.1f} GB ({free / 1e9:.1f} GB free)')
        cmd = [py, '-u', str(Path(__file__).resolve()), 'worker', '--name', n,
               '--frames-json', str(frames_json), '--out', str(out),
               '--prompt', args.prompt, '--max-tokens', str(args.max_tokens),
               '--device', args.device, '--dtype', args.dtype]
        env = dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO='0.0',
                   TOKENIZERS_PARALLELISM='false')
        try:
            rc = subprocess.run(cmd, env=env, timeout=args.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
        if rc != 0:
            # a crash (e.g. a Metal abort) never wrote its record; write a stub
            stub_record(out, n, spec, args, f'worker exited: {rc}')
        if args.cleanup and not was_cached:
            p = repo_cache_path(spec['repo'])
            if p.exists():
                gb = dir_size_bytes(p) / 1e9
                shutil.rmtree(p)
                gb += remove_orphan_shared_blobs() / 1e9
                print(f'    cleanup: removed {p.name} ({gb:.1f} GB)')

    records = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    # keep the last record per model (a crashed worker may have written nothing)
    records = list({r['name']: r for r in records}.values())
    summaries = [summarize(r) for r in records]
    (run_dir / 'summary.json').write_text(json.dumps(summaries, indent=1))
    print_table(summaries)
    write_report(run_dir, records, summaries, frames)
    print(f'\nreport: {run_dir / "report.html"}')


def cmd_list(_):
    for n, s in MODELS.items():
        print(f'{n:22} {s["backend"]:4} {s["repo"]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('capture', help='save webcam frames to the frames folder')
    c.add_argument('--camera', type=int, default=0)
    c.add_argument('--count', type=int, default=12)
    c.add_argument('--interval', type=float, default=0.7)
    c.add_argument('--frames', default=str(DEFAULT_FRAMES))

    r = sub.add_parser('run', help='benchmark models on the saved frames')
    r.add_argument('--models', nargs='+', default=['*'], help='name globs (default: all)')
    r.add_argument('--backend', choices=['all', 'hf', 'mlx'], default='all')
    r.add_argument('--frames', default=str(DEFAULT_FRAMES))
    r.add_argument('--limit', type=int, default=0, help='use only the first N frames')
    r.add_argument('--max-dim', type=int, default=384, help='longest image side (node default 384)')
    r.add_argument('--prompt', default=DEFAULT_PROMPT)
    r.add_argument('--max-tokens', type=int, default=60)
    r.add_argument('--device', default='mps', help='torch device for transformers models')
    r.add_argument('--dtype', default='float16', help='torch dtype off-CPU (float16 / bfloat16)')
    r.add_argument('--timeout', type=float, default=1800, help='seconds per model, incl. download')
    r.add_argument('--mlx-python', default=DEFAULT_MLX_PYTHON)
    r.add_argument('--resume', help='existing results/<timestamp> folder to continue')
    r.add_argument('--min-free-gb', type=float, default=4.0,
                   help='skip a model whose download would leave less free disk than this')
    r.add_argument('--cleanup', action='store_true',
                   help='delete models from the HF cache after testing, unless already cached before')

    w = sub.add_parser('worker')   # internal
    w.add_argument('--name', required=True)
    w.add_argument('--frames-json', required=True)
    w.add_argument('--out', required=True)
    w.add_argument('--prompt', required=True)
    w.add_argument('--max-tokens', type=int, required=True)
    w.add_argument('--device', default='mps')
    w.add_argument('--dtype', default='float16')

    sub.add_parser('list')
    args = ap.parse_args()
    {'capture': cmd_capture, 'run': cmd_run, 'worker': cmd_worker, 'list': cmd_list}[args.cmd](args)


if __name__ == '__main__':
    main()
