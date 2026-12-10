# Persona fine-tune (Gemma 4 12B, LoRA on MLX)

Goal: LoRA-tune an instruct model to reply in the voice of a writer (a student's
tweet library, formatted as prompt → tweet chat pairs).

## Setup (done 2026-11-16)

- Model: `mlx-community/gemma-4-12B-it-4bit` (6.8 GB, in the HF cache).
  Every Gemma 4 12B build is `model_type: gemma4_unified`; mlx-lm 0.31.3 can't
  load it, mlx-lm 0.32.2 maps it to `gemma4` and strips the vision/audio weights.
- Env: `mlx_train` (Python 3.12, mlx-lm 0.32.2) at
  /Users/drokeby/miniforge3/envs/mlx_train. mlx-lm 0.32 needs Python >= 3.11 and
  `dpg_system_2025` is 3.10, so training lives in its own env.
- Always train through `train_lora.py`, not `python -m mlx_lm lora` directly.
  It turns Gemma 4 thinking off and tokenizes each example as the exact
  inference prompt (which ends in an empty `<|channel>thought\n<channel|>`
  block) followed by the reply, so --mask-prompt trains the whole reply and
  nothing else. Stock mlx-lm would add a `<|think|>` system turn and mask off
  the first 3 tokens of every reply.
- At inference: `apply_chat_template(..., add_generation_prompt=True,
  enable_thinking=False)`.

## Data

`data/train.jsonl` + `data/valid.jsonl` (~10% held out), one object per line:

    {"messages": [{"role": "user", "content": "<prompt>"}, {"role": "assistant", "content": "<tweet, verbatim>"}]}

## Measured on the M1 Max (dummy data, short tweets)

- batch 2, 16 LoRA layers, grad checkpoint: ~1 s/step, 8.3 GB peak.
- Starting loss is ~10-12. That is normal for Gemma 4 (very confident model
  with output scores capped at 30); llama.cpp's GGUF build scores the same
  sequence at 11.4, so it is not a conversion fault.

## Run

    /Users/drokeby/miniforge3/envs/mlx_train/bin/python train_lora.py \
        --model mlx-community/gemma-4-12B-it-4bit --train --data data \
        --mask-prompt --grad-checkpoint --batch-size 4 --num-layers 16 \
        --iters <~2-3 passes over the data / batch> --learning-rate 1e-5 \
        --steps-per-eval 100 --save-every 100 --adapter-path adapters

Judge checkpoints by sampled generations on held-out prompts (verbatim
recitation of training tweets = overfit), not by loss alone.
