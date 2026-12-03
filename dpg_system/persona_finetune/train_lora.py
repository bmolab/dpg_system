"""Run `mlx_lm lora` with Gemma 4 thinking OFF and prompt masking that matches inference.

Two problems with stock mlx_lm training on Gemma 4 chat data:

1. mlx_lm's TokenizerWrapper turns thinking ON for any model that supports it,
   and the datasets give no way to override that. For Gemma 4 that inserts a
   `<|turn>system\\n<|think|>` turn before every example.

2. With thinking OFF, Gemma 4's *generation* prompt ends in an empty thought
   block (`<|turn>model\\n<|channel>thought\\n<channel|>`), but a rendered
   assistant turn has none (the template strips thought blocks out of assistant
   content). So the --mask-prompt offset runs 3 tokens into the reply, and the
   first tokens of every reply are never trained, and the model would train on
   a context it never sees at inference.

So each example is tokenized as exactly what inference sees, then the reply:

    apply_chat_template(messages[:-1], add_generation_prompt=True)   # masked
    + encode(reply + "<turn|>\\n")                                    # trained

Must run in the `mlx_train` env (Python 3.12, mlx-lm >= 0.32.2; the
dpg_system_2025 env is Python 3.10 and its mlx-lm cannot load gemma4_unified).

Usage (same arguments as `python -m mlx_lm lora`):
    /Users/drokeby/miniforge3/envs/mlx_train/bin/python train_lora.py \\
        --model mlx-community/gemma-4-12B-it-4bit --train --data data --mask-prompt ...
"""
import sys

from mlx_lm import tokenizer_utils
from mlx_lm.tuner import datasets

END_OF_TURN = "<turn|>\n"

_orig_apply = tokenizer_utils.TokenizerWrapper.apply_chat_template


def _apply_no_thinking(self, *args, **kwargs):
    kwargs.setdefault("enable_thinking", False)
    return _orig_apply(self, *args, **kwargs)


tokenizer_utils.TokenizerWrapper.apply_chat_template = _apply_no_thinking


def _tokenize(tokenizer, messages, tools, mask_prompt):
    if messages[-1].get("role") != "assistant":
        raise ValueError("each training example must end with an assistant turn")
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tools=tools, add_generation_prompt=True, return_dict=False
    )
    reply = tokenizer.encode(
        messages[-1]["content"] + END_OF_TURN, add_special_tokens=False
    )
    return (prompt + reply, len(prompt) if mask_prompt else 0)


def _chat_process(self, d):
    return _tokenize(self.tokenizer, d[self.chat_key], d.get("tools"), self.mask_prompt)


def _completions_process(self, d):
    messages = [
        {"role": "user", "content": d[self.prompt_key]},
        {"role": "assistant", "content": d[self.completion_key]},
    ]
    return _tokenize(self.tokenizer, messages, d.get("tools"), self.mask_prompt)


datasets.ChatDataset.process = _chat_process
datasets.CompletionsDataset.process = _completions_process

if __name__ == "__main__":
    from mlx_lm import lora

    sys.argv[0] = "mlx_lm.lora"
    lora.main()
