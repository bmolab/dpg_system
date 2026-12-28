"""Qwen3.6 35B-A3B, a mixture of experts running in this process on MLX."""

body = """A 35 billion parameter model that generates faster than a 12 billion one.

WHY IT IS FAST:
It is a mixture of experts: 35 billion parameters in total, but only about 3
billion are read for any one token. Generating is limited by how many bytes come
out of memory per token, so what matters is the 3 billion and not the 35. On this
machine, measured the same way:

qwen_moe (this node)   56 tok/s
gemma_4 12B            37 tok/s
bonsai_2 27B           21 tok/s
gemma_4 31B            16 tok/s

It is also the most capable of the four. It is not a trade-off - it wins on both
counts. What it costs is memory: 20 GB resident against bonsai_2's 7, which is
most of this machine, so the two do not sit in memory together comfortably. Use
one or the other rather than both.

IT RUNS IN THIS PROCESS, UNLIKE bonsai_2:
bonsai_2 has to drive a separate server, because its weight format needs a
llama.cpp fork. This model is ordinary enough to run through MLX inside
dpg_system, and that changes three things for the better.

THE MEASUREMENTS ARE EXACT, NOT SAMPLED:
'display_mode' entropy, probability and unnormalised probability are computed
over the WHOLE vocabulary - all 248320 tokens - because the logits are right
here. bonsai_2 can only see the forty candidates its server reports, so its
entropy is a floor rather than the figure. The candidate list carries RAW LOGITS,
as gemma_4's does, so 'sigmoid scaler' and 'sigmoid offset' behave the same way
in all three nodes.

'score_incoming_text' is exact for the same reason. bonsai_2 has to force each
token with a bias and read the value back; here the log-probability is simply
read off the distribution.

STEPPING BACK IS CHEAP, BUT NOT FREE:
30 of this model's 40 layers carry a recurrent state rather than a key-value
cache, and a recurrent state cannot be rewound a token at a time. So the node
keeps a snapshot of the state at the start of each turn and replays from there,
which puts a step back inside the current answer at about a twentieth of a
second. Stepping back further than the start of the turn rebuilds from the
beginning, at around 600 tokens a second.

'step' AND 'choice' WORK AS THEY DO ELSEWHERE:
'step' takes one token, forward or back. 'choice' walks the alternatives the
model was weighing and substitutes one. While free-running the node keeps the
model a step ahead of itself, which is worth about a fifth of the speed; the
moment you step, choose or slow it down it drops back to exact token-at-a-time
work. You do not have to do anything for that - it notices.

WHAT IT DOES NOT HAVE:
No 'reasoning_effort'. Bonsai 2's template takes one; this model's does not, and
injecting a sentence it was not trained on would be worse than leaving it out.

Everything else reads the same as bonsai_2: the three stops, target_length
nudging towards a length by making the ending likelier at a sentence end,
thinking on its own outlet, asides marked with a single asterisk going to
'actions_out', stale reasoning dropped between turns, and words read into the
model as they arrive.

SYNTAX:
qwen_moe
qwen_moe <model>    a hugging face id or a local path to MLX weights

EXAMPLE:
qwen_moe

INPUTS and PARAMETERS:

on / off:
Load the model and be ready. Twenty gigabytes, so this is what takes the time.

prompt:
Text to answer. Arriving here starts a reply, with any pre-prompt put in front.

pre-prompt:
Text put in front of the next prompt, once, then forgotten. Nothing is generated when it arrives.

streaming_prompt:
Text arriving a piece at a time, as it is typed, shown in the layout as it grows. '<backspace>' takes a character back; a double Enter submits it as the next prompt.

system_prompt:
Who it is being. Set before starting.

polite_stop:
Finish the current sentence, then stop.

interrupt:
Stop at the next token: the model is made to end its reply there.

hard interrupt:
End the reply at once, from outside, without waiting for the model. For when it will not stop.

step (+-1):
While stepping, +1 makes one more token and -1 takes the last one back.

choice (+-1):
Swaps the token just made for the next (+1) or previous (-1) of the model's alternatives at that place.

temperature:
How adventurous the choices are. Low is predictable, 1 is the model's own spread, high wanders.

top_k:
Only the k likeliest tokens are considered.

top_p:
Only the likeliest tokens that together make up this share of the probability are considered.

min_p:
Tokens less likely than this fraction of the likeliest one are dropped.

repeat_penalty:
Makes tokens used recently less likely. Above 1 discourages repetition.

seed:
Where the randomness starts. The same seed and settings give the same reply.

target_length:
A length to aim at, in tokens of answer. Near it, the reply is nudged to end at the next sentence end.

max_tokens:
A length not to exceed, in tokens. -1 means no limit.

stop_bias:
How hard the nudge toward target_length pushes.

slowdown:
Pace the output for reading.

score_incoming_text:
When on, incoming text is scored token by token against what the model expected there: how predictable it is. Sent from input_token_score and input_cumulative_score.

reset_input_score:
Start the running score again from zero.

show_probs:
Collect the candidate list for each token and show it in llm_layout.

display_mode:
What the layout colours each token by: temperature, entropy, probability or unnormed_probability.

sigmoid scaler:
How steeply a raw score turns into the unnormed_probability colour.

sigmoid offset:
Where that curve is centred.

thinking:
Whether it reasons before answering.

thinking in layout:
Whether that reasoning is also shown in llm_layout, in its 'thinking colour'.

keep thinking in context:
Keep earlier turns' reasoning in the context instead of dropping it.

read prompt as it arrives:
Read words into the model as they arrive rather than on submit. On by default.

candidates shown:
How many alternatives to collect for each token.

OUTPUTS: 

output:
The text, token by token as it comes.

thinking:
The reasoning, if there was any.

token_out / end / active:
Each token, a signal at the end, and whether it is generating.

input_token_score / input_cumulative_score:
How predictable the text you sent was.

layout_out / actions_out:
Display information, and anything marked as an unspoken aside.

RELATED:
bonsai_2 for a 27B model in seven gigabytes, when memory is short.
gemma_4 for a smaller model in this process.
text_display to read the output in the patch."""

# The page is laid out by hand, after gemma_4_help.json: this file only holds its prose.
# derive_llm_help.py puts it on the page, so nothing is built here.
