"""Gemma 4 chat, running locally."""

body = """A language model running on this machine, with the generation opened up.

THE NODES:

gemma_4       Gemma 4 12B, quantised. 8192 tokens of context
gemma_4_31b   the 31B model. 2048 of context, because it barely fits

Same node, different weights. The 31B is better and much slower, and its context
is short for a reason - at 31 billion parameters and 4096 of context it does not
fit in 32GB of unified memory alongside anything else.

The model is downloaded on first use and cached; the first run of either will
sit there for a long time before it says anything. Nothing is loaded until you
switch the node on, so having one in a patch costs nothing until you do.

Several nodes using the same model SHARE one copy of it - the weights are held
once, not per node. So a patch can have three gemma_4 nodes with different
system prompts for the price of one model in memory. Mixing gemma_4 and
gemma_4_31b in one patch does load both, and that is what will not fit.

IT IS NOT A CHATBOT NODE, IT IS A GENERATION YOU CAN REACH INTO:
Most of what is unusual here is about interrupting, steering and measuring the
generation while it happens, rather than about asking a question and waiting.

THREE WAYS TO STOP, AND THEY ARE DIFFERENT:

polite_stop     finish the current sentence and stop. The text ends properly.
interrupt       stop generating now, mid-word if need be.
hard interrupt  abandon it entirely.

Use polite_stop for anything an audience is reading. The other two exist for
when it has gone somewhere you do not want and waiting is worse than a broken
sentence.

'target_length' NUDGES, IT DOES NOT CUT:
It does not truncate. It makes the end-of-turn token progressively more likely
as the text approaches the length you asked for, so the model finds its own way
to finish at about the right size. Set it to 50 and you get something that reads
as a finished short answer, not a long answer with the end cut off.

'max_tokens' is the hard ceiling, and that one does cut.

'step' AND 'choice' - WRITING WITH IT RATHER THAN RECEIVING FROM IT:
'step' generates ONE token, forward or back. 'choice' then walks through the
alternatives the model was considering at that point, in order of how likely it
thought they were, and substitutes the one you pick - it sends a backspace and
the replacement.

So you can take a sentence one token at a time and choose a different branch
wherever you like, from what the model itself was weighing. It is a different
relationship to the text: not asking for output, but choosing a path through
what it was already prepared to say.

'show_probs' has to be on for the alternatives to exist.

'slowdown' PACES IT FOR READING:
Tokens otherwise arrive as fast as the machine manages, which is too fast to
read and looks nothing like writing. This holds them back. It is a performance
control, not a technical one.

THE SAMPLING CONTROLS, IN THE ORDER WORTH TOUCHING:

temperature       flatness of the choice. Low is predictable and repetitive,
                  high is surprising and eventually incoherent.
min_p             discards anything much less likely than the best candidate.
                  The one to reach for after temperature.
top_k / top_p     older ways of narrowing the field - a fixed number of
                  candidates, or enough to cover a share of the probability.
repeat_penalty    pushes against saying the same thing again.
seed              the same seed and the same settings give the same text.

SCORING TEXT YOU PUT IN, RATHER THAN TEXT IT MAKES:
With 'score_incoming_text' on, text you send is run through the model and each
token reported with how likely the model thought it was -
'input_token_score' per token, 'input_cumulative_score' as a running average.

This is a measure of how PREDICTABLE something is to the model. Ordinary prose
scores high, and something strange or specific scores low, so it can be used to
find the unusual parts of a text without generating anything at all.

'display_mode' picks what the layout display shows per token: temperature,
entropy, probability, or unnormalised probability. 'sigmoid scaler' and
'sigmoid offset' shape that reading into a usable range.

THINKING IS A SEPARATE CHANNEL:
Gemma 4 can reason before answering, and that reasoning comes out of 'thinking'
rather than 'output'. Keep them apart - the thinking is often more interesting
than the answer, and it is almost never what you want an audience to read.

SYNTAX:
gemma_4
gemma_4_31b

EXAMPLE:
gemma_4

INPUTS and PARAMETERS:

on / off:
Load the model and be ready. This is what takes the time.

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

slowdown:
Pace the output for reading.

score_incoming_text:
When on, incoming text is scored token by token against what the model expected there: how predictable it is. Sent from input_token_score and input_cumulative_score.

reset_input_score:
Start the running score again from zero.

thinking:
Whether it reasons before answering.

thinking in layout:
Whether that reasoning is also shown in llm_layout, in its 'thinking colour'.

n_ctx:
How much context, in tokens: how much of the conversation the model can see.

n_gpu_layers:
How many of the model's layers run on the GPU. -1 means all of them.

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
Display information, and anything marked as an action.

RELATED:
text_display to read the output in the patch.
context_tracker and prompt_composer to turn what it says into something else.
vision_describe if the thing you want described is a picture."""

# The page is laid out by hand: this file only holds its prose.
# derive_llm_help.py puts it on the page, so nothing is built here.
