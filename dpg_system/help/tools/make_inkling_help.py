"""Inkling 2 Mini, running locally in a server process."""

body = """Thinking Machines' Inkling 2 Mini on this machine, in 14.6 GB of weights.

WHAT IT IS:
Inkling 2 Mini is an open-weights model from Thinking Machines Lab, released in
November 2026 under the Apache 2.0 licence. It is a LOOPED mixture of experts:
26 billion parameters are stored, but only about 3 billion are used for any one
token, and the middle twelve of its 24 layers are run three times over. The
loop is why it decodes more slowly than its active size suggests - about 25
tokens a second on an M1 Max, and 240 a second reading a prompt.

IT RUNS IN A SEPARATE PROCESS, LIKE bonsai_2:
The llama.cpp that dpg_system links against predates this model, so the node
starts llama-server as a child process and talks to it over the local network.
It needs a stock llama.cpp release new enough to know the model - build b12627
or later - unpacked into

    ~/.cache/inkling/llama-b<build>/

or pointed at by the INKLING_LLAMA_SERVER environment variable. Releases are at
github.com/ggml-org/llama.cpp (the macos-arm64 archive). The node says so
plainly if it cannot find one.

The model is downloaded on first use and cached - 15.7 GB, so the first run
takes a while. After that the server loads it in about twenty seconds. Nothing
happens until you switch the node on.

Several nodes using the same model SHARE one server process. Deleting a node
does not stop it; quitting dpg_system does.

THINKING CANNOT BE SWITCHED OFF IN THE MODEL ITSELF:
Inkling's reasoning is set by a number, the 'Thinking effort level', which the
node writes into the conversation the way the model's own template does. Even
at zero the model still reasons a little. So with the 'thinking' checkbox off,
the node goes further: it opens the model's answer for it, so there is no
thought to write and it answers directly. With 'thinking' on it opens the
thought instead, and the reasoning comes out of 'thinking' rather than 'output'.

'reasoning_effort' sets how hard it thinks when thinking is on:

max       0.99, the deepest
high      0.9, the model's own default
medium    0.7
low       0.2
minimal   0.1

The model card warns that it sometimes gets stuck in long reasoning loops. Set
'max_tokens' if that matters - it is the hard ceiling.

THE TURN FORMAT IS ITS OWN:
Inkling marks every part of a conversation with its own tokens and no line
breaks, and one token closes the thought AND the answer. The node tells the two
apart by which one is open, so a thought ending never ends the turn. None of
this is visible in the output, which carries only the words.

EVERYTHING ELSE WORKS AS IN bonsai_2:
Stepping and choosing, the three stops, the end-of-turn nudge, unspoken asides,
reading a spoken prompt as it arrives, and scoring incoming text are all the
same code - the bonsai_2 page explains each in full. Briefly:

polite_stop     finish the current sentence and stop.
interrupt       stop generating now, mid-word if need be.
hard interrupt  abandon it entirely.

'target_length' nudges the ending to come at about that many tokens of ANSWER,
at a sentence end; it never pushes while the model is thinking. 'max_tokens'
cuts.

'step' generates one token, forward or back, and 'choice' walks the
alternatives the model was weighing ('show_probs' must be on).

Earlier turns' thinking is dropped from the context before each new turn, as
the model's own template does; 'keep thinking in context' keeps it.

THE LAYOUT DISPLAY:
'layout_out' carries every token with what the model knew about it, for
llm_layout to set as text. Below, that layout is drawn by mgl_image into an
mgl_context: 'colour_mode' on llm_layout picks what the colour shows -
temperature, entropy or probability - and 'show_probs' on this node adds the
list of alternatives at each step. Entropy and probability are worked out from
the forty candidates the server reports rather than the whole vocabulary.

SYNTAX:
inkling_2
inkling_2 IQ3_XXS       a smaller 11.7 GB file, for a GPU shared with rendering
inkling_2 Q4_K_XL       a larger 17.6 GB file
inkling_2 <path.gguf>   a particular file

EXAMPLE:
inkling_2

INPUTS and PARAMETERS:

on / off:
Start the server and be ready. This is what takes the time.

prompt / pre-prompt / streaming_prompt:
What to answer, what to put before it, and text arriving a piece at a time.

system_prompt:
Who it is being. Set before starting.

polite_stop / interrupt / hard interrupt:
The three stops, in increasing rudeness.

step (+-1) / choice (+-1):
One token at a time, and which of the alternatives.

temperature / top_k / top_p / min_p / repeat_penalty / seed:
The sampling. Thinking Machines recommend temperature 1.0.

target_length / max_tokens / stop_bias:
A length to aim at, a length not to exceed, and how hard the aim pushes.

slowdown:
Pace the output for reading.

thinking:
Whether it reasons before answering.

thinking in layout:
Whether that reasoning is also shown in llm_layout, in its 'thinking colour'.

reasoning_effort (option):
How hard it reasons when thinking is on.

n_ctx / n_gpu_layers:
How much context, and how much runs on the GPU. The model will take a million
tokens of context; 16384 is a working default, and its memory cost is small.

read prompt as it arrives / stream_chunk / separate_actions /
keep thinking in context / score_incoming_text / server_log:
As in bonsai_2.

OUTPUTS:

output:
The answer, token by token as it comes.

thinking:
The reasoning, if there was any.

token_out / end / active:
Each token, a signal at the end, and whether it is generating.

input_token_score / input_cumulative_score:
How predictable the text you sent was.

layout_out / actions_out:
Display information for llm_layout, and anything marked as an action.

RELATED:
bonsai_2 for the same interface on a 27B model in 7.2 GB.
qwen_moe for a faster mixture of experts, in this process.
llm_layout, mgl_context and mgl_image for the layout display below."""

# The page is laid out by hand, after gemma_4_help.json: this file only holds its prose.
# derive_llm_help.py puts it on the page, so nothing is built here.
