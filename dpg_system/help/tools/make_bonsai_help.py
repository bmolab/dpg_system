"""Bonsai 2 27B, running locally in a server process."""

body = """A 27 billion parameter model on this machine, in 7.2 GB of weights.

WHAT IT IS:
Bonsai 2 is PrismML's compression of Qwen3.8 27B down to ternary weights - a
little over two bits each. A model this size normally needs 54 GB and a big
graphics card; this one fits in memory alongside everything else you are running
and generates at about 20 tokens a second on an M1 Max.

IT RUNS IN A SEPARATE PROCESS, AND NEEDS A PARTICULAR BINARY:
Unlike gemma_4, which loads the model inside dpg_system, this node starts
llama-server as a child process and talks to it over the local network. That is
not a design preference - Bonsai 2's weight format and its activation transform
are not in stock llama.cpp, so the version dpg_system links against cannot read
these files at all.

You need a binary from PrismML's fork, unpacked into

    ~/.cache/bonsai/llama.cpp-prism-<build>/

or pointed at by the BONSAI_LLAMA_SERVER environment variable. Releases are at
github.com/PrismML-Eng/llama.cpp. The node says so plainly if it cannot find
one.

A stock llama.cpp build is worse than useless here: it reads an older ternary
format without complaining and produces fluent nonsense.

The model itself is downloaded on first use and cached - 7.2 GB, so the first
run takes a while. After that the server starts in a second or two. Nothing
happens until you switch the node on.

Several nodes using the same model SHARE one server process. Deleting a node
does not stop it; quitting dpg_system does.

THINKING IS OFF UNTIL YOU SWITCH IT ON, AND WORTH UNDERSTANDING:
With 'thinking' on, Bonsai 2 reasons before answering. The reasoning comes out of 'thinking' rather
than 'output' - keep them apart, since the thinking is often more interesting
than the answer and almost never what an audience should read.

The 'thinking' checkbox does not ask the model nicely. With it off, the node hands
the model a thought block that is already closed, so there is nothing for it to
reason into and it answers directly. That is faster and blunter.

'reasoning_effort' sets how hard it thinks when thinking is on: xhigh is the
model's own default, medium is shorter and quicker. low is offered because the
template accepts it, but this model largely ignores it.

IT IS NOT A CHATBOT NODE, IT IS A GENERATION YOU CAN REACH INTO:
Everything gemma_4 does for steering a generation while it happens is here and
works the same way.

THREE WAYS TO STOP, AND THEY ARE DIFFERENT:

polite_stop     finish the current sentence and stop. The text ends properly.
interrupt       stop generating now, mid-word if need be.
hard interrupt  abandon it entirely.

Use polite_stop for anything an audience is reading.

'target_length' NUDGES, IT DOES NOT CUT:
It makes the end of the turn progressively more likely as the text approaches
the length you asked for, and only at a sentence end, so the model finds its own
way to finish at about the right size. 'stop_bias' is how hard that push is.
'max_tokens' is the hard ceiling, and that one does cut.

It counts the ANSWER, not the reasoning, and it never pushes while the model is
still thinking. That matters here: at xhigh effort the thought alone runs past
any modest target, and a nudge applied inside it ends the turn before the answer
starts - the model reasons and then says nothing.

'separate_actions' - UNSPOKEN ASIDES, AND WHY IT IS OFF BY DEFAULT:
Asked to, this model marks anything unspoken with a single asterisk at the start
of the phrase - *Looks around the room.* - and 'separate_actions' sends those to
'actions_out' instead of 'output', so a speech synthesiser on 'output' never says
them.

Three things about how it reads the text, each of which was a bug first:

The closing asterisk usually arrives FUSED to punctuation, as '.*' or '*.'
rather than on its own, so any token carrying a single asterisk closes an aside.

An aside also ends at the END OF ITS LINE. Without that, an aside the model never
closed swallowed the speech that followed it and handed it back one phrase later
- the asides stayed silent until the next spoken phrase, then everything came out
at once, a whole phrase out of step.

DOUBLED asterisks never mark an aside. This model uses **bold** for emphasis on
words it IS speaking, and diverting those took words out of the speech. What it
cannot tell apart is single-asterisk *italic*, which looks exactly like a
one-word aside and so goes unspoken.

It is off by default because with it on a markdown bulleted list reads as asides,
one line at a time - fine when you are working with a performer, wrong when you
just want the text.

STALE REASONING IS DROPPED BETWEEN TURNS:
Each new turn removes the previous turns' thinking from the context, which is
what the model's own template does by default. Left in, several turns of visible
deliberation give the model its own earlier reasoning to imitate and it begins
restating the previous answer rather than writing a new one - and the context
fills up several times faster: five turns came to 248 tokens with it dropped
against 876 with it kept. 'keep thinking in context' turns that off if you want
the whole trace kept.

Taking something out of the middle of the context costs the server a re-read of
everything after the gap, because this model's attention cannot shift a cache.
That happens in the pause AFTER an answer rather than before the next one, so it
does not show up as a wait before the model starts speaking. With thinking off
there is nothing to drop and nothing to pay.

'read prompt as it arrives' - FOR SPEECH DRIVING THE PROMPT:
With this on, words arriving at 'streaming_prompt' are read into the model as
they come rather than all at once when you submit, so the model has already
processed the sentence by the time you finish it. A spoken prompt of about forty
tokens starts answering in 0.31s instead of 0.65s - a third of a second saved,
and it grows with the length of what was said.

Nothing happens until the node is switched on; typing a character is not what
pulls seven gigabytes of weights into memory. The reading happens off the main
thread, so the editor keeps drawing.

The real reason to use it is 'score_incoming_text': with both on, every word is
scored AS IT ARRIVES, so 'input_token_score' reports how expected each word was
while the person is still speaking, and 'input_cumulative_score' tracks the
running average. That signal does not exist if you hand over the whole sentence
at once.

Three things it handles that are easy to get wrong. The whole utterance is
re-tokenised on each read rather than the new words alone, because a byte-pair
merge can reach across a word boundary - the result is byte-identical to the
sentence arriving whole. A recogniser that revises what it already said is fine:
the tokens back to the first difference are dropped and re-read. And an utterance
abandoned before submitting is taken back out of the context entirely, system
block included.

Bear in mind that a spoken prompt commits the turn early, so the model is holding
your half-finished sentence. That is the point, but it means the one server slot
is busy reading while you speak - reading and generating do not overlap.

IT IS THE SMALLER SAVING, THOUGH:
If the wait before the model speaks matters, thinking costs far more than
prefill. With thinking on the model spends 100 to 130 tokens reasoning before the
first spoken word, which is five to seven seconds. Turning thinking off brings
that to about half a second. Do that first; this is worth a third of a second on
top.

'stream_chunk' - HOW MANY TOKENS IT ASKS FOR AT A TIME:
While it is free-running the node takes a short run of tokens per request rather
than one at a time, which is about 11% faster - asking per token spends around
5 ms of round trip on every one. The default of 8 recovers effectively all of
that while still re-reading the sampling controls often enough that moving the
temperature mid-generation is felt within about half a second. Set it to 1 to
have every token re-read everything, at that 11%.

It applies only while free-running. Stepping takes one token at a time by
definition, 'slowdown' is already spending far more than the round trip, and the
last stretch before target_length goes back to one at a time so the ending nudge
keeps working exactly as described above.

'step' AND 'choice' - WRITING WITH IT RATHER THAN RECEIVING FROM IT:
'step' generates ONE token, forward or back. 'choice' then walks the
alternatives the model was weighing at that point and substitutes the one you
pick. Stepping back here costs nothing: the server keeps everything before the
point you stepped back to, so only the new tail is recomputed.

'show_probs' has to be on for the alternatives to exist.

THE SAMPLING CONTROLS, IN THE ORDER WORTH TOUCHING:

temperature       flatness of the choice. Low is predictable and repetitive,
                  high is surprising and eventually incoherent.
min_p             discards anything much less likely than the best candidate.
top_k / top_p     older ways of narrowing the field.
repeat_penalty    pushes against saying the same thing again.
seed              the same seed and the same settings give the same text.

The model's own recommended settings are the defaults here: temperature 1.0,
top_p 0.95, top_k 20 for thinking, and temperature 0.7 with top_p 0.8 without.

SCORING TEXT YOU PUT IN, RATHER THAN TEXT IT MAKES:
With 'score_incoming_text' on, text you send is run through the model and each
token reported with how likely the model thought it was - 'input_token_score'
per token, 'input_cumulative_score' as a running average. Ordinary prose scores
high and something strange scores low, so it finds the unusual parts of a text
without generating anything.

'display_mode' picks what the layout display shows per token: temperature,
entropy, probability, or unnormalised probability. Because the model is across a
process boundary, those last three are worked out from the forty candidates the
server reports rather than the whole vocabulary - close to exact when the model
is confident, a slight underestimate of entropy when it is not.

SYNTAX:
bonsai_2
bonsai_2 27B_1bit      the smaller 5.95 GB pack
bonsai_2.5             Bonsai 2.5: better at code and tools
bonsai_2 <path.gguf>   a particular file

EXAMPLE:
bonsai_2

INPUTS and PARAMETERS:

on / off:
Start the server and be ready. This is what takes the time.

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

read prompt as it arrives:
Read words into the model as they arrive rather than on submit. On by default.

stream_chunk:
Tokens taken per request while free-running. 8 by default, 1 for per-token.

separate_actions:
Send unspoken asides - a single asterisk at the start of a phrase - to
'actions_out' rather than 'output'. Off by default.

keep thinking in context:
Keep earlier turns' reasoning in the context instead of dropping it.

score_incoming_text:
When on, incoming text is scored token by token against what the model expected there: how predictable it is. Sent from input_token_score and input_cumulative_score.

reset_input_score:
Start the running score again from zero.

n_ctx:
How much context, in tokens: how much of the conversation the model can see. The model will take 262144 of context; 8192 is a working default.

n_gpu_layers:
How many of the model's layers run on the GPU. -1 means all of them.

thinking:
Whether it reasons before answering.

thinking in layout:
Whether that reasoning is also shown in llm_layout, in its 'thinking colour'.

reasoning_effort (option):
How hard it reasons when thinking is on.

server_log:
Show what the server process is saying, once it is past loading.

OUTPUTS: 

output:
The text, token by token as it comes.

thinking:
The reasoning, if there was any.

token_out:
Each token's id as it is generated.

end:
A bang when generation ends.

active:
1 while generating, 0 when it stops.

input_token_score:
For each token of incoming text: the token, its log probability, and its unnormalised probability. Needs 'score_incoming_text' on.

input_cumulative_score:
The running averages of those two scores since the last reset, and the token count.

layout_out:
Messages for llm_layout: each token as it is added, and display commands. Patch it to an llm_layout to see the reply laid out.

actions_out:
Asides marked with single asterisks, such as *Looks around the room.*, sent here instead of 'output' when separate_actions is on.

RELATED:
gemma_4 for a smaller model loaded in this process rather than beside it.
text_display to read the output in the patch.
context_tracker and prompt_composer to turn what it says into something else."""

# The page is laid out by hand, after gemma_4_help.json: this file only holds its prose.
# derive_llm_help.py puts it on the page, so nothing is built here.
