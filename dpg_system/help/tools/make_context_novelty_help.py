"""context_novelty: pass on only what a stream of descriptions adds."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import FLT

body = """Takes a stream of descriptions of one scene and passes on only what is new.

A vision model says nearly the same thing again and again. This node remembers
what it has been told, and lets through only what has not been said. It is made
for a camera watching a stage: what performers do to each other counts most.

HOW IT DECIDES:
Each description is split into facts. Each fact is compared with everything
remembered, not only with the last description. So leaving out the table once
and mentioning it again does not make the table news.

Each fact has two levels from 0 to 1. 'seen' rises when a description mentions
it. 'told' goes to 1 when it is passed on. Both fade when it stops being
mentioned. The novelty of a fact is its weight x seen x (1 - told).

The first description goes through whole (unless 'speaking' is connected).
After that, 'new' is silent unless a
fact reaches 'threshold'.

THE KINDS OF FACT, and their starting weights:

interaction  1.0    one person doing something to or with another
event        0.95   entering, falling, kneeling, running, hitting
emotion      0.95   weeping, smiling, or any act done angrily, sadly...
action       0.8    anything else someone does
performer    0.7    a person not mentioned before
posture      0.5    standing, sitting, lying, leaning
thing        0.5    furniture, objects, scenery

With the starting settings, an interaction, event or emotion passes on first
mention. An ordinary action needs two mentions, so that one slip of the vision
model is less likely to get through. Things need four.

Actions are forgotten within a few descriptions, so a second embrace later is
news again. Things and people are remembered for much longer.

SPEAKING THE RESULT - choosing what to say, and when:
Connect 'new' to 'text to speak' on eleven_labs, and 'speaking' on eleven_labs
back to 'speaking' here. Set 'when busy' on eleven_labs to 'interrupt'.

The node then holds its facts and sends the most important one when the voice
is free. Nothing goes through whole, not even the first description.

Just after a phrase, only important facts are sent. As the silence goes on, the
bar drops, so scenery fills the quiet. A waiting fact loses importance with
time, and is dropped when it is too old.

An important fact cuts in on a phrase that matters much less, unless that
phrase has less than a second left. A phrase that was cut off may be said later,
if it is still true.

With nothing connected to 'speaking', new facts are sent at once.

WHO 'THEY' ARE:
Vision models often say 'they', 'he' or 'she' about people from an earlier
description. The node remembers who was named lately, and says 'the man and
the woman are embracing' rather than 'they are embracing'. 'They' is only
filled in for two or three people. With more people on stage, it may name the
wrong ones; if no one fits, the word stays as it is.

On an empty stage, 'they' means the things named last: 'the two empty chairs
are waiting'.

NAME, SHORT LINE, PRONOUN:
When several sentences in a row are about the same subject, the node does not
repeat the full name each time. It names the subject, then mostly leaves the
name out, uses a pronoun now and then, and names it again every few lines:

The man in the grey coat.
Reading a letter.
He folds the letter.
Puts the letter in his pocket.
The man in the grey coat is walking to the window.

The name is also said again after 20 seconds, or after more than 6 seconds of
silence. 'name again every' sets how many lines that takes.

This only works while 'speaking' is connected.

WHAT IT DOES NOT DO:
It does not report that someone or something has gone. A description leaving
something out does not prove that it left.
It only knows what the vision model says. A made-up interaction passes at once;
raise 'confirm' if that happens.
It tells people apart by gender and clothing colour, so two men described only
as 'a man' are treated as one.

WHAT TO ASK THE VISION MODEL:
Use vision_describe_mlx in 'describe' mode. Do not ask about performers, drama
or emotions: when tested, small models then made up people and musical
instruments. Plain questions worked better:

In one sentence, say what each person you can clearly see is doing.

SYNTAX:
context_novelty

INPUTS and PARAMETERS:

description:
One description, as a string.

reset:
Forget everything. Send it when the
scene or the camera changes.

threshold:
How new a fact must be to pass. Lower lets more through.

confirm:
How many mentions it takes to believe a fact. At 1 everything is believed at
once. Around 4 is cautious and slower.

fade:
How many descriptions it takes for a finished action to be half forgotten.
People and things are remembered 12 to 16 times longer.

speaking:
Whether the voice is busy. Connecting it turns on the choosing described above.

patience:
How many seconds of silence it takes for the bar to drop by half. Lower fills
silences sooner.

interrupt margin:
How much more important a fact must be to cut in. 2 never cuts in.

letters per second (option):
How fast the voice talks, used to judge how much of a phrase is left.

name again every (option):
How many lines in a row about the same subject before its full name is said
again. 4 to start with. At 1 the name is said every time.

interaction weight ... thing weight (options):
How much each kind of fact matters. At 0 that kind never passes.

OUTPUTS:

new:
The new facts as one string, the most novel first. Silent when nothing is new.

novelty:
0 to 1, for every description, including those that pass nothing. It also
shows that descriptions are still arriving.

new facts:
The same facts as a list of [text, kind, novelty].

registry:
Everything remembered, as a list of [text, kind, seen, told].

waiting:
With 'speaking' connected: the most important facts not yet said, as a list of
[text, kind, importance].

RELATED:
context_tracker does the opposite: it keeps established context going.
vision_describe_mlx makes the descriptions."""

demo = [
    {'key': 'm1', 'init': 'message', 'pos': (30, 70), 'w': 560, 'h': 42,
     'props': {'text in': 'A man and a woman stand on a stage.', 'font size': '24', 'width': 540}},
    {'key': 'm2', 'init': 'message', 'pos': (30, 120), 'w': 560, 'h': 42,
     'props': {'text in': 'A woman stands near a man on a stage.', 'font size': '24', 'width': 540}},
    {'key': 'm3', 'init': 'message', 'pos': (30, 170), 'w': 560, 'h': 42,
     'props': {'text in': 'The man embraces the woman.', 'font size': '24', 'width': 540}},
    {'key': 'm4', 'init': 'message', 'pos': (30, 220), 'w': 560, 'h': 42,
     'props': {'text in': 'A man hugs a woman.', 'font size': '24', 'width': 540}},
    {'key': 'c1', 'comment': True, 'text': 'click from the top down: the second\nand the last say nothing new', 'pos': (30, 270)},
    {'key': 'cn', 'init': 'context_novelty', 'pos': (620, 70), 'w': 260, 'h': 240},
    {'key': 'td', 'init': 'text_display', 'pos': (910, 70), 'w': 340, 'h': 240,
     'props': {'width': 320, 'height': 200, 'max_lines': 50, 'autoscroll': True, 'font size': '24'}},
    {'key': 'nv', 'init': 'float', 'pos': (910, 330), 'w': 120, 'h': 42, 'props': FLT},
    {'key': 'c2', 'comment': True, 'text': 'novelty of each description', 'pos': (1050, 340)},
]
links = [(m, 'message out', 'cn', 'description') for m in ('m1', 'm2', 'm3', 'm4')]
links += [('cn', 'new', 'td', '###text in'), ('cn', 'novelty', 'nv', '')]
print(build('context_novelty', 'context_novelty - only what is new', body, demo, links,
            demo_width=1270, text_width=810, text_height=800))
