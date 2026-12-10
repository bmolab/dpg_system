"""vision_describe_mlx: image captioning with small VLMs on MLX."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import FLT

body = """Looks at an image and describes it in words, on this machine, using MLX -
Apple's own machine-learning framework - rather than PyTorch.

WHY THIS ONE RATHER THAN THE OTHER vision_describe NODES:
It is much faster. The same models run 4 to 9 times faster through MLX than
through PyTorch on Apple silicon, with the same captions. Measured on webcam
frames (M1 Max, 384 pixels, one-sentence captions), seconds per caption:

lfm2.5-vl-450m   0.11     about 9 a second, 0.8 GB
qwen3.5-0.8b     0.17
qwen3.5-2b       0.32     the default - the best descriptions for the time
qwen3-vl-2b      0.29
gemma4-e2b       0.59     vision_describe_gemma runs this model in 4.2
qwen3.5-4b       0.66     the most detailed
qwen3-vl-4b      0.61

For comparison, vision_describe (moondream2) takes 1.65 and
vision_describe_smol at 256M about 1.0.

PICKING A MODEL:
Start with qwen3.5-2b. If you need answers faster than about three a second,
drop to lfm2.5-vl-450m - plainer sentences, and it occasionally invents a
detail, but nine a second. Go up to qwen3.5-4b only when the extra detail is
the point.

'model' is an option. Changing it loads the new model on the next frame and
lets go of the old one if no other vision_describe_mlx node is using it.
Several of these nodes naming the same model share one copy of it.

You can also give any mlx-vlm model on Hugging Face as the argument -
vision_describe_mlx mlx-community/SomeModel-4bit - and it will try to load it.

IT DROPS FRAMES, ON PURPOSE:
The model runs on its own thread, so the patch never waits for it. There is no
queue: while the model is busy, an arriving frame REPLACES whatever frame was
waiting, and only the most recent one is ever described.

Measured: 30 frames sent at 30 a second into lfm2.5-vl-450m gave 9 captions.

So do not expect one caption per frame. Drive whatever comes next from the
description ARRIVING, not from the frame going in.

ONLY WHAT HAS CHANGED - 'mode' set to 'changes':
Described frame after frame, a camera scene comes back as nearly the same
sentence over and over. In 'changes' mode the node describes the first frame
in full, then only reports what is new.

Each frame is shown to the model TOGETHER WITH the frame the last report was
about, and the model is asked to describe the new frame mentioning only what
is different. When the answer is "no change", nothing comes out of
'description' at all. When something has changed, out comes one sentence -
"the man is now holding a black vacuum cleaner hose" - and that frame becomes
the new reference.

Comparing with the last REPORTED frame, not the previous one, matters: a slow
drift adds up until it is worth saying, rather than being narrated as a string
of tiny movements.

THE MODEL IS NOT STUCK, IT IS QUIET:
With nothing changing, 'description' can stay silent for minutes. 'seconds'
still goes out after EVERY look the model takes, change or not - so 'seconds'
ticking with 'description' silent means "watching, nothing new". 'seconds'
stopping means the model really has stopped.

'image change' goes out for every frame checked: how different the picture is
from the reference frame, 0 to 1. It is the score of the part of the picture
that changed most, so a small object counts even when the rest is still.
Measured on webcam frames: camera noise 0.004, two nearly identical frames or a
brightness change about 0.05, a cup-sized object 0.09 to 0.25, a person moving
0.35 and up.

'min_image_change' skips the model when 'image change' is below it - no
question asked, no 'seconds'. It is 0 by default, so the model is always asked.
Watch 'image change' while nothing happens, and set this a little above what you
see: about 0.12 is a starting point. In tests it removed all 15 invented changes
in still scenes and kept every real movement, but a faint small object (about
0.09) is missed at that setting. 'image change' keeps flowing either way.

'reset' forgets what has been said: the next frame gets a full description
again. Changing the model or the mode does the same.

WHICH MODEL FOR CHANGES:
qwen3.5-2b is fine, at about 0.7 s a look (two pictures cost more than one).
On twelve webcam frames of someone moving around, it caught hands coming into
view, the vacuum hose being picked up and a door appearing. It is not free of
false reports: shown a frame and a slightly noisy, shifted or brightened copy
of it, it invented a change in 15 of 36 tries. If a still scene produces
reports, raise 'min_image_change'.
It also reports changes of position - "the man has moved to the left" - which
is true, but may be more than you want. qwen3.5-4b is about twice as slow and
no better at this. lfm2.5-vl-450m cannot compare two images at all; it answers
about the second picture as though it were alone.

'change_prompt' is the question asked about the two frames, and it is the main
control of how talkative changes mode is. Wording matters a lot to the small
models: an earlier, stricter prompt - "say only what has CLEARLY changed,
ignore small shifts of pose" - made qwen3.5-2b miss almost everything. Do not
give qwen3.5-2b examples of sentences either: it repeated them as if they had
happened. Keep the last words "answer exactly: no change", which is how the
node knows to stay silent.

IT IS A QUESTION, NOT JUST A CAPTION:
'prompt' is a real prompt. Ask something specific - "how many people are in
this?", "is anyone holding anything?" - and you get a short answer you can act
on, rather than a sentence you then have to search.

Send the prompt from a string or text node. A message node splits what you type
into separate words, and this inlet wants one string.

'max_image_dim' is the speed control: the image is scaled down to this before
the model sees it, 384 pixels by default. Raise it only when what you are asking
about is small in the frame.

'max_tokens' caps the length of the answer. It is a limit, not a target.

THE FIRST FRAME IS SLOW:
Nothing is loaded until the first image arrives. The very first time, the model
is downloaded (0.4 to 3 GB); after that it loads in a second or two, and the
first caption still pays a one-off warm-up of about a second.

'seconds' reports how long each caption took, so you can see what a model and
image size actually cost on this machine.

SYNTAX:
vision_describe_mlx
vision_describe_mlx <model>

EXAMPLE:
vision_describe_mlx lfm2.5-vl-450m

INPUTS and PARAMETERS:

image:
An RGB image as an array. Receiving one asks for a description - or replaces the
frame already waiting.

prompt:
What to ask about the image.

max_tokens:
The longest answer allowed.

max_image_dim:
What the image is scaled down to first. The main speed control.

reset:
Forget what has been said; the next frame is described in full. Matters only
in 'changes' mode.

model (option):
lfm2.5-vl-450m, qwen3.5-0.8b, qwen3.5-2b, qwen3.5-4b, qwen3-vl-2b, qwen3-vl-4b
or gemma4-e2b.

mode (option):
'describe' - every answer is a full description - or 'changes' - a full
description first, then only what has changed.

change_prompt (option):
In 'changes' mode, what the model is asked about the two frames.

min_image_change (option):
In 'changes' mode, skip the model when the picture has changed less than this.

OUTPUTS:

description:
The answer, as a string. It arrives whenever the model finishes - not on any
particular frame. In 'changes' mode it is silent when nothing has changed.

seconds:
How long the model took, after every look - including the ones that found no
change, so it doubles as a sign of life. Sent just before the description.

image change:
'changes' mode only: how different the picture is from the frame last
reported, 0 to 1, for every frame checked.

RELATED:
vision_describe, vision_describe_smol, vision_describe_qwen and
vision_describe_gemma are the PyTorch versions - slower, but the same inlets.
text_display is the place to put the answer where you can read it.
context_tracker will pull place, time and actors out of a stream of descriptions."""

demo = [
    {'key': 'tog', 'init': 'toggle', 'pos': (30, 62), 'w': 45, 'h': 42},
    {'key': 'cam', 'init': 'cv_camera', 'pos': (30, 115), 'w': 220, 'h': 140},
    {'key': 'c0', 'comment': True, 'text': 'any source of RGB frames will do',
     'pos': (30, 270)},

    {'key': 'sub', 'init': 'subsample 10', 'pos': (280, 115), 'w': 170, 'h': 80,
     'props': {'rate': 10}},
    {'key': 'c1', 'comment': True, 'text': 'optional - the node drops frames\nitself; this just spares it\nwork it would throw away',
     'pos': (280, 205)},

    {'key': 'msg', 'init': 'string', 'pos': (480, 62), 'w': 460, 'h': 42,
     'props': {'text in': 'Describe this scene in one sentence.',
               'font size': '24', 'width': 440}},
    {'key': 'c4', 'comment': True, 'text': 'or ask a specific question',
     'pos': (950, 70)},

    {'key': 'vd', 'init': 'vision_describe_mlx', 'pos': (480, 130), 'w': 320, 'h': 220,
     'props': {'model': 'qwen3.5-2b'}},
    {'key': 'c7', 'comment': True, 'text': 'try lfm2.5-vl-450m for speed,\nqwen3.5-4b for detail;\nmode changes: only what is new',
     'pos': (480, 345)},

    {'key': 'td', 'init': 'text_display', 'pos': (830, 130), 'w': 340, 'h': 240,
     'props': {'width': 320, 'height': 200, 'max_lines': 50,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'sec', 'init': 'float', 'pos': (830, 375), 'w': 120, 'h': 42, 'props': FLT},
    {'key': 'c9', 'comment': True, 'text': 'seconds per caption',
     'pos': (970, 385)},
]
links = [('tog', '', 'cam', 'on/off'),
         ('cam', '', 'sub', 'input'),
         ('sub', 'out', 'vd', 'image'),
         ('msg', 'string out', 'vd', 'prompt'),
         ('vd', 'seconds', 'sec', ''),
         ('vd', 'description', 'td', '###text in')]
print(build('vision_describe_mlx', 'vision_describe_mlx - fast captions on Apple silicon',
            body, demo, links, demo_width=1200, text_width=810, text_height=800))
