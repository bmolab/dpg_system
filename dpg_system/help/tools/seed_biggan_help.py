"""Pictures from the BigGAN ImageNet generator.

biggan_help.json is hand-made now (David added the mouse feeding 'category',
2026-11-21). This script seeded it and is kept for its text; it is not a
make_* script, so rebuild.py never runs it, and it refuses to overwrite the
page without --force. Edit the page's text in the patch itself (both copies:
the text_block's 'text' and its 'block' property).
"""
import sys, os
if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'biggan_help.json')) and '--force' not in sys.argv:
    sys.exit('biggan_help.json is hand-made; not overwriting (pass --force to reseed it)')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import FLT

body = """Pictures from BigGAN, a network trained on the ImageNet photographs to invent new
pictures of the 1000 kinds of thing in that collection (dogs, birds, tools,
landscapes, food...).

THE NODE:

biggan   one picture for each change of its inputs

WHAT FIXES A PICTURE:
Two things. The CLASS says what kind of thing it is. The LATENT, 128 numbers,
says everything else: the pose, the framing, the background, the light. The
same latent with a different class gives a related picture of something else.
Small changes to either give small changes to the picture, so moving them
smoothly makes the picture flow.

Whenever the class, the latent or the truncation changes, the node makes a new
picture and sends it from 'frame'. Nothing changes, nothing is sent.

CLASS:
'class' takes any of these:

207                           a class by number, 0 to 999
tabby                         a class by name, or the start or part of a name
tabby, volcano                several: an equal mix
tabby 0.3, volcano 0.7        a weighted mix: a number with a decimal point is
207 0.3 980 0.7               the weight of the class before it
1000 numbers                  a weight for every class, as a list or an array

The box then shows the full names it settled on. Mixes are where BigGAN gets
strange: half cat and half volcano is neither. Weights need not add up to 1;
pushing a weight past 1 exaggerates the class.

CATEGORY: SLIDING THROUGH THE CLASSES:
'category' takes one number, 0 to 999, meant to be fed a moving value (a mouse
position, a sensor, a slow ramp). A whole number is that class. In between,
the two neighbouring classes are mixed in proportion: 207.3 is 0.7 of class
207 and 0.3 of class 208. So a smoothly moving number gives a picture that
slides without a jump from each class into the next, all the way along the
list. Drag the box on the node to try it by hand. A single number with a
fraction sent to 'class' does the same.

BRUSH: A FADING TRAIL OF CLASSES:
Tick 'brush' and 'category' paints instead of selecting. Each class the moving
number passes over is set to full strength, then fades steadily to nothing over
'fade' seconds (0.2 to start with). The class under the newest value does not
fade. So a stroke leaves a trail whose oldest end dies first, and the picture
is the mix of where you are now and everything still fading: sweep quickly and
many classes blur together, slow down and the mix narrows, stop and it settles
on the class you stopped at, exactly as 'category' gives it without the brush.
A quick stroke paints every class it crosses, not only the ones the number
happened to land on.

The strengths are scaled to total 1 (many classes at full strength at once is
just noise). While a trail is fading the 'class' box shows how many classes are
alive; once it has settled the box shows the class. Sending anything to 'class'
wipes the trail.

The same thing can be built outside the node, with your own rules: send
'class' an array of 1000 numbers, one strength per class, as often as you like.

LATENT:
Send 128 numbers to 'latent' (a list, an array or a tensor; fewer are padded
with zeros). Numbers mostly between -2 and 2 are what the network was trained
with. 'seed' makes a latent from a number, the same one every time; 'randomize'
picks a new seed. 'latent out' sends the latent of each picture, so one you
like can be stored and returned to, or blended with another.

GLIDE:
'glide' (seconds) eases the picture from one class mix to the next instead of switching at once: each frame it moves part of the way, about two thirds in 'glide' seconds and nearly all of it in three times that. A stream of class mixes, such as neural_probe's 'class mix' looking at biggan's own pictures, is then followed slowly, and passing changes of mind blend through rather than flicker. 0 switches at once.

TRUNCATION:
The latent is multiplied by 'truncation' before use. Low values (0.3) give
typical, clean, similar pictures; 1.0 gives the most variety and the most
breakage.

SPEED:
The generator works in the background and always makes the newest request.
If latents arrive faster than it can keep up, the ones in between are skipped
and the patch does not slow down. The line at the bottom of the node shows the
time one picture takes. The smaller sizes are faster.

SIZES:
The 'size' option chooses pictures of 128, 256 or 512 pixels square. Each is a
separate network of about 230 MB, fetched from the internet the first time it
is used and kept after that.

SYNTAX:
biggan [128 | 256 | 512] [class]

EXAMPLE:
biggan
biggan 128
biggan 512 volcano

INPUTS and PARAMETERS:

latent:
128 numbers. Makes a picture.

class:
A number, a name, a mix, or 1000 weights (see CLASS above). Makes a picture.

category:
A position along the class list, 0 to 999; fractions mix the two neighbours.
Makes a picture.

brush:
Checkbox. 'category' paints a fading trail that settles on the newest class.

fade:
Seconds for a painted class to fade from full strength to nothing.

glide:
Seconds to ease into a new class; 0 = at once.

truncation:
0.02 to 1. Makes a picture.

seed:
A number that stands for a latent. Makes a picture.

randomize:
Button. A new seed.

OPTIONS:

size (biggan-deep-128, biggan-deep-256, biggan-deep-512), device.

OUTPUTS:

frame:
The picture: an array of height x width x 3 whole numbers, 0 to 255.

latent out:
The 128 numbers of the latent that picture was made from, before truncation.

RELATED:
neural_synth for pictures grown from inside a network; movie_writer to record
the stream; mgl_image to show it."""

MSG = {'font size': '24'}

WALK_SUB = {
    'name': 'make_latent_walk',
    'host': 'walk',
    'demo': [
        {'key': 'inw', 'init': 'in walk', 'pos': (40, 40), 'w': 150, 'h': 80},
        {'key': 'tk', 'init': 'tick', 'pos': (40, 150), 'w': 88, 'h': 42, 'props': {'': False}},
        {'key': 'ct', 'init': 'comment every frame of the patch, while walk is on',
         'pos': (160, 155), 'w': 400, 'h': 30},
        {'key': 'nr', 'init': 'np.random.normal 128', 'pos': (40, 220), 'w': 190, 'h': 150,
         'props': {'mean': 0.0, 'spread': 26.0}},
        {'key': 'cr', 'init': 'comment 128 new random numbers each time',
         'pos': (250, 275), 'w': 340, 'h': 30},
        {'key': 'sm', 'init': 'smooth 0.997', 'pos': (40, 400), 'w': 150, 'h': 70,
         'props': {'degree': 0.997}},
        {'key': 'cs', 'init': 'comment heavy smoothing: each number drifts slowly',
         'pos': (250, 420), 'w': 400, 'h': 30},
        {'key': 'out', 'init': 'out latents', 'pos': (40, 500), 'w': 150, 'h': 80},
    ],
    'links': [('inw', 'walk', 'tk', ''),
              ('tk', '', 'nr', ''),
              ('nr', 'random array', 'sm', 'in'),
              ('sm', 'out', 'out', 'latents')],
}

demo = [
    # what to make
    {'key': 'c0', 'comment': True, 'text': 'a class by name', 'pos': (30, 62)},
    {'key': 'm1', 'init': 'message', 'pos': (30, 105), 'w': 120, 'h': 42,
     'props': dict(MSG, **{'text in': 'tabby'})},
    {'key': 'm2', 'init': 'message', 'pos': (160, 105), 'w': 120, 'h': 42,
     'props': dict(MSG, **{'text in': 'volcano'})},
    {'key': 'c1', 'comment': True, 'text': 'a mix of two', 'pos': (30, 170)},
    {'key': 'm3', 'init': 'message', 'pos': (30, 213), 'w': 300, 'h': 42,
     'props': dict(MSG, **{'text in': 'tabby 0.5, volcano 0.5'})},
    {'key': 'c6', 'comment': True, 'text': 'drag: slide from class to class.\ntick brush on the node: leave a trail', 'pos': (30, 278)},
    {'key': 'cat', 'init': 'float', 'pos': (30, 321), 'w': 127, 'h': 42,
     'props': dict(FLT, **{'': 207.0})},
    {'key': 'c2', 'comment': True, 'text': 'truncation: typical ... varied', 'pos': (30, 386)},
    {'key': 'tr', 'init': 'float', 'pos': (30, 429), 'w': 127, 'h': 42,
     'props': dict(FLT, **{'': 0.5})},
    {'key': 'c3', 'comment': True, 'text': 'tick to wander through the latents', 'pos': (30, 494)},
    {'key': 'tog', 'init': 'toggle', 'pos': (30, 537), 'w': 45, 'h': 42},
    {'key': 'walk', 'init': 'p make_latent_walk', 'pos': (100, 537), 'w': 190, 'h': 70},

    # the generator
    {'key': 'c4', 'comment': True, 'text': 'randomize: another picture of the same class',
     'pos': (390, 62)},
    {'key': 'bg', 'init': 'biggan', 'pos': (390, 105), 'w': 300, 'h': 290,
     'props': {'class': 'golden retriever', 'category': 207.0, 'brush': False, 'fade': 0.2, 'truncation': 0.5, 'seed': 0}},

    # watching it
    {'key': 'c5', 'comment': True, 'text': 'the picture', 'pos': (760, 62)},
    {'key': 'ctx', 'init': 'mgl_context', 'pos': (760, 105), 'w': 404, 'h': 410,
     'props': {'auto_render': True, 'width': 256, 'height': 256,
               'display_width': 384, 'display_height': 384}},
    {'key': 'img', 'init': 'mgl_image', 'pos': (760, 540), 'w': 130, 'h': 80},
]
links = [('m1', '', 'bg', 'class'),
         ('m2', '', 'bg', 'class'),
         ('m3', '', 'bg', 'class'),
         ('cat', '', 'bg', 'category'),
         ('tr', '', 'bg', 'truncation'),
         ('tog', '', 'walk', 'walk'),
         ('walk', 'latents', 'bg', 'latent'),
         ('ctx', 'mgl_chain', 'img', 'mgl chain in'),
         ('bg', 'frame', 'img', 'texture')]
print(build('biggan', 'biggan - pictures invented by a network', body,
            demo, links, demo_width=1200, text_width=800, text_height=2100,
            subpatch=WALK_SUB))
