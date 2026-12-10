"""latent_walker: biggan latents that keep the length the network expects."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import FLT

body = """Makes latents for biggan: where to go, how fast, and pushes from your own
controls, without the picture going bland or strange on the way.

WHY NOT JUST RANDOM NUMBERS:
BigGAN was trained on latents of 128 numbers, each drawn from the normal
distribution. In 128 dimensions almost all of those have nearly the same
length, about 11.3 (the square root of 128). They lie on the surface of a
sphere, and the network only learned to read that surface.

On the sphere, the DIRECTION decides the picture. The LENGTH decides how
typical or strange it is.

Random numbers from an even range mix the two up: widening the range makes
the picture both different and stranger at once. Averaging or blending two
latents in a straight line cuts through the inside of the sphere. The latent
gets shorter, and the picture goes bland and generic halfway between.

This node keeps a direction on the sphere and moves it along the surface. It
sends direction x length x 11.3 every frame it moves, and nothing while it is
still.

WHERE TO GO:
'seed' picks a direction; the same seed always gives the same one. 'next'
picks a random seed. 'target' takes any 128 numbers, for example a latent
that biggan sent from 'latent out', and uses only their direction.

The latent then glides there along the sphere. 'glide' is the time constant
in seconds: after one 'glide' about two thirds of the way is covered. 0 jumps.
The label shows how far is left, in degrees. 90 degrees is an unrelated
picture.

WANDERING:
'wander' sets the target drifting by itself, in radians a second. 1.57 (a
quarter turn) is an unrelated picture, so 0.05 to 0.2 is a slow dream.
'turn' is how quickly the drift changes course: 0 goes straight round a great
circle, 1 curves gently, 5 meanders. While wandering, the latent still glides
after the target, which smooths the path further.

CONTROLS:
'controls' takes a list of numbers, a few or many: sensor values, joint
angles, a mouse position. Each number pushes the latent along a direction of
its own, 'reach' radians for each unit. The directions are all at right angles
to each other, so one control does not undo another. When the controls return
to 0, the picture returns to where the walk is.

The directions are chosen at random and are fixed, so the same gesture
always gives the same change. They do not have a meaning of their own; what
each one does depends on the class. Try another set with the 'directions'
option.

LENGTH AND TRUNCATION:
'length' 1 is the normal sphere. Leave it there and use biggan's 'truncation'
to choose between typical (low) and varied (high). Truncation stops at 1;
past that, raise 'length' to push further from what the network knows. Below
1 is like lowering truncation.

SYNTAX:
latent_walker

INPUTS and PARAMETERS:

target:
128 numbers. Their direction becomes the target.

seed:
A whole number; its direction becomes the target.

next:
Pick a random seed.

glide:
Seconds to cover about two thirds of the way. 0 jumps.

wander:
How fast the target drifts by itself, in radians a second. 0 stays.

turn:
How quickly the drift changes course.

controls:
A list of numbers, each pushing along its own direction.

reach:
Radians of push for each unit of a control.

length:
How long the latent is, compared with the usual 11.3.

directions (option):
Which set of directions the controls use.

OUTPUTS:

latent:
128 numbers for biggan's 'latent' input, every frame the latent moves.

RELATED:
biggan makes the pictures. class_inject disturbs the class side the way this
node moves the latent side."""

demo = [
    {'key': 'c1', 'comment': True, 'text': 'a slow wander, with a push from the messages', 'pos': (30, 62)},
    {'key': 'm1', 'init': 'message', 'pos': (30, 105), 'w': 130, 'h': 42,
     'props': {'text in': '1 0', 'font size': '24'}},
    {'key': 'm2', 'init': 'message', 'pos': (170, 105), 'w': 130, 'h': 42,
     'props': {'text in': '0 1', 'font size': '24'}},
    {'key': 'm3', 'init': 'message', 'pos': (310, 105), 'w': 130, 'h': 42,
     'props': {'text in': '0 0', 'font size': '24'}},
    {'key': 'lw', 'init': 'latent_walker', 'pos': (30, 170), 'w': 220, 'h': 330,
     'props': {'wander': 0.1, 'glide': 1.0}},
    {'key': 'c2', 'comment': True, 'text': 'click next to glide to a new seed', 'pos': (30, 520)},
    {'key': 'tr', 'init': 'float', 'pos': (470, 105), 'w': 130, 'h': 42,
     'props': dict(FLT, **{'': 0.5})},
    {'key': 'c3', 'comment': True, 'text': 'truncation', 'pos': (610, 112)},
    {'key': 'bg', 'init': 'biggan', 'pos': (330, 170), 'w': 330, 'h': 330},
    {'key': 'ctx', 'init': 'mgl_context', 'pos': (720, 105), 'w': 316, 'h': 384,
     'props': {'auto_render': True, 'width': 512, 'height': 512,
               'display_width': 300, 'display_height': 300}},
    {'key': 'img', 'init': 'mgl_image', 'pos': (720, 520), 'w': 88, 'h': 80},
]
links = [('m1', 'message out', 'lw', 'controls'),
         ('m2', 'message out', 'lw', 'controls'),
         ('m3', 'message out', 'lw', 'controls'),
         ('lw', 'latent', 'bg', 'latent'),
         ('tr', 'float out', 'bg', 'truncation'),
         ('bg', 'frame', 'img', 'texture'),
         ('ctx', 'mgl_chain', 'img', 'mgl chain in')]
print(build('latent_walker', 'latent_walker - moving through biggan without going bland', body,
            demo, links, demo_width=1080, text_width=800, text_height=1300))
