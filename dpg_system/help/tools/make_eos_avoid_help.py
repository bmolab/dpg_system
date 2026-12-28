"""eos_avoid: steer Eos lights so their beams miss a tracked person."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

body = """Keeps a set of moving lights OFF a tracked person: each light's focus moves
out of the way when its beam would land on them, and goes back when they leave.

THE NODE:

eos_avoid    sends x_focus / y_focus / z_focus to a list of Eos channels

SEVERAL PEOPLE:
'tracker', 'tracker 2' and 'tracker 3' each take a vive_tracker's position.
Each counts only while it is live ('lost after'), so one, two or three people
all work.

shadow   every beam must clear every body. A light dodges round the shadow of
         whichever person blocks it; every spot it tries is checked against
         all of them, so getting out of one person's way never puts it on
         another.
push     the spot is pushed out of each person's circle. In push colour the
         pushes combine - 1 - (1-a)(1-b)(1-c) - so two people near a light
         make it redder than one.
mirror, ring, offset
         the lights are shared out: light 1 follows tracker 1, light 2
         tracker 2, light 3 tracker 3, light 4 tracker 1, and so on (among the
         trackers that are live).

MODES:
'mode' picks how the lights relate to the tracker. All five send per-channel
focus; only 'shadow' uses fixture positions, only 'push colour' sends colour.

shadow   avoid properly: beams steered round the body (see below)
push     lights on their homes; when the tracker comes within 'radius' of a
         home (on the floor plan), that light's spot is pushed out to the
         radius, straight away from the tracker
push colour  push, and each light's colour shows how hard it is pushed:
         blue (not pushed), turquoise, green, yellow, orange, red (the
         tracker right on its home), blended linearly. 'colour system' picks
         the parameters: cmy (the default) sends cyan / magenta / yellow
         flags, 100 minus red / green / blue, for moving heads that mix by
         subtraction; rgb sends red / green / blue, 0-100, for LED fixtures
         (lime is left alone).
mirror   every light on the tracker's mirror image through 'mirror centre'
         (an option, 'x y') - walk left, the light goes right
ring     the lights spread round a circle of 'radius' about the tracker,
         turned by 'ring rotation' degrees - they surround the performer
offset   every light at the tracker plus 'follow offset' ('dx dy') - it
         follows at a distance

mirror, ring and offset put the focus at 'floor z', and hold still when the
tracker is lost; shadow and push go back to the homes.

WHAT 'shadow' DOES:
Each light has a HOME - the stage point it focuses on when no one is in the
way. The person is a body standing on the floor at the tracker's x/y, 'body
height' tall (higher only if the tracker is held above that), padded by
'radius'. The tracker's height does not otherwise matter, so a z offset that
is a little off does not stop it working.

When a light's beam - from the fixture to its home - would pass within
'radius' of that body, the focus moves to the edge of the shadow the padded
body casts on the floor, as the fixture sees it. As the person moves, the
focus slides ROUND that edge, the short way, so the beam goes around them
instead of sweeping across them. When the home is clear again, the focus
glides back to it.

Someone standing still on a home spot does not make the light wander: the
focus stays on whichever side it went to first.

HOMES:
'homes' is one point, 'x y z', shared by every light, or one point per
channel in channel order: '0 0 0, 1 0 0, 2 0 0'. The numbers are Eos focus
coordinates, as x_focus / y_focus / z_focus take them. A list can also be sent
in, so another part of the patch can move the homes and eos_avoid keeps the
beams off the person as they go.

FIXTURES - WHERE THE LIGHTS HANG:
'fixtures' (an option) gives each light's position in the same coordinates,
one 'x y z' per channel. It matters: a light hung off to the side throws a
long shadow, and the focus has to move further - and differently - than for a
light straight overhead. Left empty, every light is taken as hanging
'overhead' metres straight above its own home.

THE TRACKER:
'tracker' takes the vive_tracker's position output as it is. 'tracker axes'
and 'tracker offset' turn it into Eos coordinates: the defaults, '-z -x y' and
'-0.02 -0.29 -1.22', are the mapping from track_vive_with_lights - Eos x is
minus vive z, less 0.02, and so on. If no position arrives for 'lost after'
seconds, the person is taken as gone and the lights go home.

SPEED:
'swing speed' (m/s) caps how fast a focus travels round a shadow, and 'return
speed' how fast it glides home. A light whose shadow is long - low and to the
side - can have its edge move faster than the head can pan; it may then
briefly lag onto the person.

SENDING:
Every 1/'rate' seconds, at most, and only values that have moved by 'send
threshold' or more. Turning 'active' off sends every light to its home once,
then sends nothing, so something else can take the lights over.

INPUTS and PARAMETERS:

tracker, tracker 2, tracker 3:
Positions, [x, y, z], straight from vive_tracker - one per person. The buttons
(homes here, spread homes) place things round the first one heard from.

mode:
shadow, push, push colour, mirror, ring or offset - see MODES.

homes:
One shared focus point, or one per channel.

active:
On: avoid. Off: send homes once, then stay quiet.

radius:
shadow: clearance between beam and body. push: how near the tracker may come
to a home. ring: the circle's radius. Metres, 0.8 to start.

homes here:
Puts every home on the floor under the tracker.

spread homes:
Places one home per channel, evenly round a circle of 'spread radius' about the tracker, in channel order. Stand in the middle of the space and click. With homes apart, each light is pushed - and in push colour, coloured - by its own distance from the tracker.

spread radius:
The radius of that circle, in metres. 1.5 by default.

target channel:
Channels, as eos_send takes them: '1-10', '1 3 5', '1 thru 4'.

OPTIONS:
mirror centre     'x y' the mirror turns about. 0 0.
ring rotation     degrees the ring is turned. 0.
follow offset     'dx dy' for offset mode. 2 0.
colour system     cmy or rgb, for push colour. cmy.
fixtures, tracker axes, tracker offset - see above.
floor z           the floor's height in Eos coordinates. 0.
body height       how tall the body is, from 'floor z'. 1.8.
head above tracker  reach above the tracker when it is held higher. 0.3.
overhead          fixture height above home when 'fixtures' is empty. 6.
max offset        furthest a focus may go from the shadow's centre. 4.
swing speed, return speed  see SPEED. 4 and 3.
lost after        seconds without a position before the person is gone. 0.5.
rate, send threshold  see SENDING. 30 and 0.005.
target name       the eos_console to send through. 'eos'.
user              Eos user number in the path. 99.

OUTPUTS:

focus:
Every light's focus as sent, a list of [x, y, z].

dodging:
Per light: 0 at home, 1 moved (avoiding, or following the tracker), 2 could
not get clear within 'max offset' (shadow). In the push modes, how hard each
light is pushed, 0 to 1.

RELATED:
eos_console, the connection this sends through; eos_float, which sends one
value to many channels; vive_tracker."""

demo = [
    {'key': 'con', 'init': 'eos_console', 'pos': (30, 62), 'w': 300, 'h': 160},
    {'key': 'c0', 'comment': True, 'text': 'the desk connection, named eos',
     'pos': (400, 62)},
    {'key': 'av', 'init': 'eos_avoid 1-10', 'pos': (30, 260), 'w': 360, 'h': 300},
    {'key': 'c1', 'comment': True,
     'text': 'connect vive_tracker position to tracker\nset homes - one point, or one per channel\nset fixtures (options) to where the lights hang',
     'pos': (430, 260)},
    {'key': 'c2', 'comment': True,
     'text': 'in place of the three eos_float x/y/z_focus nodes\nof track_vive_with_lights - this one sends\na different focus to each channel',
     'pos': (30, 620)},
]
links = []
print(build('eos_avoid', 'eos_avoid - keep the lights off a tracked person', body,
            demo, links, demo_width=820, text_width=860, text_height=1000, out_dir=HERE))
