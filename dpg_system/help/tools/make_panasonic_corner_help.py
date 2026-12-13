"""Corner correction on a Panasonic projector from the patch."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

PROJECTOR = '10.1.1.141'

body = """Move the four corners of a Panasonic projector's image from the patch, to fit it
to a screen or a surface.

THE NODE:

panasonic_corner   the corner correction of one projector

Built for the PT-VMZ60 / VMZ50 family (also VMW60, VMW50, BMX50, VMZ40).

WHY NOT PJLINK:
PJLink only covers power, input, mute and status - it has no geometry. This node
uses Panasonic's own command protocol on port 1024, the one Panasonic's control
software uses. The projector's NETWORK menu must have COMMAND CONTROL on.

THE LOGIN:
The projector asks for a login on port 1024 even when every password in its
SECURITY menu is off. It is the projector's web-page account: put its user name
and password in the node's options. The user name defaults to dispadmin. The
status line says 'projector needs a password' or 'password wrong' when the login
is the problem. The password is saved with your patch, so keep that in mind
before sharing one.

THE FOUR CORNER ROWS:
Each corner is one row, with its horizontal (H) and vertical (V) amounts side
by side. The row's inlet takes a pair 'h v' to set both, or a single number to
set H alone; V has no pin of its own. The numbers are how far
the corner is pulled IN toward the middle of the image, in projector pixels:
0 is no correction. On a VMZ (1920 x 1200) H goes to 480 and V to 300; set the
'model' option for a VMW or BMX.

Corners are as seen on the screen, provided the projector's PROJECTION METHOD
matches how it is mounted (FRONT/CEILING for a ceiling mount).

The corrections only show while the projector's GEOMETRY mode is CORNER
CORRECTION. Set that once in the projector's menu; there is no command for it.

OPENING A PATCH DOES NOT MOVE THE IMAGE:
The node reads the projector's own corner values when it is created and shows
them on the inputs. To push the values saved in the patch instead, send 'send'.

Dragging is safe: only the latest value of each corner is sent, so a fast drag
never queues up a backlog of commands.

PRESETS:
Link a presets node's outlet to any inlet of the node. Shift-click a preset
button to store the eight corners; click it to recall them. Only corners that
differ are sent. The options (host, password, user, model) are not stored.

EVERYTHING ELSE: 'cmd':
'cmd <command>' sends any command from Panasonic's command list for the model
and sends the projector's reply to 'reply':

cmd QPW              power: 001 on, 000 standby
cmd VXX:KSHI1=+00010 horizontal keystone
cmd OSH:1            shutter closed (OSH:0 opens it)

All network calls run on a worker thread one at a time, so a slow or missing
projector never stalls the patch. Errors show in the status line.

SYNTAX:
panasonic_corner <host> [password]

EXAMPLE:
panasonic_corner 10.1.1.141

INPUTS and PARAMETERS:

upper left ... lower right:
How far each corner is pulled in: H on the inlet, V beside it. Send 'h v' to
set both, or one number for H.

in:
read / bang (read the projector's values now); send (push the inputs' values);
reset (all corners to 0); cmd <command>; host <host>.

OPTIONS:

host, password, user (default dispadmin), model (sets the corner ranges),
print debug (every command and reply in the console).

OUTPUTS:

corners:
The eight inward amounts after each read: the four H values (upper left,
upper right, lower left, lower right), then the four V values.

reply:
The projector's reply to a 'cmd'.

RELATED:
pjlink_projector for power and input on any PJLink projector; presets."""

msg = lambda key, text, y: {'key': key, 'init': 'message', 'pos': (30, y), 'w': 140, 'h': 50,
                            'props': {'text in': text, 'font size': '24'}}

demo = [
    {'key': 'c0', 'comment': True, 'text': 'put the projector login in the\nnode options first',
     'pos': (30, 44)},
    msg('m_read', 'read', 100),
    msg('m_send', 'send', 156),
    msg('m_reset', 'reset', 212),
    dict(msg('m_qpw', 'cmd QPW', 268), w=160),
    {'key': 'c1', 'comment': True, 'text': "'read': the projector's values\n'send': push these inputs\n'reset': all corners to 0",
     'pos': (30, 330)},

    {'key': 'pr', 'init': 'presets 4', 'pos': (250, 70), 'w': 130, 'h': 140},
    {'key': 'c2', 'comment': True, 'text': 'shift-click: store the corners\nclick: recall them',
     'pos': (400, 100)},

    {'key': 'pj', 'init': 'panasonic_corner ' + PROJECTOR, 'pos': (250, 240), 'w': 300, 'h': 330},
    {'key': 'c3', 'comment': True, 'text': 'each input: how far that corner\nis pulled in toward the middle.\nOpening this page never moves the image',
     'pos': (250, 590)},

    {'key': 'cor', 'init': 'text_display', 'pos': (620, 240), 'w': 440, 'h': 100,
     'props': {'width': 420, 'height': 60, 'max_lines': 10,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c4', 'comment': True, 'text': "'corners': the eight values, after each read",
     'pos': (620, 350)},
    {'key': 'rep', 'init': 'text_display', 'pos': (620, 410), 'w': 440, 'h': 100,
     'props': {'width': 420, 'height': 60, 'max_lines': 10,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c5', 'comment': True, 'text': "'reply': the answer to a cmd",
     'pos': (620, 520)},
]
links = [('pr', '', 'pj', 'upper left'),
         ('m_read', 'message out', 'pj', 'in'),
         ('m_send', 'message out', 'pj', 'in'),
         ('m_reset', 'message out', 'pj', 'in'),
         ('m_qpw', 'message out', 'pj', 'in'),
         ('pj', 'corners', 'cor', ''),
         ('pj', 'reply', 'rep', '')]
print(build('panasonic_corner', 'panasonic_corner - projector corner correction', body,
            demo, links, demo_width=1080, text_width=800, text_height=1000))
