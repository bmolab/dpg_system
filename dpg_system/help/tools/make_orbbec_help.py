"""Orbbec Femto depth cameras."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import SIG, PLOT, INT, FLT, starter

body = """This is the depth camera - the front of the point cloud pipeline.

THE NODE:

femto        an Orbbec Femto. 'femto_bolt' is the same node
femto_bolt   the other spelling

It gives you two things: 'depth', a picture where each pixel is a distance, and
'point_cloud', those distances turned into points in space. The point cloud is
what the pc_ nodes want.

The Bolt uses the same time-of-flight module as the Azure Kinect, so if you know
that camera the geometry here will be familiar.

THE DEPTH MODES ARE A REAL CHOICE:

NFOV unbinned   640 x 576     30 fps    narrow, most detail
NFOV binned     320 x 288     30 fps    narrow, less detail, less data
WFOV binned     512 x 512     30 fps    wide, the usual choice for a room
WFOV unbinned   1024 x 1024   15 fps    wide and detailed, at HALF the rate

Narrow sees further into a smaller cone; wide sees a room but less far. Binning
combines neighbouring pixels - fewer points, and each one quieter, because
averaging removes noise.

The one to notice is WFOV unbinned: it is the only mode that cannot do 30 fps.
If a patch that felt responsive suddenly does not, check whether that mode got
selected - the camera is doing what it was asked, at 15.

'level to gravity' IS THE ONE THAT SAVES THE MOST TIME:
Tick it and the camera works out which way down is, from its own accelerometer,
and rotates the cloud so the floor is flat and vertical is vertical - whatever
angle the camera is actually bolted at.

That matters because a depth camera is almost never level. It is on a bracket,
angled down at a space, and without this every measurement you make is in the
camera's tilted frame rather than the room's. Levelling once at the top makes
every height, every floor test and every crop box downstream mean what it says.

It calibrates for about a second and then STOPS reading the accelerometer,
deliberately: leaving the IMU streaming makes the Bolt deliver depth in clumps
rather than evenly. Toggle it off and on to recalibrate if the camera is moved.

'yaw (deg)' turns the cloud about vertical, for squaring it to the room after
levelling has sorted out the tilt.

'remove background' LEARNS THE EMPTY ROOM:
With 'background frames' frames of an empty space it builds a model and then
drops anything at that distance, so what comes out is only what is new. It is
the same idea as pc_background, done in the camera node before the points are
even built - which is cheaper.

'background guard (mm)' is the tolerance: how much nearer than the learned
surface something must be to count as foreground. Too small and sensor noise
comes through as a crust; too large and someone standing near a wall disappears
into it.

WHEN IT GOES BURSTY - THE USB PROBLEM:
These cameras can drop into a state where frames arrive in clumps every hundred
milliseconds or so instead of steadily. The camera is not broken and the frame
rate is nominally unchanged; the USB session has degraded, and it will stay that
way until it is reset.

'report frame gaps' shows it happening. 'auto usb reset on stutter' recovers
from it without you noticing, and 'reset usb device' does it by hand.

If a camera has gone lumpy mid-rehearsal, that is this - reach for the reset
before suspecting the patch.

'reset usb port' is a heavier version: it switches the camera's USB port off
and on again. It needs the femto_reset script installed (see femto_reset.sh in
the repo). If the camera has vanished altogether after a reboot behind the
fiber extender, neither button brings it back: switch the extender's remote
unit off and on, wait for its link light, then switch the camera off and on.

THE REST OF THE CLEANING:
'median filter' removes speckle, 'fill holes' patches small gaps where the
sensor got no return - both cost a little time and both make the cloud easier to
work with. 'undistort' corrects the lens. 'flip x/y/z' fix a mirrored or
inverted mounting.

'units' chooses metres or millimetres. Metres, unless something downstream
insists otherwise - the pc_ nodes' crop boxes are written in metres.

WITHOUT THE SDK THE NODE STILL EXISTS:
If pyorbbecsdk is not installed the node is still created and reports the
problem when you enable capture, rather than taking the whole node library down
at import. So a patch built around a camera still opens on a machine that has
none.

SYNTAX:
femto
femto_bolt

EXAMPLE:
femto_bolt

INPUTS and PARAMETERS:

enable:
Start and stop capture.

resolution:
The depth mode: NFOV or WFOV, binned or unbinned. NFOV unbinned (640x576) by default. Changing it restarts capture.

fps:
Frames per second: 5, 15, 25 or 30 (the default). WFOV unbinned tops out at 15. Changing it restarts capture.

level to gravity:
Levels the cloud using the camera's accelerometer, so up is up. It measures afresh each time it is switched on - after re-aiming the camera, turn it off and on.

yaw (deg):
Turns the cloud about the up axis to square it to the room, -180 to 180 degrees. Gravity cannot tell heading, so this is set by hand.

remove background:
Learns the empty space and drops it. Switching it on records the background over the next few frames - keep the space empty - then removes anything at or behind it. Off and on again to re-record.

background frames:
How many frames the background is learned over, 30 by default. The nearest reading at each pixel is kept.

background guard (mm):
How far in front of the learned background a point must be to survive, in millimetres. 50 by default; raise it if walls or floor flicker through.

units:
Metres or millimetres.

median filter:
Smooths depth noise with a 3 by 3 median. Off by default.

fill holes:
Fills pixels that return no depth with the last depth seen there, for up to 'hole fill frames' frames (5 by default). Off by default.

undistort:
Corrects lens distortion when the point cloud is made from depth. On by default.

flip x / flip y / flip z:
For a mirrored or inverted mounting.

report frame gaps:
Prints any gap longer than 80 ms between frames to the console, saying which thread it came from. For diagnosing stalls. Off by default.

auto usb reset on stutter:
Watches for the bursty-USB state, where frames arrive in clumps, and resets the USB device when it appears. Costs about 8 seconds of frames. On by default.

reset usb device:
Resets the camera's USB connection now - the only thing that clears the bursty state. Expect about 8 seconds without frames.

reset usb port:
Switch the camera's USB port off and on.

OUTPUTS: 

depth:
A picture where each pixel is a distance.

point_cloud:
The points, ready for pc_crop.

RELATED:
pc_crop, which should be the very next node - it both reduces the data and tells
everything downstream what volume it is working in.
pc_background and pc_denoise if you want that work done after the camera rather
than inside it."""

demo = [
    {'key': 'tog', 'init': 'toggle', 'pos': (30, 62), 'w': 45, 'h': 42},
    {'key': 'c0', 'comment': True, 'text': 'tick to start capture', 'pos': (90, 62)},

    {'key': 'cam', 'init': 'femto_bolt', 'pos': (30, 120), 'w': 340, 'h': 420},
    {'key': 'c1', 'comment': True, 'text': "'level to gravity' is the one that saves\nthe most time - the floor becomes flat\nwhatever angle the camera is bolted at,\nso every height downstream means what\nit says",
     'pos': (30, 555)},

    {'key': 'inf', 'init': 'info', 'pos': (420, 120), 'w': 260, 'h': 80},
    {'key': 'c6', 'comment': True, 'text': 'the depth picture - each pixel a distance',
     'pos': (420, 215)},

    {'key': 'crop', 'init': 'pc_crop', 'pos': (420, 270), 'w': 300, 'h': 200},
    {'key': 'c7', 'comment': True, 'text': 'pc_crop should be the very NEXT node:\nit throws away most of the room and\ntells the rest of the chain what volume\nit is working in',
     'pos': (420, 485)},

    {'key': 'pci', 'init': 'pc_info', 'pos': (420, 620), 'w': 240, 'h': 180},
    {'key': 'i1', 'init': 'int', 'pos': (420, 815), 'w': 127, 'h': 42, 'props': INT},
    {'key': 'c11', 'comment': True, 'text': 'how many points survive the crop',
     'pos': (420, 865)},

    {'key': 'c12', 'comment': True, 'text': "IF IT GOES LUMPY mid-rehearsal - frames\nin clumps rather than steadily - that is\nthe USB session degrading, not the patch.\nTurn on 'auto usb reset on stutter'",
     'pos': (30, 725)},
]
links = [('tog', '', 'cam', 'enable'),
         ('cam', 'depth', 'inf', 'in'),
         ('cam', 'point_cloud', 'crop', 'point cloud'),
         ('crop', 'cropped', 'pci', 'point cloud'),
         ('pci', 'count', 'i1', '')]
print(build('femto', 'femto - the depth camera', body,
            demo, links, demo_width=780, text_width=810, text_height=780))
