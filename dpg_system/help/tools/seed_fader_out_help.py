"""fader_out~ - a fader and the output socket in one.

Seeded 2026-11-30, when fader_out~ gained its device chooser and left the
vca~ family page. Not a make_* script, so rebuild.py never runs it: the demo
flows left to right with each comment above its node, which plain relayout
would undo. Use relayout.py --minimal on the page. Refuses to overwrite the
page without --force.
"""
import sys, os
if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'fader_out~_help.json')) and '--force' not in sys.argv:
    sys.exit('fader_out~_help.json exists; not overwriting (pass --force to reseed it)')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

body = """fader_out~ is a channel fader and the output socket in one: the strip that ends at the speakers.

THE NODE:

fader_out~  a fader~ whose output goes straight to device channels

WHY IT EXISTS:
Almost every patch begins by making a fader~ and an audio_out~ and joining them, so this is that pair ready-made. The split is still right when several sources go into one socket - then use fader~ for each and one audio_out~ - but for a single strip this is all you need.

IT IS fader~:
Everything fader~ has, from the same code: the long-throw handle on a desk taper (unity three quarters of the way up, +6 dB at the top, true silence at the bottom), the equal-power pan, the pair of meters beside the handle, the dB readout and the mute. Mute silences the strip and leaves the handle where it was, so unmuting comes back to the balance you had.

WHERE IT LANDS:
'channels' is which device outputs the strip lands on, counted from 1 the way an interface's front panel counts them, so the default 1 2 is the first pair. A channel the device does not have is silent rather than an error, so a patch written for a rig still runs on a laptop.

THE DEVICE IS ENGINE-WIDE:
'device' chooses the audio interface. There is only one output stream, shared with every other ~ node and the samplers, so choosing a device here moves everything, exactly as it would on an audio_out~. With several choosers in a patch, the last one set wins. Left blank, the strip follows whatever the engine is already on. A patch saved with a device chosen reopens that device when it loads.

THE SIGNAL STILL COMES OUT:
Left and right go out of the outlets as well as to the device, after the fader, so a scope~, a record~ or a second socket can take the same signal.

SYNTAX:
fader_out~ [<channel> <channel>]

EXAMPLE:
fader_out~ 3 4

With no arguments it lands on channels 1 and 2.

INPUTS and PARAMETERS:

left:
The signal, or its left channel. With only 'left' patched, both channels carry it.

right:
The right channel. Patch it for stereo.

fader:
The handle, 0 to 1, unity at 0.75. Patchable: automation rides the same taper as the hand.

pan:
Equal-power pan, -1 hard left to +1 hard right.

mute:
Silence without moving the handle.

channels (option):
The two device outputs, counted from 1.

device (option):
The audio interface, for the whole engine.

OUTPUTS:

left / right:
The signal after the fader.

status:
What happened when a device was chosen: the device opened, an error, or 'unknown device' when the saved name is not connected.

WHEN THERE IS NO SOUND:
Is the fader up and mute off? Is the device right? Does the device have the channels listed? Is anything patched to 'left'?

RELATED:
fader~ is the same strip without the socket. audio_out~ is the socket on its own, for several sources or more than two channels. place~ positions a source among more than two speakers. vu~ meters any signal."""

demo = [
    {'key': 'c0', 'comment': True, 'text': 'a slow wobble', 'pos': (30, 62)},
    {'key': 'lfo', 'init': 'lfo~ 0.5', 'pos': (30, 105), 'w': 180, 'h': 145},
    {'key': 'c1', 'comment': True, 'text': 'something to hear', 'pos': (250, 62)},
    {'key': 'vco', 'init': 'vco~ 220', 'pos': (250, 105), 'w': 200, 'h': 185},
    {'key': 'c2', 'comment': True,
     'text': 'raise the fader to hear it\nchannels and device are\nin its options',
     'pos': (490, 62)},
    {'key': 'fo', 'init': 'fader_out~ 1 2', 'pos': (490, 130), 'w': 110, 'h': 330,
     'props': {'fader': 0.0}},
    {'key': 'c3', 'comment': True, 'text': 'the same signal comes out too',
     'pos': (710, 62)},
    {'key': 'sc', 'init': 'scope~', 'pos': (710, 105), 'w': 260, 'h': 220},
]
links = [('lfo', 'signal', 'vco', 'pitch'),
         ('vco', 'left out', 'fo', 'left'),
         ('fo', 'left', 'sc', 'in')]
print(build('fader_out~', 'fader_out~ - a fader and the socket in one', body,
            demo, links, demo_width=1060, text_width=780, text_height=1500))
