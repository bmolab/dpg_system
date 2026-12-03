"""Muscle activity from a MindRove EMG armband."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import FLT, PLOT

body = """Muscle activity from a MindRove EMG armband: eight electrodes around the forearm,
each read 500 times a second, plus the armband's accelerometer and gyroscope.

THE NODE:

mindrove   one armband

THE ARMBAND IS ITS OWN WI-FI NETWORK:
Switch the armband on and join the Wi-Fi network it creates from this computer
(its name and password are in the armband's instructions). Then tick 'stream'.
While this computer's Wi-Fi is on the armband, anything else it talks to has to
be reached over a wired connection.

The node only listens for what the armband transmits, so there is no
"connecting" step that can fail. The status line reads 'waiting for armband'
until samples actually arrive, then 'streaming' with the measured sample rate
and the battery level. If the samples stop for a second it goes back to waiting,
and picks up again by itself when they return.

A patch saved with 'stream' ticked starts streaming when it opens.

WITHOUT AN ARMBAND:
'mindrove synthetic' (or the 'source' option) runs the signal generator built
into MindRove's software instead, at 250 samples a second. This page uses it, so
the demo moves with no armband on the network. Delete the word 'synthetic' to
see your own arm.

ENVELOPE: HOW HARD EACH MUSCLE SITE IS WORKING:
The electrical signal at an electrode swings both ways around a large constant
offset, and it is the SIZE of the swing that follows muscle effort. 'envelope' is
that size, one number per electrode, eight in an array, sent once per frame:

1. the constant offset and slow drift are removed ('highpass (Hz)', 20 by default)
2. what is left is made all positive
3. and smoothed ('smoothing (ms)', 100 by default)

Shorter smoothing follows fast twitches and is jumpier; longer is calmer and
lags. Feed 'envelope' to a plot set to 'input is multi-channel sample' to watch
all eight together.

A STEADIER, QUICKER ENVELOPE:
The muscle signal is like noise whose loudness follows effort, so the envelope
jitters even when effort is perfectly steady - about a tenth of its height at
100 ms of smoothing. Two options improve on that:

'adaptive' smooths heavily while the effort holds and lets go when it really
changes. With it on, 'smoothing (ms)' is the smoothing while steady - raise it
to 250 or 500 - and 'fast smoothing (ms)' (20) is how quickly it follows a
change. 'adapt threshold' (4) is how far beyond its ordinary jitter the signal
has to move before the smoother lets go: lower reacts sooner and is jumpier,
higher is calmer and misses small changes. The node learns each electrode's
ordinary jitter by itself over the first few seconds. On a simulated signal,
500 ms adaptive was as steady as 250 ms plain and three times quicker.

'whiten' takes the difference between successive samples before step 2, which
makes neighbouring samples less alike so the same smoothing averages more
independent information. It also changes the size of the envelope numbers, so
set plot ranges and thresholds after choosing it. 'emg' is not affected.

EMG: EVERY SAMPLE:
'emg' is the signal itself after step 1, every sample that arrived since the
last frame, as an array shaped [samples, 8] - about eight rows per frame at 60
frames a second. Use it for your own filtering or to learn gestures from. Set
'highpass (Hz)' to 0 to get it untouched, offset included.

MOVEMENT:
'acc' and 'gyro' are the newest accelerometer and gyroscope readings, three
numbers each, once per frame, in the units MindRove's software reports.

RAW:
'raw' is everything MindRove's software delivers, shaped [samples, rows] - the
EMG, movement, battery, sample counter, timestamp, and rows this node does not
otherwise use. With the armband source there are 39 rows; EMG is rows 0-7,
accelerometer 20-22, gyroscope 23-25, battery 18, timestamp 27.

THE BUZZER AND MEASURING MODES:
Messages to 'in', armband only, while streaming:

beep, boop        sound the armband's buzzer - a quick check that it hears you
mode impedance    measure electrode contact instead of muscle activity
mode test         the armband sends its built-in test signal
mode emg          back to normal

ONE NODE PER ARMBAND:
A second mindrove node on the same source would take samples away from the
first, so it refuses and says so. Send one node's outputs wherever they are
needed.

Starting and stopping happen in the background (stopping takes about two
seconds), so the patch never stalls. MindRove's software is installed with:
pip install --no-deps mindrove

SYNTAX:
mindrove [synthetic]

EXAMPLE:
mindrove
mindrove synthetic

INPUTS and PARAMETERS:

stream:
Checkbox. Start and stop listening to the armband.

in:
beep / boop; mode emg | impedance | test.

OPTIONS:

source (armband or synthetic), highpass (Hz) (0 is off), smoothing (ms),
whiten, adaptive, fast smoothing (ms), adapt threshold,
print debug (MindRove's own log in the console).

OUTPUTS:

envelope:
Effort at each of the eight electrodes, as an array, once per frame.

emg:
Offset-removed samples since the last frame, [samples, 8].

acc:
Accelerometer, three numbers, once per frame.

gyro:
Gyroscope, three numbers, once per frame.

battery:
Battery level in percent, sent when it changes.

raw:
Everything received since the last frame, [samples, rows].

RELATED:
pipo_motion and movesense for other small wireless sensors; plot for watching
several channels at once."""

MULTI = {'update style': 'input is multi-channel sample', 'width': 320}

demo = [
    {'key': 'c0', 'comment': True,
     'text': "the built-in test signal, already streaming.\ndelete 'synthetic' to use an armband",
     'pos': (30, 44)},
    {'key': 'arm', 'init': 'mindrove synthetic', 'pos': (30, 100), 'w': 300, 'h': 150,
     'props': {'stream': True}},

    {'key': 'c1', 'comment': True, 'text': 'envelope: effort at each of the eight electrodes',
     'pos': (400, 44)},
    {'key': 'env', 'init': 'plot', 'pos': (400, 100), 'w': 340, 'h': 180,
     'props': dict(PLOT(0.0, 80.0, 200), **MULTI)},

    {'key': 'c2', 'comment': True, 'text': 'acc: which way the forearm is tilted',
     'pos': (790, 44)},
    {'key': 'acc', 'init': 'plot', 'pos': (790, 100), 'w': 340, 'h': 180,
     'props': dict(PLOT(-2.0, 2.0, 200), **MULTI)},

    {'key': 'c3', 'comment': True, 'text': 'battery, percent', 'pos': (400, 310)},
    {'key': 'bat', 'init': 'float', 'pos': (400, 350), 'w': 127, 'h': 42, 'props': FLT},
]
links = [('arm', 'envelope', 'env', 'y'),
         ('arm', 'acc', 'acc', 'y'),
         ('arm', 'battery', 'bat', '')]
print(build('mindrove', 'mindrove - muscle activity from an EMG armband', body,
            demo, links, demo_width=1160, text_width=800, text_height=1060))
