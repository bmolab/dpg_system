"""Non-semantic speech analysis: how something is said, not what is said."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import SIG, PLOT, INT, FLT, starter

SUITE = """
THE FAMILY, AND WHAT EACH ONE HEARS:
speech_pitch~          the note being spoken - f0, and whether there is a voice
speech_prosody         the shape of that pitch over a window - the melody
speech_envelope~       loudness, on two time scales, and onsets
speech_spectral~       where the energy sits - bright or dark, tonal or noisy
speech_voice_quality~  how clear the voice is - breathy, rough, or clean

None of these know what is being said. They measure HOW, which is the part that
carries urgency, hesitation and effort - and the part a patch can respond to
without any of the machinery of understanding language.

THEY ANALYSE ON A CLOCK, NOT ON DATA:
Each of these keeps an internal ring buffer, and runs its analysis at
'analysis_fps' - measured against the wall clock. Audio arriving faster than
that is buffered, not analysed.

This is worth knowing because it means the outputs are NOT one per block of
audio: whatever arrives between two analyses is buffered, and each analysis
looks back over 'buffer_sec' of it. A higher 'analysis_fps' follows faster
changes and costs more.
"""

SOURCE = """
FEEDING THEM:
'in' takes a ~ signal: adc~ for a microphone, or any voice in the synth graph -
eleven_labs~' speech, a granular_sampler. Audio held as an array reaches them
through stream~. The signal is gathered by the audio engine and converted to
'sample_rate' (16 kHz) on the way in, so nothing is lost while the patch is busy
and the analysis costs the same whatever rate the engine runs at. The demos here
use adc~, so they need an actual input to show anything; with nothing arriving
the outputs simply stay quiet.
"""

# ---------------------------------------------------------------- speech_pitch
body = """These follow the pitch of a voice, and the melody it traces.

THE NODES:

speech_pitch~   the note being spoken, right now
speech_prosody  what that note has been doing over the last second
""" + SUITE + """
f0 IS THE NOTE, voiced IS WHETHER THERE IS ONE:
f0 is the fundamental frequency in Hz - roughly 85 to 180 for an adult male
voice, 165 to 255 for an adult female one, higher for children.

But speech is not continuously pitched. Vowels have a pitch; 's', 'f' and 't' do
not, and neither do the gaps. So 'voiced' matters as much as f0: it says whether
there is a note to report at all, and 'voiced_prob' gives the confidence behind
that as a number rather than a yes or no.

Anything downstream should check voiced first. An f0 reading taken during an 's'
is not a quiet note, it is a meaningless one.

SET min_freq AND max_freq TO THE ACTUAL SPEAKER:
This is the single most useful adjustment here. Pitch trackers make OCTAVE
ERRORS - reporting half or double the real frequency - and a range that matches
the person talking removes most of them at a stroke.

Leaving the range wide does not make the node more general, it makes it less
reliable. Narrow it to the voice you actually have.

'voiced_attack' and 'voiced_release' are hysteresis on the voiced flag: how
quickly it is willing to say a voice has started, and how long it waits before
saying it has stopped. Longer release stops the flag chattering during the small
gaps inside continuous speech.

THREE BACKENDS, AND IT PICKS THE BEST ONE PRESENT:
parselmouth (Praat) is preferred, then pyin (librosa).
They differ in accuracy and cost rather than in what they mean, and the node
falls back to whichever is installed. If none is, it produces nothing.

speech_prosody TAKES THE CONTOUR, NOT THE NOTE:
Feed it 'f0_raw' - the recent history as an array - not 'f0'. Prosody is about
what the pitch has been DOING, and that question needs the contour.

Over 'window_sec' of history it reports:

pitch_slope        Hz per second - rising or falling, and how fast
pitch_range        the span covered in the window
pitch_variability  how much it wanders
pitch_mean         where it sits
intonation         a WORD: 'rising', 'falling', 'flat' or 'unvoiced'

intonation is a string, not a number - it is the slope already judged for you,
flat meaning under 5 Hz per second either way. A question rising at the end, a
statement falling: that is what this outlet is for.

SYNTAX (the plain name, without ~, still works for older patches):
speech_pitch~
speech_prosody

EXAMPLE:
speech_pitch~

INPUTS and PARAMETERS:

in:
The voice, as a ~ signal.

buffer_sec:
How many seconds of audio each analysis looks at. 0.14 by default.

analysis_fps:
How many times a second the analysis runs. 60 by default.

min_freq:
The lowest pitch looked for, in hertz. 65 by default. Set it near the speaker's lowest note.

max_freq:
The highest pitch looked for, in hertz. 800 by default. A narrow range tracks better.

f0_in (speech_prosody):
The f0 CONTOUR, from f0_raw.

window_sec:
How many seconds of pitch history the measures cover. 1 by default.

smoothing:
How much the pitch contour is smoothed before measuring, from 0 (none) to 1. 0.3 by default.

OUTPUTS: 

f0:
The pitch in hertz: the average over the voiced part of the buffer, or 0 when nothing is voiced. In time_series mode, one value per 10 ms frame.

f0_raw:
The pitch contour, one value per 10 ms frame, whatever the output mode. This is what speech_prosody takes.

voiced:
Whether someone is voicing now, with a slow start and a quick stop so it does not flicker.

voiced_prob:
How confident the tracker is that the sound is voiced, 0 to 1.

pitch_slope:
Whether the pitch is rising or falling, in hertz per second. Positive is rising.

pitch_range:
The highest pitch minus the lowest in the window, in hertz.

pitch_variability:
How much the pitch wanders: its standard deviation in hertz.

pitch_mean:
The average pitch in the window, in hertz.

intonation:
The melody, as a word.
""" + SOURCE + """
RELATED:
speech_envelope~ for how loud rather than how high.
speech_voice_quality~ for how clear the voice is - and it needs 'voiced' too."""

demo = [
    {'key': 'src', 'init': 'adc~', 'pos': (30, 62), 'w': 260, 'h': 180},
    {'key': 'pit', 'init': 'speech_pitch~', 'pos': (30, 270), 'w': 280, 'h': 300},
    {'key': 'f1', 'init': 'float', 'pos': (340, 270), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c0', 'comment': True, 'text': 'f0 in Hz - but check voiced first',
     'pos': (340, 320)},
    {'key': 'f2', 'init': 'float', 'pos': (340, 365), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c1', 'comment': True, 'text': 'voiced: 0 through s, f, t and silence',
     'pos': (340, 415)},
    {'key': 'pl', 'init': 'plot', 'pos': (340, 460), 'w': 300, 'h': 180,
     'props': PLOT(50.0, 350.0, 200)},
    {'key': 'c2', 'comment': True, 'text': 'narrow min_freq/max_freq to the actual\nspeaker - it removes most octave errors',
     'pos': (30, 600)},

    {'key': 'pro', 'init': 'speech_prosody', 'pos': (30, 680), 'w': 280, 'h': 240},
    {'key': 'c4', 'comment': True, 'text': 'fed from f0_raw, the CONTOUR - prosody\nis about what the pitch has been doing',
     'pos': (30, 950)},
    {'key': 'f3', 'init': 'float', 'pos': (350, 680), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c6', 'comment': True, 'text': 'slope, Hz per second', 'pos': (350, 730)},
    {'key': 'l1', 'init': 'list', 'pos': (350, 775), 'w': 260, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},
    {'key': 'c7', 'comment': True, 'text': 'intonation is a WORD: rising, falling,\nflat or unvoiced',
     'pos': (350, 825)},
]
links = [('src', 'left out', 'pit', 'in'),
         ('pit', 'f0', 'f1', ''), ('pit', 'voiced', 'f2', ''),
         ('pit', 'f0', 'pl', 'y'),
         ('pit', 'f0_raw', 'pro', 'f0_in'),
         ('pro', 'pitch_slope', 'f3', ''),
         ('pro', 'intonation', 'l1', '')]
print(build('speech_pitch', 'speech_pitch~ and speech_prosody - the melody', body,
            demo, links, demo_width=680, text_width=810, text_height=780))

# ------------------------------------------------------------- speech_envelope
body = """Loudness, followed on two time scales at once - and the onsets between them.

THE NODE:

speech_envelope~  envelope, slow volume, crest factor, and an onset trigger
""" + SUITE + """
THE TWO TIME SCALES ARE THE WHOLE IDEA:
'envelope' is fast. It follows the actual shape of speech - each syllable rising
and falling.

'volume_db' is slow. It follows the ambient level over seconds, and is meant to
sit still while someone talks - it is the room, not the voice.

An ONSET is what happens when the fast one gets more than 'onset_threshold_db'
above the slow one: something just happened that is louder than the background
has been. That is a far better trigger than a fixed threshold, because it adapts
- move to a noisier room and the baseline rises with it, and the onsets keep
meaning the same thing.

The default is 6 dB, which is roughly "twice as loud as it has been".

WHAT min_cutoff AND beta ACTUALLY DO:
Both filters here are One Euro filters, and the two numbers trade steadiness
against lag in a way a single smoothing amount cannot:

min_cutoff  how much smoothing when the signal is STILL. Lower is smoother and
            calmer, at the cost of being slower to notice a change.
beta        how much the filter opens up when the signal is MOVING. Higher means
            it stops smoothing and follows, so fast changes are not lagged.

That is why the defaults differ so sharply between the two followers.
Envelope: min_cutoff 1.0, beta 0.5 - lively, follows syllables. Volume:
min_cutoff 0.1, beta 0.01 - almost immovable, which is what a baseline is for.

If onsets are being missed, raise env_beta before touching the threshold. If the
baseline is drifting up during long speech, lower vol_beta.

CREST FACTOR IS PEAKINESS:
Peak divided by average, so it says whether the energy arrives in spikes or
steadily. Some measured reference points, which are worth having:

pure sine tone       1.41   (exactly the square root of 2)
voice-like harmonics 1.77
white noise          3.45

Consonants and plosives are peaky, sustained vowels are not. A rising crest
factor with the envelope steady means the character of the sound changed without
the loudness changing.

SYNTAX (the plain name, without ~, still works for older patches):
speech_envelope~

EXAMPLE:
speech_envelope~

INPUTS and PARAMETERS:

in:
The voice, as a ~ signal.

frame_hop:
Samples per envelope frame - how finely the envelope is sampled.

env_min_cutoff:
The fast follower's smoothing while the level is steady. Lower is calmer but slower to notice a change. 1 by default.

env_beta:
How much the fast follower opens up while the level is changing. Higher follows quick changes with less lag. 0.5 by default.

vol_min_cutoff:
The slow baseline's smoothing while the level is steady. Kept small so it sits still. 0.1 by default.

vol_beta:
How much the slow baseline opens up while the level is changing. Kept small so it does not follow speech. 0.01 by default.

onset_threshold_db:
How far above the baseline counts as an onset. 6 dB by default.

OUTPUTS: 

envelope:
The fast loudness, as a plain level.

envelope_db:
The fast loudness, in dB.

volume_db:
The slow baseline.

crest_factor:
Peak over average - how spiky the sound is.

onset:
A one-shot trigger when the envelope jumps clear of the baseline.
""" + SOURCE + """
RELATED:
speech_pitch~ for how high rather than how loud.
Feeding onset to a counter or a sample_hold is the usual way to make something
happen once per utterance."""

demo = [
    {'key': 'src', 'init': 'adc~', 'pos': (30, 62), 'w': 260, 'h': 180},
    {'key': 'env', 'init': 'speech_envelope~', 'pos': (30, 270), 'w': 290, 'h': 300},
    {'key': 'pl', 'init': 'plot', 'pos': (360, 270), 'w': 300, 'h': 180,
     'props': PLOT(-60.0, 0.0, 200)},
    {'key': 'c0', 'comment': True, 'text': 'the fast one: syllables', 'pos': (360, 460)},
    {'key': 'pl2', 'init': 'plot', 'pos': (360, 505), 'w': 300, 'h': 180,
     'props': PLOT(-60.0, 0.0, 200)},
    {'key': 'c1', 'comment': True, 'text': 'the slow one: the room. It should sit\nstill while someone is talking',
     'pos': (360, 695)},

    {'key': 'f1', 'init': 'float', 'pos': (30, 610), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c3', 'comment': True, 'text': 'crest factor: sine 1.41, voice 1.77,\nwhite noise 3.45 - how peaky it is',
     'pos': (30, 660)},

    {'key': 'trg', 'init': 'trigger', 'pos': (30, 740), 'w': 200, 'h': 160,
     'props': {'threshold': 0.5, 'release threshold': 0.25,
               'trigger mode': 'output bang'}},
    {'key': 'cnt', 'init': 'counter', 'pos': (30, 915), 'w': 180, 'h': 110},
    {'key': 'i1', 'init': 'int', 'pos': (30, 1040), 'w': 127, 'h': 42, 'props': INT},
    {'key': 'c5b', 'comment': True, 'text': 'onset is a continuous 0/1 stream, not a\nbang - a trigger in output bang mode\nturns it into one count per onset',
     'pos': (250, 740)},
    {'key': 'c5', 'comment': True, 'text': 'onset fires when the fast one gets 6 dB\nclear of the slow one - so it adapts to\nthe room instead of a fixed threshold',
     'pos': (30, 1090)},
]
links = [('src', 'left out', 'env', 'in'),
         ('env', 'envelope_db', 'pl', 'y'),
         ('env', 'volume_db', 'pl2', 'y'),
         ('env', 'crest_factor', 'f1', ''),
         ('env', 'onset', 'trg', 'input'), ('trg', 'out', 'cnt', 'input'),
         ('cnt', 'count out', 'i1', '')]
print(build('speech_envelope', 'speech_envelope~ - loudness on two time scales', body,
            demo, links, demo_width=700, text_width=810, text_height=780))

# ------------------------------------------------------------- speech_spectral
body = """Where the energy sits in the sound, and how clear the voice producing it is.

THE NODES:

speech_spectral~       bright or dark, tonal or noisy
speech_voice_quality~  breathy, rough, or clean
""" + SUITE + """
THE SPECTRAL MEASURES, IN PLAIN TERMS:

centroid    the balance point of the spectrum, in Hz. This is BRIGHTNESS - an
            's' is bright, a vowel is dark, and the number moves a long way
            between them.
bandwidth   how spread out the energy is around that point. Narrow means the
            sound is concentrated, wide means it is not.
rolloff     the frequency below which most of the energy sits ('most' being
            rolloff_pct). A more robust brightness measure than centroid when
            there is hiss about.
flatness    tonal against noisy. 0 is a pure tone, 1 would be perfectly flat
            white noise.
contrast    peak-to-valley across sub-bands, as an array - how much structure
            there is at each region of the spectrum.
mfcc        the standard compact description of spectral shape, as an array.
            This is what you feed a classifier.

READ flatness RELATIVELY, NOT AGAINST 1:
The scale says 0 to 1, but the top is theoretical. Measured on this node,
actual white noise reads about 0.56, not 1.0 - so treat 0.5 as "as noisy as
things get" rather than waiting for a number that will never arrive.

Some measured points to calibrate against:

                        flatness   centroid
voice-like harmonics      0.00       367 Hz
those harmonics + noise   0.03      2803 Hz
white noise               0.56      3992 Hz

Notice how much further the CENTROID moves than the flatness. For telling
breathy from clear, brightness is often the more sensitive instrument.

VOICE QUALITY IS ABOUT THE SOURCE, NOT THE SHAPE:
HNR is harmonics against noise, in dB - how much of the sound is a clean
periodic voice and how much is breath and turbulence. High is clear, low is
breathy or rough. Real speech generally falls somewhere around 10 to 25 dB.

jitter is cycle-to-cycle wobble in the PERIOD, shimmer the same in AMPLITUDE.
Both rise with roughness and strain. hnr_smooth is HNR with the jitter of the
measurement itself taken off, for when you want a slow-moving quantity to drive
something.

THE TRAP: ZERO JITTER CAN MEAN NO VOICE AT ALL:
These measures only mean anything while there IS a voice. Fed white noise, this
node reports jitter of exactly 0.0 - not because the voice is perfect, but
because there is no periodicity to measure the variation of. HNR gives the game
away in that case, at about -6 dB.

So gate on speech_pitch~'s 'voiced' before believing jitter or shimmer. A zero
during silence is not a clean voice.

SYNTAX (the plain name, without ~, still works for older patches):
speech_spectral~
speech_voice_quality~

EXAMPLE:
speech_spectral~

INPUTS and PARAMETERS:

in:
The voice, as a ~ signal.

n_fft:
The analysis window. Bigger means finer frequency detail and coarser timing.

rolloff_pct:
The share of the spectrum's energy that lies below the rolloff frequency. 0.85 by default.

n_mfcc:
How many coefficients the 'mfcc' outlet reports. 13 by default.

min_freq (speech_voice_quality~):
The lowest pitch looked for, in Hz. 75 by default; set it a little below the speaker's lowest note, as for speech_pitch.

max_freq (speech_voice_quality~):
The highest pitch looked for, in Hz. 500 by default.

smoothing_sec:
How much history hnr_smooth averages over.

OUTPUTS: 

centroid:
The spectrum's centre of balance, in Hz: higher for brighter sounds. A single number in summary mode.

bandwidth:
How widely the spectrum spreads around the centroid, in Hz. A single number in summary mode.

rolloff:
The frequency below which 'rolloff_pct' of the energy lies, in Hz. A single number in summary mode.

flatness:
How noise-like the spectrum is, 0 to 1: near 1 for noise, near 0 for a clear tone. A single number in summary mode.

contrast:
The difference between peaks and valleys in each of several frequency bands, as an array: one value per band in summary mode.

mfcc:
The cepstral coefficients, a compact outline of the spectrum's shape, as an array of 'n_mfcc' values in summary mode.

hnr:
Harmonics to noise ratio, in dB: high for a clear voice, low for a breathy or rough one. Meaningless unless voiced.

hnr_smooth:
'hnr' smoothed over 'smoothing_sec' (2 seconds by default), for slow changes in voice quality.

jitter:
How much the pitch period varies from one cycle to the next. Higher is rougher. Meaningless unless voiced.

shimmer:
How much the loudness varies from one cycle to the next. Higher is more breathy. Meaningless unless voiced.
""" + SOURCE + """
RELATED:
speech_pitch~, whose 'voiced' outlet is what should be gating this one.
t.mfcc, fed by capture~ in a torch format, if you want the spectral machinery
directly."""

demo = [
    {'key': 'src', 'init': 'adc~', 'pos': (30, 62), 'w': 260, 'h': 180},
    {'key': 'sp', 'init': 'speech_spectral~', 'pos': (30, 270), 'w': 290, 'h': 280},
    {'key': 'pl', 'init': 'plot', 'pos': (360, 270), 'w': 300, 'h': 180,
     'props': PLOT(0.0, 5000.0, 200)},
    {'key': 'c0', 'comment': True, 'text': 'centroid: brightness. An s is bright,\na vowel is dark',
     'pos': (360, 460)},
    {'key': 'f1', 'init': 'float', 'pos': (360, 535), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c2', 'comment': True, 'text': 'flatness: 0 tonal. White noise reads\nonly about 0.56, so read it relatively',
     'pos': (360, 585)},

    {'key': 'vq', 'init': 'speech_voice_quality~', 'pos': (30, 590), 'w': 290, 'h': 240},
    {'key': 'f2', 'init': 'float', 'pos': (360, 680), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c4', 'comment': True, 'text': 'HNR in dB: real speech is about 10-25.\nWhite noise reads about -6',
     'pos': (360, 730)},
    {'key': 'f3', 'init': 'float', 'pos': (360, 805), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c6', 'comment': True, 'text': 'jitter - but a 0 here can mean NO VOICE,\nnot a perfect one. Gate on voiced.',
     'pos': (360, 855)},
    {'key': 'pit', 'init': 'speech_pitch~', 'pos': (30, 870), 'w': 280, 'h': 300},
    {'key': 'c8', 'comment': True, 'text': "this is here for its 'voiced' outlet -\nnothing above should be believed without it",
     'pos': (30, 1200)},
]
links = [('src', 'left out', 'sp', 'in'),
         ('sp', 'centroid', 'pl', 'y'), ('sp', 'flatness', 'f1', ''),
         ('src', 'left out', 'vq', 'in'),
         ('vq', 'hnr', 'f2', ''), ('vq', 'jitter', 'f3', ''),
         ('src', 'left out', 'pit', 'in')]
print(build('speech_spectral', 'speech_spectral~ and voice quality - timbre', body,
            demo, links, demo_width=700, text_width=810, text_height=790))
