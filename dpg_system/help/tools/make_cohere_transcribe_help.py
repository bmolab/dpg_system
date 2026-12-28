"""Speech to text by re-reading the open sentence - accurate, revisable, punctuated."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

body = """Speech into text, re-read as it grows, so later words can correct earlier ones.

THE NODE:

cohere_transcribe~  listens, and keeps re-reading the sentence you are in

HOW IT DIFFERS FROM nemotron~:
nemotron~ hears sound once, and every word is final the moment it appears.
cohere_transcribe~ runs Cohere Transcribe 2 nano, a model that reads a whole
clip at once. The node keeps the sound of the open sentence and reads all of it
again a few times a second - about a tenth of a second's work for five seconds
of speech. Because it hears the whole sentence each time, it can change its
mind: after a pause, "sentence. To think" becomes "sentence to think" once a
second of the continuation has been heard. It is also the more accurate of the
two, and it hears nothing at all in silence or noise.

It runs on this machine, on the GPU through MLX. The first switch-on downloads
the model (about 1 GB) and takes a few seconds to load.

WHAT CAN BE TRUSTED, AND WHEN:
The model treats every clip as complete. So the LAST word it hears is often
wrong until the next word arrives ("the quick brown fall." for "fox"), and the
clip nearly always ends with a full stop, even in the middle of a word. That
full stop means nothing, and in_progress leaves it off. Punctuation with
speech after it is good, and settles within about a second.

A pause for thought still reads exactly like the end of a sentence. Nothing in
the sound says which it was; only what comes next can.

FOUR OUTLETS (the same four as nemotron~, so either can feed context_tracker):

in_progress            the current phrase as last heard. It can change, not
                       only grow: words are corrected as context arrives.
phrase                 the phrase, once a pause of 'phrase_silence' closes it.
                       Shift a fifo on this.
sentence_in_progress   the open sentence as currently heard, sent when a
                       phrase closes. context_tracker 'provisional in'.
sentence               the sentence, once it is settled. context_tracker
                       'text in'. Sentences are the accurate output: a phrase
                       sent at a pause may still be corrected inside the
                       sentence it belongs to.

WHEN A SENTENCE CLOSES:
- a full stop, question or exclamation mark has been followed by
  'confirm_seconds' of speech and read the same way twice running
- a pause of 'sentence_silence' seconds
- the sentence has run to 'max_buffer' seconds; then it breaks at the latest
  sentence mark, else a comma, else the longest pause between words

So sentences arrive about 'confirm_seconds' into the next one. Lower it for
speed; the test speech needed about a second to undo a wrong full stop.

After a sentence is cut off, two seconds of what came before are kept and read
again as context, so the model knows it is in mid-flow and does not start the
next words with a capital letter.

SYNTAX (the plain name, without ~, works too):
cohere_transcribe~
cohere_transcribe~ en clean

EXAMPLE:
cohere_transcribe~

INPUTS and PARAMETERS:

on/off:
Starts and stops listening. Whether it hears 'in' or the audio device is decided at the moment it is switched on.

audio device:
The input to listen to when nothing is patched into 'in'.

in:
A ~ signal to transcribe instead of a device - adc~, a voice, or stream~ for audio held as an array. Patch it before switching on. It is converted to 16 kHz on the way in.

model:
Which model. One for now: transcribe-2.0-nano.

language:
auto, or one of en fr de es it pt nl pl el ar ja ko zh vi. Setting it helps
with short or accented speech.

mode:
verbatim keeps the ums and false starts; clean leaves them out.

update_interval:
Seconds of new sound between re-readings. Each reading takes longer as the
sentence grows, so the node falls back to fewer when it must.

phrase_silence:
How long a pause, in seconds, closes a phrase. 0.8 by default.

sentence_silence:
How long a pause, in seconds, closes a sentence. 2.5 by default.

confirm_seconds:
How much speech must follow a sentence mark before it is believed.

max_buffer:
The longest sentence, in seconds, before it is broken anyway.

gain:
Input level. The model evens out loudness itself, so this matters less here.

debug:
Print each reading, its length and how long it took.

OUTPUTS:

in_progress:
The current phrase, revisable. Display this, or feed a fifo register.

phrase:
A closed phrase. Shift the fifo on this.

sentence_in_progress:
The open sentence so far. context_tracker 'provisional in'.

sentence:
A settled sentence. context_tracker 'text in'.

RELATED:
nemotron~, which is faster and never revises.
whisper~, which also re-reads, and hears noise as words.
context_tracker, which these feed."""

demo = [
    {'key': 'tog', 'init': 'toggle', 'pos': (30, 62), 'w': 45, 'h': 42},
    {'key': 'ct', 'init': 'cohere_transcribe~', 'pos': (30, 120), 'w': 340, 'h': 300},
    {'key': 'c0', 'comment': True, 'text': 're-reads the whole open sentence a few\ntimes a second, so later words can\ncorrect earlier ones',
     'pos': (30, 435)},

    {'key': 'td', 'init': 'text_display', 'pos': (420, 120), 'w': 340, 'h': 180,
     'props': {'width': 320, 'height': 140, 'max_lines': 100,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c2', 'comment': True, 'text': 'in_progress: the phrase as last heard -\nwords can change, not only arrive',
     'pos': (420, 315)},

    {'key': 'td2', 'init': 'text_display', 'pos': (420, 390), 'w': 340, 'h': 180,
     'props': {'width': 320, 'height': 140, 'max_lines': 100,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c4', 'comment': True, 'text': 'phrase: closed by a pause.\nShift a fifo on this.',
     'pos': (420, 585)},

    {'key': 'td3', 'init': 'text_display', 'pos': (420, 660), 'w': 340, 'h': 180,
     'props': {'width': 320, 'height': 140, 'max_lines': 100,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c6', 'comment': True, 'text': 'sentence_in_progress: the open sentence\nas currently heard, sent at each phrase',
     'pos': (420, 855)},

    {'key': 'td4', 'init': 'text_display', 'pos': (420, 960), 'w': 340, 'h': 180,
     'props': {'width': 320, 'height': 140, 'max_lines': 100,
               'autoscroll': True, 'font size': '24'}},
    {'key': 'c8', 'comment': True, 'text': 'sentence: settled - the accurate output.\nA pause mid-sentence is corrected here.',
     'pos': (420, 1155)},

    {'key': 'c9', 'comment': True, 'text': 'the model ends every clip with a full\nstop, even mid-word - in_progress\ndrops it. A sentence closes once its\nfull stop has had more speech after it',
     'pos': (30, 520)},
]
links = [('tog', '', 'ct', 'on/off'),
         ('ct', 'in_progress', 'td', '###text in'),
         ('ct', 'phrase', 'td2', '###text in'),
         ('ct', 'sentence_in_progress', 'td3', '###text in'),
         ('ct', 'sentence', 'td4', '###text in')]
print(build('cohere_transcribe', 'cohere_transcribe~ - speech to text, re-read as it grows', body,
            demo, links, demo_width=840, text_width=810, text_height=1500))
