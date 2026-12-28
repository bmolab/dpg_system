"""spacy: meaning as vectors, and the sentence builder."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import SIG, PLOT, INT, FLT, starter

HM = lambda n=4, lo=0.0, hi=1.0, fmt='%.2f': {
    'color': 'viridis', 'width': 200, 'height': 100, 'sample count': n,
    'min y': lo, 'max y': hi, 'update_mode': 'heat_map', 'number format': fmt}
MSG = lambda t: {'text in': t, 'font size': '24'}

MODEL = """
THEY ALL SHARE ONE LANGUAGE MODEL:
The first of these nodes to be created loads en_core_web_lg, and every spacy
node in every patch then shares it. It is a few hundred megabytes and takes a
moment, so the first one costs something and the rest are free.

If the model is not installed the nodes still build, but they do nothing at all
- no output, no error each time. A spacy node that is silent when everything is
wired correctly is the thing to suspect.
"""

# --------------------------------------------------------------- spacy_vector
body = """These turn words into vectors, so that meaning can be measured.

THE NODES:

spacy_vector      a phrase as 300 numbers
spacy_similarity  how alike two phrases are
spacy_confusion   every phrase in one list against every phrase in another

WHAT A WORD VECTOR IS:
Each word has been given a position in a 300-dimensional space, arranged so that
words used in similar contexts sit near each other. Nothing was hand-labelled;
the positions come from how the words were actually used across a very large
amount of text.

This is what lets a patch treat meaning as a quantity. 'apple' and 'pear' are
close together, 'apple' and 'engine' are far apart, and the distance is a number
you can threshold, plot or send to a synth.

A PHRASE IS THE AVERAGE OF ITS WORDS, AND THAT MATTERS:
spacy_vector gives one 300-number vector for whatever you send it, however long.
It gets there by averaging the vectors of the individual words - and averaging
is a blunt instrument.

It means word order is invisible: 'the dog bit the man' and 'the man bit the
dog' come out identical. It also means every extra word pulls the result towards
the middle, because common words like 'a', 'the' and 'in' sit near the centre of
the space and drag everything towards each other.

READ THE SIMILARITY NUMBERS HONESTLY:
Similarity runs 0 to 1, but it does NOT use the bottom of that range. Measured
on this model, over a spread of deliberately unrelated phrases:

single words        0.01 to 0.61, averaging about 0.21
whole phrases       0.25 to 0.85, averaging about 0.44

So 0.85 is a strong match between phrases and 0.4 means nothing in particular -
it is roughly what any two unrelated phrases score. Judge a number against that
baseline rather than against zero, and calibrate on your own material before
choosing a threshold.

The compression gets worse the longer the phrases are. 'apple' against itself is
1.0; against 'a red apple' it is 0.78; against 'a red apple sitting on a wooden
table in the morning light' it is 0.52 - the same subject, scored lower purely
for having more words around it. Compare short things.

spacy_confusion IS THE ONE TO REACH FOR FIRST:
It takes two lists and gives back the whole grid of comparisons at once - one
row per phrase in the second list, one column per phrase in the first. Sent to a
heat_map you can see the structure immediately, which is far more use than
squinting at single numbers.

SYNTAX:
spacy_vector
spacy_similarity
spacy_confusion

EXAMPLE:
spacy_similarity

INPUTS and PARAMETERS:

phrase in:
The phrase. spacy_vector turns it into a vector; spacy_similarity compares it with 'phrase 2 in', recomputing when either arrives.

phrase 2 in:
The second phrase to compare, on spacy_similarity. Either one arriving recomputes the answer.

input (spacy_confusion):
A list of words or phrases: these become the columns. Arriving, it recomputes the grid against the last input2.

input2 (spacy_confusion):
A list of words or phrases: these become the rows. Nothing is computed until it has arrived.

OUTPUTS: 

phrase vector out:
300 numbers.

phrase similarity out:
One number, 0 to 1.

output (spacy_confusion):
A matrix, rows by columns.
""" + MODEL + """
RELATED:
lemma first, if you want 'running' and 'ran' to be the same word.
np.cosine_similarity does the same arithmetic on vectors you already have."""

demo = [
    {'key': 'm1', 'init': 'message', 'pos': (30, 62), 'w': 220, 'h': 42,
     'props': MSG('a red apple')},
    {'key': 'm2', 'init': 'message', 'pos': (30, 120), 'w': 220, 'h': 42,
     'props': MSG('a green pear')},
    {'key': 'sim', 'init': 'spacy_similarity', 'pos': (30, 180), 'w': 230, 'h': 110},
    {'key': 'f1', 'init': 'float', 'pos': (30, 305), 'w': 127, 'h': 42, 'props': FLT},
    {'key': 'c0', 'comment': True, 'text': 'about 0.85 - a strong match',
     'pos': (30, 355)},
    {'key': 'm3', 'init': 'message', 'pos': (30, 400), 'w': 280, 'h': 42,
     'props': MSG('quantum field theory')},
    {'key': 'c1', 'comment': True, 'text': 'send this to the second inlet instead:\nabout 0.27 - and that is as low as\nunrelated phrases go. 0.4 means nothing.',
     'pos': (30, 450)},

    {'key': 'vec', 'init': 'spacy_vector', 'pos': (350, 62), 'w': 220, 'h': 80},
    {'key': 'inf', 'init': 'info', 'pos': (350, 160), 'w': 240, 'h': 80},
    {'key': 'c4', 'comment': True, 'text': '300 numbers, however long the phrase\nword order is invisible: it is an average',
     'pos': (350, 255)},

    {'key': 'm4', 'init': 'message', 'pos': (350, 400), 'w': 300, 'h': 42,
     'props': MSG('apple pear engine')},
    {'key': 'm5', 'init': 'message', 'pos': (350, 460), 'w': 360, 'h': 42,
     'props': MSG('fruit machine banana theory')},
    {'key': 'con', 'init': 'spacy_confusion', 'pos': (350, 520), 'w': 230, 'h': 110},
    {'key': 'hm', 'init': 'heat_map', 'pos': (350, 645), 'w': 208, 'h': 148,
     'props': HM(4)},
    {'key': 'c6', 'comment': True, 'text': 'rows apple/pear/engine, columns\nfruit/machine/banana/theory - the two\nfruits light up together, engine alone',
     'pos': (350, 805)},
]
links = [('m1', 'message out', 'sim', 'phrase in'),
         ('m2', 'message out', 'sim', 'phrase 2 in'),
         ('sim', 'phrase similarity out', 'f1', ''),
         ('m1', 'message out', 'vec', 'phrase in'),
         ('vec', 'phrase vector out', 'inf', 'in'),
         ('m4', 'message out', 'con', 'input2'),
         ('m5', 'message out', 'con', 'input'),
         ('con', 'output', 'hm', 'y')]
print(build('spacy_vector', 'spacy vectors - meaning as a measurable quantity', body,
            demo, links, demo_width=780, text_width=800, text_height=760))

# ---------------------------------------------------------------------- lemma
body = """lemma gives back the dictionary form of every word in a phrase.

'geese' becomes 'goose', 'were' becomes 'be', 'running' becomes 'run', 'better'
becomes 'well'. It is not chopping off endings - it knows the irregular forms,
because it has parsed the sentence and knows which word is doing what.

WHAT IT IS FOR:
Matching. Counting words, comparing phrases or looking for a term all work
better on lemmas, because 'run', 'running' and 'ran' stop being three different
things. Put it in front of a word count or a word_trigger and the results get
noticeably steadier.

WHAT COMES OUT:
A LIST, one lemma per word, in the order the words arrived. Punctuation is
kept as items of its own, so 'ran,' gives 'run' and ','. Capitals mostly go:
'The Mice' becomes 'the mouse'. A list going into it is joined back into one
phrase first, so a message node works as a source.

SYNTAX:
lemma

INPUTS:

text in:
A word, phrase or sentence. Receiving it triggers the node.

OUTPUTS:

lemmas out:
A list, one dictionary form per word.
""" + MODEL + """
RELATED:
rephrase also works from the grammar of a phrase.
spacy_similarity works on meaning rather than grammar."""

demo = [
    {'key': 's1', 'init': 'string', 'pos': (30, 62), 'w': 380, 'h': 42,
     'props': {'text in': 'the geese were running quickly', 'font size': '24', 'width': 340}},
    {'key': 's2', 'init': 'string', 'pos': (30, 115), 'w': 380, 'h': 42,
     'props': {'text in': 'The Mice ran, and she was better.', 'font size': '24', 'width': 340}},
    {'key': 'c0', 'comment': True, 'text': 'click either to send it', 'pos': (30, 165)},
    {'key': 'lm', 'init': 'lemma', 'pos': (30, 200), 'w': 180, 'h': 80},
    {'key': 'l1', 'init': 'list', 'pos': (30, 295), 'w': 380, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},
    {'key': 'c1', 'comment': True, 'text': 'geese -> goose, were -> be, running -> run\nit knows the irregular forms - it has\nparsed the sentence, not chopped endings',
     'pos': (30, 345)},
]
links = [('s1', 'string out', 'lm', 'text in'), ('s2', 'string out', 'lm', 'text in'),
         ('lm', 'lemmas out', 'l1', '')]
print(build('lemma', 'lemma - every word in its dictionary form', body,
            demo, links, demo_width=440, text_width=800, text_height=560))

# ------------------------------------------------------------------- rephrase
body = """rephrase builds a phrase out of fragments, using the grammar of each.

IT IS NOT WHAT ITS NAME SUGGESTS:
It does not simplify a sentence. It ACCUMULATES. Each fragment you send is
compared with the phrase built so far, part by part:

- if the phrase already has a part of the same kind - a noun phrase, a
  phrase starting with a preposition, a verb, an adjective - and the two are
  close enough in meaning, the new fragment REPLACES that part
- otherwise the fragment is added on the end, after a comma

Send it these, one at a time:

    a woman          -> a woman
    in a red coat    -> a woman, in a red coat
    she is walking   -> a woman , in a red walking coat
    a tall man       -> a tall man in a red walking coat
    in a blue coat   -> a tall man in a blue coat
    not blue         -> a tall man in a coat
    through the park -> a tall man in a coat, through the park
    no               -> a tall man in a coat

(the spacing around the commas really is uneven - it is stitching fragments
together, not writing them out)

Look at the third step. 'she' was taken to mean the woman it has been tracking,
and the verb was folded in as a modifier rather than appended - which is how 'a
red walking coat' happens. That is the character of this node: it is a
generative instrument that produces compressed, slightly strange descriptions,
not a grammar engine that produces correct ones. Judge it by whether the
results are worth having.

A fragment that starts with 'it', 'they', 'he' or 'she' has that word swapped
for the noun the phrase is about. A fragment that starts with 'not' takes a
word out: 'not blue' removes the adjective 'blue'.

STEPPING BACK:
'no', 'wrong' and 'go back' return to the previous phrase, whenever they
arrive. It remembers only one step: a second 'no' undoes the first, so
sending 'no' twice brings back the phrase you stepped away from. Sent before
there is any previous phrase, they do nothing.

THE SETTINGS, AND WHICH WAY THEY POINT:
'replace similarity' is how alike in meaning a fragment and a part of the phrase
must be before the fragment replaces that part. Raise it and more fragments are
added on the end; lower it and more of the phrase gets overwritten. 0.5 by
default.

'complexity replace threshold' is an upper limit on what it will try to fold
in. Complexity counts nouns, pronouns, verbs and prepositions, plus a quarter
of the word count - so 1.5 for 'a woman' and 9 for 'the old man walked slowly
across the wide empty square at dawn'. A fragment above the threshold is not
folded in: it replaces the whole phrase and the next fragment builds on it. The
default of 6 means it works with fragments, not whole sentences. Two exceptions:
a fragment whose main word is a preposition is always tried, and a long one
that starts with a word like 'and' or 'because' is added on the end.

'clear input pause' is how long a phrase stays live, in seconds. A fragment
arriving within that time of the last one is folded into the phrase in
progress; after a longer gap, the next fragment starts afresh. 40 by default.

'clip score threshold' goes with the 'clip score' inlet, which is a feedback
path. When the score last received there is at or above the threshold the node
stops rewriting and sends nothing at all - the reading is that whatever is
consuming the phrase is already doing well enough, so leave it alone. A
rephrase that has gone quiet is usually this, not a fault. The default of 640
is far above anything the inlet sees until you wire it.

'output as list' sends the result word by word instead of as one string.

SYNTAX:
rephrase

INPUTS and PARAMETERS:

text in:
A fragment. Receiving it folds it in and sends the result. A list is joined
back into one phrase first, so a message node works as a source.

clip score:
The feedback number. It does not trigger anything; it is held and checked when
the next fragment arrives.

MESSAGES:

full_tree <word>:
Sends, as a list, the word and everything that depends on it in the current
phrase.

bare_tree <word>:
The same, cut off where the next phrase begins. On 'a tall man in a coat, through
the park', 'full_tree man' sends the whole thing and 'bare_tree man' sends
'a tall man'. Only for a noun, verb or
preposition.

Either sends nothing if the word is not in the current phrase.

OUTPUTS:

results:
The accumulated phrase.
""" + MODEL + """
RELATED:
lemma also works from the grammar of a phrase.
spacy_similarity works on meaning rather than grammar.
context_tracker keeps track of place, time and actors across a stream of text."""

demo = [
    {'key': 'm1', 'init': 'message', 'pos': (30, 62), 'w': 180, 'h': 42,
     'props': MSG('a woman')},
    {'key': 'm2', 'init': 'message', 'pos': (30, 117), 'w': 220, 'h': 42,
     'props': MSG('in a red coat')},
    {'key': 'm3', 'init': 'message', 'pos': (30, 172), 'w': 220, 'h': 42,
     'props': MSG('she is walking')},
    {'key': 'm4', 'init': 'message', 'pos': (30, 227), 'w': 180, 'h': 42,
     'props': MSG('a tall man')},
    {'key': 'm5', 'init': 'message', 'pos': (30, 282), 'w': 220, 'h': 42,
     'props': MSG('in a blue coat')},
    {'key': 'm6', 'init': 'message', 'pos': (30, 337), 'w': 160, 'h': 42,
     'props': MSG('not blue')},
    {'key': 'm7', 'init': 'message', 'pos': (30, 392), 'w': 240, 'h': 42,
     'props': MSG('through the park')},
    {'key': 'm8', 'init': 'message', 'pos': (30, 447), 'w': 140, 'h': 42,
     'props': MSG('no')},
    {'key': 'c0', 'comment': True, 'text': "click these in order, one at a time,\nless than 40 seconds apart\n'no' steps back to the previous phrase",
     'pos': (30, 500)},

    {'key': 'rp', 'init': 'rephrase', 'pos': (300, 62), 'w': 300, 'h': 260},
    {'key': 'l2', 'init': 'string', 'pos': (300, 340), 'w': 420, 'h': 42,
     'props': {'text in': '', 'font size': '24', 'width': 380}},
    {'key': 'c1', 'comment': True, 'text': 'a fragment like part of the phrase\nreplaces it; anything else goes on the end',
     'pos': (300, 390)},
]
links = [('m1', 'message out', 'rp', 'text in'),
         ('m2', 'message out', 'rp', 'text in'),
         ('m3', 'message out', 'rp', 'text in'),
         ('m4', 'message out', 'rp', 'text in'),
         ('m5', 'message out', 'rp', 'text in'),
         ('m6', 'message out', 'rp', 'text in'),
         ('m7', 'message out', 'rp', 'text in'),
         ('m8', 'message out', 'rp', 'text in'),
         ('rp', 'results', 'l2', '')]
print(build('rephrase', 'rephrase - a phrase built from fragments', body,
            demo, links, demo_width=760, text_width=800, text_height=760))
