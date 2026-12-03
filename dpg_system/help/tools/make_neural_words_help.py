"""neural_words: the words associated with one feature of a network layer."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build
from help_common import INT

body = """neural_words names a feature. Give it a layer and a feature number, the way neural_synth takes them, and it reports the ImageNet classes (the thousand words the network was trained to say) most associated with that feature.

A feature is one channel of a layer. neural_synth grows a picture of what it responds to; neural_words says what the network makes of it in words. Late layers give the clearest answers: mixed4c feature 447 is a car detector, and both methods say limousine, pickup, minivan.

TWO WAYS TO ASK:
'method' votes for: what the feature tells the classifier. The layer's ordinary activation (its average over 100,000 spots of real photographs, from the activation atlas) is run through the rest of the network twice, once as it is and once with this one feature turned up hard, and the classes are ranked by how much they rise. This is what the feature pushes the network toward saying.

'method' found in: what the feature tends to see. Every cell of the layer's activation atlas is a group of similar spots of real photographs, already labelled with the classes it points to. The cells are weighted by how strongly the feature is active in them, and the classes ranked by how much more often they turn up there than across the whole atlas.

The two agree for clear-cut features and part ways for mixed ones, which is worth knowing too: a feature can fire on fur and vote for weasels.

LAYERS:
Words come from the mixed blocks, mixed3a to mixed5b, whose atlases must be built (python -m dpg_system.neural_synth.atlas all). A branch of a block, such as mixed4c_3x3 or mixed4c_3x3_pre_relu, is part of the block's output, so its features are found inside the block and named too (the status line shows where). Bottlenecks and earlier layers feed the blocks without being part of them, so they have no words and are not in the 'layer' list. Words in mixed3 layers are loose: those features are colours and textures, and many classes share them.

'target' takes a list [layer, feature], so a list or neural_synth's 'target' output (its first layer and feature are used) can set both at once.

SYNTAX:
neural_words [layer] [feature]

EXAMPLE:
neural_words mixed4c 447

INPUTS and PARAMETERS:

target:
A list [layer, feature]; sets both and reports.

feature:
The channel number within 'layer'.

layer:
A mixed block or one of its branches.

count:
How many words to report.

method (option):
votes for, or found in.

OUTPUTS:

words:
Class names, strongest first.

scores:
Their scores (logit rise for votes for; weighted share x log lift for found in).

RELATED:
neural_synth grows the feature; neural_probe finds the features a picture sets off; neural_atlas chooses directions by class name."""

demo = [
    {'key': 'c0', 'comment': True, 'text': 'feature', 'pos': (30, 62)},
    {'key': 'f', 'init': 'int', 'pos': (30, 105), 'w': 127, 'h': 42, 'props': dict(INT, **{'': 447})},

    {'key': 'c1', 'comment': True, 'text': 'what it votes for', 'pos': (220, 62)},
    {'key': 'nw1', 'init': 'neural_words', 'pos': (220, 105), 'w': 330, 'h': 140,
     'props': {'layer': 'mixed4c', 'feature': 447, 'count': 6, 'method': 'votes for'}},
    {'key': 'l1', 'init': 'list', 'pos': (220, 270), 'w': 420, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},

    {'key': 'c2', 'comment': True, 'text': 'what it is found in', 'pos': (220, 350)},
    {'key': 'nw2', 'init': 'neural_words', 'pos': (220, 393), 'w': 330, 'h': 140,
     'props': {'layer': 'mixed4c', 'feature': 447, 'count': 6, 'method': 'found in'}},
    {'key': 'l2', 'init': 'list', 'pos': (220, 558), 'w': 420, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},

    {'key': 'c3', 'comment': True, 'text': 'what it looks like', 'pos': (700, 62)},
    {'key': 'ns', 'init': 'neural_synth', 'pos': (700, 105), 'w': 330, 'h': 260,
     'props': {'run': True, 'layer': 'mixed4c', 'feature': 447, 'apply': 'next image',
               'at end': 'hold', 'width': 640, 'height': 360, 'octaves': 6, 'iterations': 60,
               'frame every': 2}},
    {'key': 'ctx', 'init': 'mgl_context', 'pos': (1070, 105), 'w': 500, 'h': 290,
     'props': {'auto_render': True, 'width': 640, 'height': 360,
               'display_width': 480, 'display_height': 270}},
    {'key': 'img', 'init': 'mgl_image', 'pos': (1070, 430), 'w': 130, 'h': 80},
]
links = [('f', '', 'nw1', 'feature'),
         ('f', '', 'nw2', 'feature'),
         ('f', '', 'ns', 'feature'),
         ('nw1', 'words', 'l1', ''),
         ('nw2', 'words', 'l2', ''),
         ('ctx', 'mgl_chain', 'img', 'mgl chain in'),
         ('ns', 'frame', 'img', 'texture')]
print(build('neural_words', 'neural_words - the words a feature is associated with', body,
            demo, links, demo_width=1610, text_width=800, text_height=1250))
