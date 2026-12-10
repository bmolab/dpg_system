"""neural_probe: which features of a network layer a picture sets off."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

body = """neural_probe runs a picture into the network neural_synth grows from, and reports which features of one layer respond to it most strongly.

It is neural_synth turned around. The synth starts from a feature and grows the picture that sets it off; the probe starts from a picture and finds the features it sets off. The two meet: the features the probe reports are ones the synth can grow.

WHAT IT REPORTS:
A picture sent to 'image' (an RGB array, such as a cv_camera frame) is scaled so its shorter side is 'size' pixels (224 by default, the size the network was trained on) and run through Inception5h up to 'layer'. Every channel of that layer responds more or less strongly at every spot of the picture. 'measure' turns that into one score per channel: mean, the response averaged over the whole picture (what the picture is full of), or peak, the strongest response anywhere (what stands out at one spot).

'features' sends the channel numbers of the 'top' highest scores, strongest first, and 'strengths' sends the scores. 'map' sends where in the picture the strongest feature responds, as a small grey image (0 to 1), which can serve as a 'mask' for neural_synth or be looked at. 'direction' sends the layer's whole response, every channel in proportion to its score, in the form neural_synth's 'direction' input takes.

'classes' sends the network's own final answer instead: its 'class count' likeliest ImageNet classes (the thousand words it was trained to say), and 'class scores' their probabilities, which add up to at most 1. This is the whole network, whatever 'layer' is set to, and it is only worked out while one of them (or 'class mix') is linked; when 'layer' is a mixed block the probe carries on from it rather than starting the picture again.

'class mix' sends the same guesses ready for biggan's 'class' input: class number, weight, class number, weight, in the standard ImageNet numbering biggan uses (the network's own list is in another order, and the probe translates), with the weights rescaled to add up to 1. A camera into the probe into biggan paints what the network thinks it is looking at; a lower 'class count' keeps the picture to the surest guesses.

'flatten' (0 to 1) spreads the class mix more evenly over the guesses. The network is usually much surer of its first guess than of the rest, so the mix is mostly that one class; flatten raises each weight to the power 1 minus flatten before rescaling, which lifts the weaker guesses. At 0 the weights are the probabilities, at 0.5 a guess of 0.8, 0.15, 0.05 becomes about 0.59, 0.26, 0.15, and at 1 every guess counts the same. It changes only 'class mix', not 'class scores', and moving it sends the mix again from the last picture without running the network.

Changing 'layer', 'top' or 'measure' reports again on the last picture.

GROWING WHAT A PICTURE SETS OFF:
Give neural_synth the same 'layer'. The first of 'features' is then a 'feature' for it. The whole list can go to 'octave schedule', which grows the strongest feature in the first octave and the following ones in later octaves, holding the last. 'direction' grows the mix of everything the picture set off rather than one feature.

Early layers (conv2d, mixed3) answer to colours, edges and textures; mixed4 to parts and materials; mixed5 to objects. The scores are not comparable between layers, and within a layer some channels respond strongly to nearly everything, so they turn up near the top for most pictures: what changes from picture to picture tells more than what is always there.

A larger 'size' lets each feature see a smaller part of the picture, so finer things set them off; 0 uses the picture at the size it comes. The network needs its weights file, as neural_synth does (python -m dpg_system.neural_synth.convert_inception5h).

SYNTAX:
neural_probe [layer]

EXAMPLE:
neural_probe mixed4d

INPUTS and PARAMETERS:

image:
The picture to run through the network.

layer:
The layer whose channels are ranked.

top:
How many features to report.

flatten:
0 to 1: evens out the class mix weights, from the probabilities as they are (0) to all equal (1).

measure (option):
mean over the picture, or peak anywhere in it.

size (option):
Pixels along the picture's shorter side; 0 for as it comes.

class count (option):
How many class guesses 'classes' sends.

device (option):
Where the network runs.

OUTPUTS:

features:
Channel numbers, strongest first.

strengths:
Their scores.

map:
Where the strongest feature responds, a grey image 0 to 1.

direction:
The layer's whole response, for neural_synth.

classes:
The network's likeliest ImageNet classes for the picture.

class scores:
Their probabilities.

class mix:
The guesses as a weighted class mix for biggan's 'class' input.

RELATED:
neural_synth grows the features; biggan paints a class mix; neural_words names a feature; neural_atlas chooses directions from a map of photographs."""

demo = [
    {'key': 'c0', 'comment': True, 'text': 'camera on', 'pos': (30, 62)},
    {'key': 'on', 'init': 'toggle', 'pos': (30, 105), 'w': 50, 'h': 42},
    {'key': 'cam', 'init': 'cv_camera', 'pos': (30, 165), 'w': 220, 'h': 120,
     'props': {'on/off': False}},

    {'key': 'c1', 'comment': True, 'text': 'what the picture sets off', 'pos': (300, 62)},
    {'key': 'np', 'init': 'neural_probe', 'pos': (300, 115), 'w': 300, 'h': 190,
     'props': {'layer': 'mixed4d_3x3_bottleneck_pre_relu', 'top': 8}},
    {'key': 'c2', 'comment': True, 'text': 'features, strongest first', 'pos': (300, 350)},
    {'key': 'l1', 'init': 'list', 'pos': (300, 393), 'w': 330, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},
    {'key': 'c5', 'comment': True, 'text': 'what the network says it is', 'pos': (300, 470)},
    {'key': 'l2', 'init': 'list', 'pos': (300, 513), 'w': 330, 'h': 42,
     'props': {'text in': '', 'font size': '24'}},

    {'key': 'c3', 'comment': True, 'text': 'each picture grows them,\none per octave', 'pos': (680, 62)},
    {'key': 'ns', 'init': 'neural_synth', 'pos': (680, 115), 'w': 330, 'h': 260,
     'props': {'run': True, 'layer': 'mixed4d_3x3_bottleneck_pre_relu', 'apply': 'next image',
               'at end': 'repeat', 'width': 640, 'height': 360, 'octaves': 9, 'iterations': 100,
               'frame every': 2}},

    {'key': 'c4', 'comment': True, 'text': 'the picture as it grows', 'pos': (1050, 62)},
    {'key': 'ctx', 'init': 'mgl_context', 'pos': (1050, 115), 'w': 500, 'h': 290,
     'props': {'auto_render': True, 'width': 640, 'height': 360,
               'display_width': 480, 'display_height': 270}},
    {'key': 'img', 'init': 'mgl_image', 'pos': (1050, 440), 'w': 130, 'h': 80},
]
links = [('on', '', 'cam', 'on/off'),
         ('cam', '', 'np', 'image'),
         ('np', 'features', 'l1', ''),
         ('np', 'classes', 'l2', ''),
         ('np', 'features', 'ns', 'octave schedule'),
         ('ctx', 'mgl_chain', 'img', 'mgl chain in'),
         ('ns', 'frame', 'img', 'texture')]
print(build('neural_probe', 'neural_probe - the features a picture sets off', body,
            demo, links, demo_width=1590, text_width=800, text_height=1200))
