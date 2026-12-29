"""video_to_betas: an SMPL body shape for the person in a video."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_help import build

body = """video_to_betas looks at a video of a person and works out the shape of their body, as SMPL betas for the other SMPL nodes.

HOW IT WORKS:
A body does not change shape during a video, so nothing is tracked. The node looks at frames scattered over the whole video, keeps those where the person is whole, inside the frame and clear of anyone else, estimates a shape from each, and takes the median. 40 usable frames take well under a minute, however long the video is. It works in the background; the patch keeps running.

HEIGHT AND WEIGHT:
A single camera sees proportions well and size badly: a small person close by looks like a large one further off. If you know the performer's height, enter it. The whole body is scaled to it. A measured weight adjusts the girth and keeps the bones and height; it goes on where weight usually does, more at the waist than the legs. Leave either at 0 if you do not know it.

Changing gender, height or weight after a run refits at once, without looking at the video again.

GENDER AND CONVERSION:
Betas only mean something for the body model they were made with. The estimate is made with the neutral SMPL body. Choose neutral and the betas are passed on as they are; choose male or female and this node converts them. Betas from VIBE itself have not been converted: put straight into the male model they can give a body more than 10 cm too tall.

CHECK WHO IT FOUND:
'frames used' is a picture of every frame it used, numbered. If the wrong person is in some of them, send 'drop' and their numbers, such as drop 3 17. keep_all brings them back. A few wrong frames hardly move the median. If there are many, set 'person', or choose a stretch of the video where the performer is alone with 'start seconds' and 'end seconds'.

WHAT IT NEEDS:
Three files that come with VIBE: spin_model_checkpoint.pth.tar, smpl_mean_params.npz and SMPL_NEUTRAL.pkl. They are looked for in dpg_system/models/vibe_data and then ~/Dev/VIBE/data/vibe_data, or in the folder you give in the options. The first run ever downloads a person detector (74 MB).

SYNTAX:
video_to_betas [path]

EXAMPLE:
video_to_betas ~/Movies/take1.mov

INPUTS and PARAMETERS:

run:
Start looking at the video.

path:
The video file.

choose:
Choose the video file in a dialog.

gender:
male, female or neutral: which SMPL-H body the betas are for.

height cm:
Measured height without shoes, or 0 if unknown.

weight kg:
Measured weight, or 0 if unknown.

cancel:
Stop a run. The previous result is kept.

person (option):
Whom to use when several people are in the frame: tallest, leftmost or rightmost.

samples (option):
How many usable frames to collect.

start seconds (option):
Where in the video to start looking.

end seconds (option):
Where to stop looking. 0 is the end of the video.

vibe_data folder (option):
Where the VIBE files are, if not in the usual places.

OUTPUTS:

config:
A dictionary with 'betas' and 'gender', and 'total_mass' if a weight was given. Send it to smpl_beta_editor to see, adjust and save the shape, or straight to the config inlet of the other SMPL nodes.

betas:
The ten numbers on their own.

info:
A dictionary: height and weight of the result, the height and weight the video alone suggested, how many frames were used, how much the estimates varied, and the error of the conversion in millimetres.

frames used:
A picture of the frames that were used, numbered, with their times.

RELATED:
smpl_beta_editor adjusts and saves betas. smpl_torque, floor_zero and mgl_smpl_mesh take the config."""

demo = [
    {'key': 'c0', 'comment': True, 'text': 'choose a video, then run', 'pos': (30, 62)},
    {'key': 'vb', 'init': 'video_to_betas', 'pos': (30, 105), 'w': 330, 'h': 260},
    {'key': 'c2', 'comment': True, 'text': 'see, adjust and save the shape', 'pos': (430, 62)},
    {'key': 'be', 'init': 'smpl_beta_editor', 'pos': (430, 105), 'w': 300, 'h': 420},
    {'key': 'c1', 'comment': True, 'text': 'leave out frames by number', 'pos': (30, 420)},
    {'key': 'm1', 'init': 'message', 'pos': (30, 460), 'w': 160, 'h': 42,
     'props': {'text in': 'drop 3 17', 'font size': '24'}},
    {'key': 'm2', 'init': 'message', 'pos': (210, 460), 'w': 140, 'h': 42,
     'props': {'text in': 'keep_all', 'font size': '24'}},
    {'key': 'c3', 'comment': True, 'text': 'the frames that were used', 'pos': (30, 600)},
    {'key': 'ctx', 'init': 'mgl_context', 'pos': (30, 640), 'w': 500, 'h': 290,
     'props': {'auto_render': True, 'width': 896, 'height': 560,
               'display_width': 480, 'display_height': 300}},
    {'key': 'img', 'init': 'mgl_image', 'pos': (560, 640), 'w': 130, 'h': 80},
]
links = [('vb', 'config', 'be', 'betas_in'),
         ('m1', '', 'vb', 'path'), ('m2', '', 'vb', 'path'),
         ('ctx', 'mgl_chain', 'img', 'mgl chain in'),
         ('vb', 'frames used', 'img', 'texture')]
print(build('video_to_betas', 'video_to_betas - a body shape from a video', body,
            demo, links, demo_width=760, text_width=800, text_height=1000))
