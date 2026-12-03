"""Small building blocks shared by the help-patch generator scripts."""

def SIG(shape='sin', period=2.0, rng=1.0, bipolar=True, vec=1):
    """Property block for a signal node."""
    return {'on': True, 'period': period, 'shape': shape, 'range': rng,
            'bipolar': bipolar, 'vector size': vec}


def PLOT(miny=-1.0, maxy=1.0, count=200, style='line'):
    """Property block for a plot node showing a stream of samples."""
    return {'color': 'none', 'width': 200, 'height': 128, 'style': style,
            'update style': 'input is stream of samples', 'sample count': count,
            'min x': 0.0, 'max x': float(count), 'min y': miny, 'max y': maxy}


INT = {'format': '%d', 'width': 100, 'font size': '24'}
FLT = {'format': '%.3f', 'width': 100, 'font size': '24'}


def starter(x=30, y=62):
    """load_bang -> t 1: the pair that switches a signal node on at load."""
    return [{'key': 'lb', 'init': 'load_bang', 'pos': (x, y), 'w': 88, 'h': 46},
            {'key': 'tt', 'init': 't 1', 'pos': (x + 120, y + 4), 'w': 22, 'h': 46}]


START_LINKS = [('lb', 'out', 'tt', '')]


def MGL_DISPLAY(src_key, src_out, ctx_pos, img_pos):
    """An image shown through mgl: src_out -> mgl_image's texture, drawn into
    an mgl_context that shows it IN the node. The context renders at 1920 x
    1080, the size llm_layout lays its text out at, so the full-screen quad is
    filled without distortion; the node shows it at 480 x 270.
    Returns (demo entries, links)."""
    demo = [
        {'key': 'ctx', 'init': 'mgl_context', 'pos': ctx_pos, 'w': 500, 'h': 330,
         'props': {'auto_render': True, 'display_mode': 'node',
                   'width': 1920, 'height': 1080,
                   'display_width': 480, 'display_height': 270}},
        {'key': 'img', 'init': 'mgl_image', 'pos': img_pos, 'w': 160, 'h': 70},
        {'key': 'c_img', 'comment': True,
         'text': 'mgl_image draws the layout across the\nwhole context, shown in the node below',
         'pos': (img_pos[0], img_pos[1] + 80)},
        {'key': 'c_ctx', 'comment': True,
         'text': 'auto_render redraws every frame; the context renders at\n1920 x 1080, the size llm_layout sets its text at',
         'pos': (ctx_pos[0], ctx_pos[1] + 350)},
    ]
    links = [(src_key, src_out, 'img', 'texture'),
             ('ctx', 'mgl_chain', 'img', 'mgl chain in')]
    return demo, links


def LLM_LAYOUT_DISPLAY(llm_key, y=1300):
    """The proper layout display for an LLM node: layout_out -> llm_layout ->
    mgl_image's texture, drawn into an mgl_context that shows it in the node.

    mgl_context (see MGL_DISPLAY) sits under llm_layout with mgl_image between
    them to the right, so both cords run left to right without crossing a node.
    Returns (demo entries, links) to add to a generator's own."""
    demo = [
        {'key': 'c_ll', 'comment': True,
         'text': 'the layout: every token placed as it arrives and coloured by\n'
                 'colour_mode - temperature, entropy or probability',
         'pos': (30, y)},
        {'key': 'll', 'init': 'llm_layout', 'pos': (30, y + 60), 'w': 320, 'h': 260},
    ]
    links = [(llm_key, 'layout_out', 'll', 'input')]
    mgl_demo, mgl_links = MGL_DISPLAY('ll', 'layout', (30, y + 360), (580, y + 220))
    return demo + mgl_demo, links + mgl_links
