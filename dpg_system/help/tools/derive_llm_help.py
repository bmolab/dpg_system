"""Give every language model's help page the layout of the hand-made gemma_4 page.

    python3 dpg_system/help/tools/derive_llm_help.py [path to a gemma_4 layout]

gemma_4_help.json is David's hand layout. With a path, that patch becomes the
new gemma_4 page first. The other pages are copies of it with their own model,
title, note and prose; the prose of all four is the `body` in their
make_*_help.py. After running this, check the pages with

    python3 dpg_system/help/tools/relayout.py --minimal --dry-run dpg_system/help/<stem>_help.json
"""
import copy, importlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HELP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from build_help import annotation_box
from reflow_prose import reflow

LLM_HEIGHT = 574     # measured by relayout.py

# stem, generator holding the prose, title, note beside the toggle, node properties
PAGES = [
    ('gemma_4', 'make_gemma_help', 'gemma_4 - a language model you can reach into',
     'switch on and WAIT - the model is loaded\nhere, and downloaded the first time', None),
    ('qwen_moe', 'make_qwen_help', 'qwen_moe - a mixture of experts, in this process',
     'switch on and WAIT - twenty gigabytes\nof weights load here', {}),
    ('bonsai_2', 'make_bonsai_help', 'bonsai_2 - a 27B model in seven gigabytes',
     'switch on and WAIT - the server starts\nhere, and the 7.2 GB of weights are\ndownloaded the first time',
     {'n_ctx': 8192}),
    ('inkling_2', 'make_inkling_help', 'inkling_2 - a looped model from Thinking Machines',
     'switch on and WAIT - the server starts\nhere, and the 15.7 GB of weights are\ndownloaded the first time',
     {'n_ctx': 16384}),
]


def nodes_of(patch):
    return patch['nodes']


def set_prop(node, name, value):
    for p in node['properties'].values():
        if p['name'] == name:
            p['value'] = value
            return True
    return False


def find(patch, test):
    found = [n for n in nodes_of(patch).values() if test(n)]
    assert len(found) == 1, (len(found), [n['name'] for n in found])
    return found[0]


def tidy(patch, stem):
    """Patch state that should not be on a help page: the model switched on,
    and the last answer."""
    for n in nodes_of(patch).values():
        if n['name'] == 'toggle':
            set_prop(n, '', False)
        elif n['name'] == stem:
            set_prop(n, 'on / off', False)
        elif n['name'] == 'string':
            # the saved width option (520) is what the box opens at, and it was
            # wider than the box as laid out; the node is 30 wider than its box
            set_prop(n, 'width', n['width'] - 30)
        elif n['name'] == 'text_editor':
            set_prop(n, 'text in', '')
            if 'text' in n:
                n['text'] = ''
    # left far below the page by the old generated layout
    nodes = nodes_of(patch)
    for k in [k for k, n in nodes.items() if n['name'] == 'text_block'
              and n.get('text', '').startswith('auto_render redraws')]:
        del nodes[k]
    # the node grew by two checkboxes: keep the display nodes clear of it
    llm = find(patch, lambda n: n['name'] == stem)
    llm['height'] = max(llm['height'], LLM_HEIGHT)
    shift = llm['position_y'] + llm['height'] + 14 - find(
        patch, lambda n: n['name'] == 'mgl_context')['position_y']
    if shift > 0:
        for n in nodes.values():
            if n['name'] in ('mgl_context', 'mgl_image', 'llm_layout'):
                n['position_y'] += shift
    close = find(patch, lambda n: n['name'] == 'close')
    close['position_y'] = max(n['position_y'] + n['height'] for n in nodes.values()
                              if n['name'] != 'close' and n['position_x'] < 800) + 20


def fill(patch, stem, module, title, note, props):
    body = reflow(importlib.import_module(module).body)
    prose = find(patch, lambda n: n['name'] == 'text_block' and len(n.get('text', '')) > 500)
    set_prop(prose, 'block', body)
    prose['text'] = body
    if props is None:
        return
    head = find(patch, lambda n: n['name'] == 'comment' and n['comment'].startswith('gemma_4'))
    head['init'], head['comment'] = 'comment ' + title, title
    head['width'] = int(head['width'] * len(title) / 45)
    set_prop(head, 'text', title)
    hint = find(patch, lambda n: n['name'] == 'text_block'
                and n.get('text', '').startswith('switch on'))
    w, h = annotation_box(note)
    hint['text'] = note
    hint['width'], hint['height'] = w + 8, h + 16
    for name, value in (('block', note), ('width', w), ('height', h)):
        set_prop(hint, name, value)
    llm = find(patch, lambda n: n['name'] == 'gemma_4')
    llm['name'] = stem
    # sampling defaults differ between models: save only what the page sets
    llm['properties'] = {str(i): {'name': k, 'value': v, 'value_type': type(v).__name__}
                         for i, (k, v) in enumerate(props.items())}
    for link in patch['links'].values():
        for end in ('source_node_name', 'dest_node_name'):
            if link.get(end) == 'gemma_4':
                link[end] = stem
    patch['name'] = stem + '_help'
    patch['path'] = os.path.join(HELP, stem + '_help.json')


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HELP, 'gemma_4_help.json')
    template = json.load(open(source))
    tidy(template, 'gemma_4')
    template['name'] = 'gemma_4_help'
    template['path'] = os.path.join(HELP, 'gemma_4_help.json')
    for stem, module, title, note, props in PAGES:
        patch = copy.deepcopy(template)
        fill(patch, stem, module, title, note, props)
        path = os.path.join(HELP, stem + '_help.json')
        with open(path, 'w') as f:
            json.dump(patch, f, indent=4)
        print(path)


if __name__ == '__main__':
    main()
