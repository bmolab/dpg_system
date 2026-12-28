"""Build help/tooltips.json: hover text for node ports, taken from help pages.

Most help pages describe each port in an INPUTS (or INPUTS AND PARAMETERS)
section and an OUTPUTS section, one entry per port:

    in:
    The value to add to the running total.

    reset:
    A button that returns the total to zero.

This reads those entries and writes, per help file stem,

    {stem: {"*":         {"in": {port: text}, "out": {port: text}},
            "<node name>": {...}}}

"*" applies to every node the page documents. An entry whose heading ends in
a node name in brackets -- "message (button_set)" -- applies only to that
node, which is how a page serving a family tells its members apart.

The app loads this file once (HelpTooltips in node.py) and puts each text on
the matching port's widget, or on its name when it has no widget. A tooltip
set in code wins. Nothing here runs at patch time.

    python3 make_tooltips.py            # write tooltips.json, print totals
    python3 make_tooltips.py --misses   # also list headings that match no port

Rerun after editing help prose or renaming ports (regenerate iface.json first).
"""
import glob
import json
import os
import re
import sys
import collections

HERE = os.path.dirname(os.path.abspath(__file__))
HELP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from check_coverage import resolve  # noqa: E402

OUT_PATH = os.path.join(HELP, 'tooltips.json')

# A section header: a line of capitals ending in a colon (OUTPUTS:, RELATED:).
SECTION_RE = re.compile(r'^[A-Z][A-Z0-9 \'/&\-]*:\s*$')
INPUTS_RE = re.compile(r'^(INPUTS?|INPUTS? AND PARAMETERS|OPTIONS|PARAMETERS)\s*:\s*$', re.I)
OUTPUTS_RE = re.compile(r'^OUTPUTS?\s*:\s*$', re.I)
TRAILING_PAREN_RE = re.compile(r'^(.*?)\s*\(([^()]*)\)\s*$')
MAX_HEADING = 70
MAX_TEXT = 500


def page_text(path):
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception:
        return None
    # A page with a subpatcher is saved as {'patches': {...}}, each patch
    # with its own 'nodes'; a plain page has 'nodes' at the top.
    texts = []

    def gather(patch):
        nodes = patch.get('nodes') or {}
        for n in (nodes.values() if isinstance(nodes, dict) else nodes):
            if n.get('name') == 'text_block' and n.get('text'):
                texts.append(n['text'])
        subs = patch.get('patches') or {}
        for sub in (subs.values() if isinstance(subs, dict) else subs):
            gather(sub)

    gather(d)
    # Each block ends any section open in it: the text after an entry at the
    # foot of one block is the next block's prose, not more of that entry.
    return '\n\nEND OF BLOCK:\n\n'.join(texts) if texts else None


def sections(text):
    """Yield (kind, lines) for each INPUTS-like and OUTPUTS section."""
    kind, lines = None, []
    for line in text.split('\n'):
        s = line.strip()
        if INPUTS_RE.match(s) or OUTPUTS_RE.match(s) or SECTION_RE.match(s):
            if kind is not None:
                yield kind, lines
            kind = 'in' if INPUTS_RE.match(s) else 'out' if OUTPUTS_RE.match(s) else None
            lines = []
        elif kind is not None:
            lines.append(line)
    if kind is not None:
        yield kind, lines


def is_heading(line):
    s = line.strip()
    return (s.endswith(':') and 0 < len(s) <= MAX_HEADING
            and ':' not in s[:-1] and not s.endswith('::'))


def is_prose_header(line):
    """'ONCE PER VALUE, NOT PER SECOND:' heads prose inside a section, not a
    port. Port names are lower case or short ('A', 'RGB image')."""
    s = line.strip()[:-1]
    letters = [c for c in s if c.isalpha()]
    return (len(s) >= 8 and letters
            and sum(c.isupper() for c in letters) / len(letters) >= 0.5)


def clip(text, limit=MAX_TEXT):
    """Whole paragraphs while they fit; else the first one cut at a sentence."""
    if len(text) <= limit:
        return text
    out = ''
    for para in text.split('\n'):
        if len(out) + len(para) + 1 > limit:
            break
        out = (out + '\n' + para) if out else para
    if not out:
        cut = text[:limit]
        end = max(cut.rfind('. '), cut.rfind('.\n'))
        out = cut[:end + 1] if end > limit // 3 else cut.rstrip() + ' ...'
    return out


def entries(lines):
    """(heading, text) pairs. A heading is a short line ending in ':' that
    starts a paragraph; its text runs to the next heading."""
    out = []
    heading, body = None, []
    prev_blank = True
    for line in lines:
        if prev_blank and is_heading(line) and is_prose_header(line):
            if heading is not None:
                out.append((heading, body))
            heading, body = None, []
        elif prev_blank and is_heading(line):
            if heading is not None:
                out.append((heading, body))
            heading, body = line.strip()[:-1].strip(), []
        elif heading is not None:
            body.append(line)
        prev_blank = not line.strip()
    if heading is not None:
        out.append((heading, body))
    result = []
    for h, body in out:
        text = '\n'.join(re.sub(r'[ \t]+', ' ', b).strip() for b in body)
        text = re.sub(r'\n{3,}', '\n\n', text).strip()
        if text:
            result.append((h, clip(text)))
    return result


def split_names(s):
    parts = re.split(r'\s+/\s+|,\s+', s)
    return [p.strip().strip("'\"") for p in parts if p.strip()]


def interpret(heading, family, labels_of):
    """-> (names, qualifier nodes or None). Port names are matched against
    the family's real labels so that a bracket belonging to the label
    ('choice (+-1)') is kept, and one that only notes the widget type
    ('scale (drag float, also an inlet)') is dropped."""
    all_labels = set().union(*labels_of.values()) if labels_of else set()
    if heading in all_labels:
        return [heading], None
    qualifier = None
    body = heading
    m = TRAILING_PAREN_RE.match(heading)
    if m:
        inner = [q.strip() for q in m.group(2).split(',')]
        if inner and all(q in family for q in inner):
            qualifier = inner
        body = m.group(1)
    names = []
    for piece in split_names(body) if body else []:
        if piece in all_labels:
            names.append(piece)
            continue
        pm = TRAILING_PAREN_RE.match(piece)
        names.append(pm.group(1).strip() if pm else piece)
    return [n for n in names if n], qualifier


def main():
    show_misses = '--misses' in sys.argv
    iface, stems, index, covered, missing = resolve()

    family = collections.defaultdict(set)
    for label, stem in covered.items():
        family[stem].add(label)
    labels_of_node = {}
    dynamic = set()
    for label, v in iface.items():
        labs = set()
        for e in v['elements']:
            if e['kind'] in ('input', 'option', 'property', 'output'):
                if e['label'] == '<dynamic>':
                    dynamic.add(label)
                labs.add(e['label'].lstrip('#'))
        labels_of_node[label] = labs

    tips = {}
    misses = []
    matched_nodes = set()
    n_entries = n_matched = 0
    for path in sorted(glob.glob(os.path.join(HELP, '*_help.json'))):
        stem = os.path.basename(path)[:-len('_help.json')]
        text = page_text(path)
        if not text:
            continue
        fam = family.get(stem, set()) | ({stem} if stem in iface else set())
        labels_of = {n: labels_of_node.get(n, set()) for n in fam}
        page = {}
        for kind, lines in sections(text):
            for heading, body in entries(lines):
                names, qualifier = interpret(heading, fam, labels_of)
                targets = qualifier or ['*']
                n_entries += 1
                hit = False
                # One description shared by several ports ('volume /
                # input_code') reads as wrong on each of them alone, so it
                # carries its heading: the reader sees whose text it is.
                text = (heading + ':\n' + body) if len(names) > 1 else body
                for name in names:
                    for t in targets:
                        page.setdefault(t, {}).setdefault(kind, {}).setdefault(name, text)
                    nodes = qualifier or fam
                    for n in nodes:
                        if name in labels_of.get(n, ()):
                            hit = True
                            matched_nodes.add(n)
                if hit:
                    n_matched += 1
                elif not any(n in dynamic for n in (qualifier or fam)):
                    misses.append((stem, heading))
        if page:
            tips[stem] = page

    with open(OUT_PATH, 'w') as f:
        json.dump(tips, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write('\n')

    documented = set(covered)
    print(f'wrote {os.path.relpath(OUT_PATH)}: {len(tips)} help pages')
    print(f'port entries read           : {n_entries}')
    print(f'  matched a declared port   : {n_matched}')
    print(f'  matched nothing           : {len(misses)}'
          f'  (entries on pages with dynamic ports not counted)')
    print(f'nodes with at least one tip : {len(matched_nodes)} of {len(documented)} documented')
    if show_misses:
        print('\nheadings that match no port (stem: heading):')
        for stem, heading in misses:
            print(f'   {stem}: {heading}')
        print('\ndocumented nodes with no tooltip:')
        for n in sorted(documented - matched_nodes):
            print('   ', n)


if __name__ == '__main__':
    main()
