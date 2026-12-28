#!/usr/bin/env python3
"""
Mark floor contact by eye.

    python label_contacts.py [--port 8765] [--no-open]

Opens a page in the browser, served only on this machine. Every mark is saved
at once to contact_labels.json beside this file; stop and resume at any time.

painting.json holds a first painting of each clip, shown pale until it is
accepted or corrected. Some clips are left blank on purpose: the page is told
they are blank, and never why a moment was chosen or what any method thinks.

clips.npz holds the motion. *.npz is ignored by git: keep it that way.
"""
import argparse
import functools
import json
import os
import shutil
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import body_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {'.': 'not marked',
         'c': 'carrying: holding the body up, on any part of the foot',
         't': 'touching: on the floor, but the body would carry on the same without it',
         'o': 'off the floor',
         'd': 'landing: from first contact until it has taken its share of the weight',
         'l': 'lifting: from when the weight starts to drain until it leaves the floor',
         'u': "can't tell"}
STATES = set(NAMES)
DEFINITIONS = 2          # 1: marks made before 2026-12-23, when the states were less exact
UNIT = .00025            # metres per step in the vertices sent to the page


class Store:
    def __init__(self, clips, labels, painting):
        data = np.load(clips)
        self.motion = {k: data[k] for k in ('poses', 'trans', 'betas', 'gender')}
        self.meta = json.loads(str(data['meta']))
        self.half, self.pad = int(data['half']), int(data['pad'])
        self.path = labels
        self.lock = threading.Lock()
        self.labels = {}
        if os.path.exists(labels):
            with open(labels) as f:
                self.labels = json.load(f)['labels']
            shutil.copy2(labels, labels + '.bak')
        self.paint, self.blank, self.later, self.removed = {}, set(), set(), set()
        if os.path.exists(painting):
            with open(painting) as f:
                p = json.load(f)
            self.paint, self.blank = p['clips'], set(p['blank'])
            self.later = set(p.get('later', []))
            self.removed = set(p.get('removed', []))
        self.mesh = functools.lru_cache(maxsize=6)(self.build)

    def __len__(self):
        return len(self.meta)

    def key(self, i):
        m = self.meta[i]
        return f"{m['uid']}#{m['repeat']}"

    def shown(self, i):
        m = self.labels.get(self.key(i))
        return m and dict(L=m['L'], R=m['R'], faulty=m.get('faulty', False),
                          accepted=m.get('accepted', False),
                          pale=m.get('painting_kept', False) and not m.get('accepted', False),
                          earlier=self.earlier(self.key(i)))

    def earlier(self, key):
        """Marked before the states were defined exactly, and not looked at since."""
        return key in self.labels and self.labels[key].get('definitions', 1) < DEFINITIONS

    def painted(self, i):
        k = self.key(i)
        p = self.paint.get(k)
        return dict(L=p['L'], R=p['R']) if p and k not in self.blank else None

    def order(self):
        """Least sure first, a blank one every so often, then earlier marks, then the
        clips that matter least. Removed clips are left out; the others keep their numbers."""
        kept = [i for i in range(len(self)) if self.key(i) not in self.removed]
        later = [i for i in kept if self.key(i) in self.later]
        n = [i for i in kept if i not in later]
        earlier = [i for i in n if self.earlier(self.key(i))]
        blank = [i for i in n if self.key(i) in self.blank and i not in earlier]
        rest = sorted((i for i in n if i not in earlier and i not in blank),
                      key=lambda i: -self.paint.get(self.key(i), {}).get('unsure', 9))
        out, every = [], max(1, len(rest) // (len(blank) + 1))
        for k, i in enumerate(rest):
            out.append(i)
            if k % every == every - 1 and blank:
                out.append(blank.pop(0))
        return out + blank + earlier + later

    def summary(self):
        n = range(len(self))
        return dict(count=len(self), frames=2 * self.pad + 1, half=self.half, pad=self.pad,
                    unit=UNIT, mesh=True, order=self.order(),
                    labels=[self.shown(i) for i in n], painted=[self.painted(i) for i in n])

    def build(self, i):
        """Ankles (frames, 2, 3) as float32, then vertices (frames, 6890, 3) as int16."""
        m = self.motion
        v, joints = body_mesh.build(m['poses'][i], m['trans'][i], m['betas'][i], str(m['gender'][i]))
        steps = np.clip(np.round(v / UNIT), -32767, 32767).astype('<i2')
        return joints[:, [7, 8]].astype('<f4').tobytes() + steps.tobytes()

    def topology(self):
        """Triangles as uint16, then the body part of each vertex as uint8."""
        m = body_mesh.model('male')
        return m['f'].astype('<u2').tobytes() + body_mesh.parts('male').tobytes()

    def save(self, i, mark):
        width = 2 * self.half + 1
        clean = {}
        for foot in ('L', 'R'):
            at, strip = mark[foot]['at'], mark[foot]['strip']
            if at not in STATES or len(strip) != width or set(strip) - STATES or strip[self.half] != at:
                raise ValueError('bad mark')
            clean[foot] = dict(at=at, strip=strip)
        clean['faulty'] = mark.get('faulty') is True
        clean['accepted'] = mark.get('accepted') is True
        clean['definitions'] = DEFINITIONS
        k, m = self.key(i), self.meta[i]
        p = self.painted(i)
        clean['started_from'] = 'painting' if p else 'blank'
        if p:
            clean['painting_kept'] = all(p[f] == clean[f]['strip'] for f in 'LR')
        clean.update(take=os.path.basename(m['path']), frame=m['frame'], fps=m['fps'],
                     split=m['split'], saved=time.strftime('%Y-%m-%d %H:%M:%S'))
        with self.lock:
            if self.earlier(k):
                clean['earlier'] = {f: self.labels[k][f] for f in 'LR'}
            elif 'earlier' in self.labels.get(k, {}):
                clean['earlier'] = self.labels[k]['earlier']
            self.labels[k] = clean
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(dict(states=NAMES,
                               strip='100 per second, centred on the moment',
                               labels=self.labels), f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, body, kind='application/json', code=200):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local(self):
            """Refuse other sites reaching this server through the browser."""
            host = self.headers.get('Host', '').split(':')[0]
            return host in ('127.0.0.1', 'localhost')

        def index(self, prefix):
            i = int(self.path[len(prefix):])
            if not 0 <= i < len(store):
                raise IndexError(i)
            return i

        def do_GET(self):
            if not self.local():
                return self.reply(dict(error='local only'), code=403)
            raw = 'application/octet-stream'
            try:
                if self.path == '/':
                    with open(os.path.join(HERE, 'viewer.html'), 'rb') as f:
                        return self.reply(f.read(), 'text/html; charset=utf-8')
                if self.path == '/clips':
                    return self.reply(store.summary())
                if self.path == '/topology':
                    return self.reply(store.topology(), raw)
                if self.path.startswith('/mesh/'):
                    return self.reply(store.mesh(self.index('/mesh/')), raw)
            except (ValueError, IndexError):
                pass
            self.reply(dict(error='not found'), code=404)

        def do_POST(self):
            if not self.local() or 'json' not in self.headers.get('Content-Type', ''):
                return self.reply(dict(error='refused'), code=403)
            try:
                size = int(self.headers.get('Content-Length', 0))
                if size > 10000 or not self.path.startswith('/mark/'):
                    raise ValueError('refused')
                store.save(self.index('/mark/'), json.loads(self.rfile.read(size)))
            except (ValueError, IndexError, KeyError, TypeError) as e:
                return self.reply(dict(error=str(e)), code=400)
            except OSError as e:
                return self.reply(dict(error=str(e)), code=500)
            self.reply(dict(ok=True))
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-open', action='store_true')
    ap.add_argument('--clips', default=os.path.join(HERE, 'clips.npz'))
    ap.add_argument('--labels', default=os.path.join(HERE, 'contact_labels.json'))
    ap.add_argument('--painting', default=os.path.join(HERE, 'painting.json'))
    o = ap.parse_args()
    try:
        body_mesh.model('male')
    except OSError:
        sys.exit(f'The SMPL-H body models are not in {body_mesh.MODELS}. '
                 'Set SMPLH_DIR to the folder that holds SMPLH_MALE.npz.')
    store = Store(o.clips, o.labels, o.painting)
    try:
        server = ThreadingHTTPServer(('127.0.0.1', o.port), handler(store))
    except OSError:
        sys.exit(f'Port {o.port} is in use: the viewer may already be open. '
                 f'Otherwise try --port {o.port + 1}.')
    url = f'http://127.0.0.1:{o.port}/'
    print(f'{url}\nMarks are saved to {o.labels}\nControl-C to stop.', flush=True)
    if not o.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
