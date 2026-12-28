#!/usr/bin/env python3
"""
Look at the same moment under two contact methods, side by side.

    python compare_torques.py [--port 8770] [--no-open]

Served only on this machine; nothing is saved or sent anywhere. The motion and
torques come from work/torque13, made by prototype/run13.py. The live pipeline
is not involved.
"""
import argparse
import functools
import json
import os
import pickle
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import body_mesh

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'work', 'torque13')
UNIT = .00025
SPAN, STEP = 600, 2                      # 6 s, body drawn 50 times a second
METHODS = [['sb', 'support_balance (live)'], ['new2', 'Rebuilt, steadier balance'], ['new', 'Rebuilt, first version'],
           ['sbfix', 'support_balance on the corrected body'], ['old', 'Old method (node default)']]
MOMENTS = [('s10_house', 1065, 'Subject 10, house: fast second foot'),
           ('s10_house', 2661, 'Subject 10, house: fast second foot, again'),
           ('s10_take1', 1893, 'Subject 10, footwork'),
           ('s6_take1', 1601, 'Subject 6: right-leg lift, body used to float up'),
           ('s6_take9', 1524, 'Subject 6: right-leg lift, the largest float'),
           ('s6_take11', 1589, 'Subject 6: right-leg lift, another take'),
           ('s5_take6', 1536, 'Subject 5: stamping steps'),
           ('s2_take1', 1500, 'Subject 2: picked at random')]
FEET = ([7, 10, 24, 28], [8, 11, 25, 29])


@functools.lru_cache(None)
def result(name, method):
    with open(os.path.join(DATA, f'{name}_{method}.pkl'), 'rb') as f:
        return pickle.load(f)


def span(i):
    name, mid, _ = MOMENTS[i]
    n = len(result(name, 'sb')['load'])
    a = int(np.clip(mid - SPAN // 2, 300, n - SPAN - 1))
    return name, a, a + SPAN + 1


@functools.lru_cache(None)
def numbers(i):
    name, a, b = span(i)
    out = {}
    for m, _ in METHODS:
        r = result(name, m)
        load = np.stack([r['load'][a:b, q].sum(1) for q in FEET], 1)
        turn = np.linalg.norm(r['torque'][a:b], axis=2)
        out[m] = dict(load=np.round(load, 3).tolist(), torque=np.round(turn, 1).tolist())
    return out


@functools.lru_cache(maxsize=6)
def mesh(i, fixed):
    """Heels and balls (frames, 4, 3) float32, then vertices (frames, 6890, 3) int16; floor at 0."""
    name, a, b = span(i)
    d = np.load(os.path.join(DATA, name + ('_fix' if fixed else '_raw') + '.npz'))
    v, _ = body_mesh.build(d['poses'][a:b:STEP], d['trans'][a:b:STEP], np.ravel(d['betas']), str(d['gender']))
    gender = str(d['gender'])
    marks = []
    for foot in (0, 1):
        under, zone = body_mesh.soles(gender, foot)
        marks += [v[:, under[zone == 0]].mean(1), v[:, under[zone == 1]].mean(1)]
    marks = np.stack(marks, 1)
    shift = np.array([v[:, :, 0].mean(), np.percentile(marks[:, :, 1].min(1), 25), v[:, :, 2].mean()])
    v, marks = v - shift, marks - shift
    steps = np.clip(np.round(v / UNIT), -32767, 32767).astype('<i2')
    return marks.astype('<f4').tobytes() + steps.tobytes()


def topology():
    """Triangles uint16; then for every vertex its 4 strongest joints uint8 and their weights uint8."""
    m = body_mesh.model('male')
    w = np.asarray(m['w'], float)
    w = np.c_[w[:, :22], np.zeros(len(w))]
    w[:, 20] += m['w'][:, 22:37].sum(1)
    w[:, 21] += m['w'][:, 37:52].sum(1)
    top = np.argsort(-w, 1)[:, :4]
    s = np.take_along_axis(w, top, 1)
    s = np.round(255 * s / s.sum(1, keepdims=True))
    return m['f'].astype('<u2').tobytes() + top.astype('u1').tobytes() + s.astype('u1').tobytes()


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

    def do_GET(self):
        if self.headers.get('Host', '').split(':')[0] not in ('127.0.0.1', 'localhost'):
            return self.reply(dict(error='local only'), code=403)
        raw = 'application/octet-stream'
        try:
            if self.path.split('?')[0] == '/':
                with open(os.path.join(HERE, 'compare_torques.html'), 'rb') as f:
                    return self.reply(f.read(), 'text/html; charset=utf-8')
            if self.path == '/info':
                return self.reply(dict(unit=UNIT, step=STEP, span=SPAN, methods=METHODS,
                                       fixed=['sbfix', 'new', 'new2'], moments=[m[2] for m in MOMENTS]))
            if self.path == '/topology':
                return self.reply(topology(), raw)
            part = self.path.strip('/').split('/')
            i = int(part[1])
            if not 0 <= i < len(MOMENTS):
                raise IndexError(i)
            if part[0] == 'numbers':
                return self.reply(numbers(i))
            if part[0] == 'mesh':
                return self.reply(mesh(i, part[2] == '1'), raw)
        except (ValueError, IndexError):
            pass
        self.reply(dict(error='not found'), code=404)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--no-open', action='store_true')
    o = ap.parse_args()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', o.port), Handler)
    except OSError:
        sys.exit(f'Port {o.port} is in use: this page may already be open. Otherwise try --port {o.port + 1}.')
    url = f'http://127.0.0.1:{o.port}/'
    print(f'{url}\nControl-C to stop.', flush=True)
    if not o.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
