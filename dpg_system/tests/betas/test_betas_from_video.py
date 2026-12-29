"""Shape fitting and the video_to_betas node, without a video or the app.

    python dpg_system/tests/betas/test_betas_from_video.py
"""
import os
import sys
import threading
import types

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from dpg_system import betas_from_video as bfv
from dpg_system.node import Node
from dpg_system.video_to_betas_node import VideoToBetasNode

SHAPES = [np.zeros(10), np.array([0.19, 0.64, 0.74, 1.47, -0.25, 0, -0.06, 0.37, 0.15, -0.08]),
          np.array([-0.6, -0.1, 0.8, 1.1, 0.4, 0.2, 0.2, -0.5, -0.5, 0.2])]


def test_fit():
    for gender in ('male', 'female', 'neutral'):
        for b in SHAPES:
            r = bfv.fit_smplh(b, gender)
            assert abs(r['height'] - r['video_height']) < 0.01, r
            assert r['error'] < 0.007, r
            for h, w in ((1.82, 0), (0, 70), (1.70, 62), (1.85, 95)):
                r = bfv.fit_smplh(b, gender, h, w)
                assert not h or abs(r['height'] - h) < 1e-4, (gender, h, w, r)
                assert not w or abs(r['weight'] - w) < 1e-2, (gender, h, w, r)


def test_neutral_is_neutral():
    from dpg_system.smplh_models import smplh_gender_tag
    from dpg_system.smpl_processor import SMPLProcessor
    from dpg_system.smpl_utilities.solve_betas_for_weight import load_smpl_model
    package = os.path.dirname(bfv.__file__)
    assert [smplh_gender_tag(g) for g in ('male', 'Female', 'neutral', 'x')] == ['MALE', 'FEMALE', 'NEUTRAL', 'NEUTRAL']
    assert smplh_gender_tag('neutral', '/nowhere') == 'MALE'
    # neutral SMPL-H reads SMPL's neutral betas as they are
    assert np.allclose(bfv.fit_smplh(SHAPES[1], 'neutral')['betas'], SHAPES[1], atol=1e-4)
    assert np.allclose(bfv.smplh_space('neutral').surface(SHAPES[1]), bfv.neutral_space().surface(SHAPES[1]), atol=1e-6)
    leg = {g: SMPLProcessor(framerate=60.0, betas=SHAPES[1], gender=g, model_path=package).limb_data['lengths']['upper_leg']
           for g in ('male', 'female', 'neutral')}
    assert len({round(v, 4) for v in leg.values()}) == 3, leg
    assert np.allclose(load_smpl_model('neutral', package).v_template.numpy(), bfv.smplh_space('neutral').template, atol=1e-6)


def test_solve_for_weight():
    from dpg_system.smpl_utilities.solve_betas_for_weight import MAJOR_BONES, load_smpl_model, solve
    def bones(space, b):
        j = space.joint_template + space.joint_directions @ b
        return np.array([np.linalg.norm(j[c] - j[p]) for p, c in MAJOR_BONES])
    for gender in ('male', 'female', 'neutral'):
        space, model = bfv.smplh_space(gender), load_smpl_model(gender, os.path.dirname(bfv.__file__))
        for b in SHAPES[1:]:
            # without the height it is the same answer as the beta_1 solver
            old = solve(b, b[1] - 1.0, model, verbose=False)
            new = bfv.refit_bones(space, b, b[1] - 1.0)
            assert np.abs(bones(space, new) - old[2]).max() < 5e-4, (old[0], new)
            start = bfv.body_weight(space.surface(b), space.faces)
            for share in (0.85, 1.0, 1.25):
                x = bfv.solve_for_weight(space, b, start * share)
                s = space.surface(x)
                assert abs(bfv.body_weight(s, space.faces) - start * share) < 1e-2
                assert abs(bfv.body_height(s) - bfv.body_height(space.surface(b))) < 1e-4
                assert np.abs(bones(space, x) - bones(space, b)).max() < 0.02
                assert (x[1] < b[1]) == (share > 1) or share == 1.0
            assert np.allclose(bfv.solve_for_weight(space, b, start), b, atol=1e-3)
        try:
            bfv.solve_for_weight(space, SHAPES[1], 900.0)
            assert False, 'accepted 900 kg'
        except ValueError:
            pass


def test_exact_mass():
    from dpg_system.smpl_processor import SMPLProcessor, SMPLProcessingOptions
    package = os.path.dirname(bfv.__file__)
    for b in SHAPES + [np.array([-2.0, 3.0] + [0.0] * 8)]:
        for kg in (55.0, 80.0):
            p = SMPLProcessor(framerate=60.0, betas=b, gender='male', total_mass_kg=kg, model_path=package, exact_mass=True)
            for _ in range(3):
                p.process_frame(np.zeros((1, 24, 3)), np.zeros((1, 3)), SMPLProcessingOptions(dt=1 / 60))
            assert abs(p._seg_mass.sum() - kg) < 1e-6 and abs(p._grav_seg_masses.sum() - kg) < 1e-6
            assert abs(float(p.current_total_mass[0]) - kg) < 1e-6
    # off by default (AMASS builds): lighter, but not changed by the betas
    for b in SHAPES + [np.array([-2.0, 3.0] + [0.0] * 8), np.array([2.0, -3.0] + [0.0] * 8)]:
        p = SMPLProcessor(framerate=60.0, betas=b, total_mass_kg=70.0, model_path=package)
        assert abs(p._seg_mass.sum() - 55.62) < 0.01


def test_resist_and_ragdoll_mass():
    from dpg_system import smpl_ragdoll, smpl_resist
    class Prop:
        value = 75.0
        def __call__(self): return self.value
        def set(self, v): self.value = v
    class Config:
        fresh_input = True
        def __call__(self): return {'betas': np.array([-1.0, -1.5] + [0.0] * 8), 'gender': 'male', 'total_mass': 91.0}
    for cls in (smpl_resist.SMPLResistNode, smpl_ragdoll.SMPLRagdollNode):
        node = cls.__new__(cls)
        node.framerate, node.gender, node.betas, node.processor = 60.0, 'neutral', np.zeros(10), None
        node.total_mass_prop, node.config_input = Prop(), Config()
        if cls is smpl_ragdoll.SMPLRagdollNode:
            node._ensure_processor = lambda rebuild=False: setattr(
                node, 'processor', smpl_ragdoll.SMPLProcessor(**node._processor_kwargs()))
        node._handle_config()
        assert node.total_mass_prop() == 91.0
        assert abs(node.processor._seg_mass.sum() - 91.0) < 1e-6, (cls, node.processor._seg_mass.sum())


def test_exact_mass_leaves_contact_alone():
    from dpg_system.smpl_processor import SMPLProcessor, SMPLProcessingOptions
    package = os.path.dirname(bfv.__file__)
    runs = []
    for exact in (False, True):
        p = SMPLProcessor(framerate=60.0, betas=SHAPES[-1], gender='male', total_mass_kg=70.0,
                          model_path=package, exact_mass=exact)
        loads, coms, torques = [], [], []
        for i in range(60):
            a = 0.4 * np.sin(i / 8.0)
            pose = np.zeros((1, 24, 3))
            pose[0, 1, 0], pose[0, 2, 0], pose[0, 16, 2] = a, -a, a
            options = SMPLProcessingOptions(dt=1 / 60, floor_enable=True, contact_method='logodds_valved')
            r = p.process_frame(pose, np.array([[0.0, 0.95, 0.0]]), options)
            loads.append(p.contact_mass[0].copy())
            coms.append(np.array(p.current_com[0]))
            torques.append(r['torques_grav_vec'][0].copy())
        runs.append([np.array(x) for x in (loads, coms, torques)])
    assert runs[0][0].sum() > 0, 'no contact in the test motion'
    assert np.abs(runs[0][0] - runs[1][0]).max() < 1e-9
    assert np.abs(runs[0][1] - runs[1][1]).max() < 1e-9
    assert np.abs(runs[0][2] - runs[1][2]).max() > 0.1


def test_volume():
    space = bfv.neutral_space()
    s = space.surface(SHAPES[1])
    assert abs(bfv.body_volume(s + 5.0, space.faces) - bfv.body_volume(s, space.faces)) < 1e-6, 'mesh not closed'


def test_pick_person():
    a, b = [100, 100, 300, 900], [500, 200, 700, 900]
    pick = lambda boxes, which='tallest': bfv.pick_person(np.array(boxes, float).reshape(-1, 4), 1920, 1080, which)
    assert pick([]) is None
    assert list(pick([a, b])) == a and list(pick([b, a], 'rightmost')) == b
    assert pick([a, [250, 500, 450, 900]]) is None, 'overlapped'
    assert pick([[0, 100, 200, 900]]) is None, 'cut off by the frame'
    assert pick([[100, 100, 150, 200]]) is None, 'too small'


class Port:
    def __init__(self, v=None): self.v, self.sent = v, []
    def __call__(self): return self.v
    def set(self, v): self.v = v
    def send(self, v): self.sent.append(v)


def stub_node():
    n = VideoToBetasNode.__new__(VideoToBetasNode)
    n.samples = n.kept = n._job = None
    for k, v in dict(path_input='x.mov', gender_prop='male', height_input=0.0, weight_input=0.0, status_label='',
                     person_option='tallest', samples_option=3, start_option=0.0, end_option=0.0,
                     folder_option='', config_output=None, betas_output=None, info_output=None,
                     frames_output=None).items():
        setattr(n, k, Port(v))
    return n


def test_node():
    calls, ready = [], threading.Event()
    Node.app = types.SimpleNamespace(queue_main_thread_call=lambda f, *a: (calls.append((f, a)), ready.set()))
    drain = lambda: [f(*a) for f, a in [calls.pop(0) for _ in range(len(calls))]]
    real = bfv.estimate_betas
    try:
        fake = {'betas': np.array([SHAPES[1]] * 3 + [SHAPES[1] + 3]), 'crops': np.zeros((4, 224, 224, 3), np.uint8),
                'times': np.arange(4.0), 'looked': 4}
        bfv.estimate_betas = lambda path, **k: fake
        n = stub_node(); n.run(); assert ready.wait(5); drain()
        first = n.config_output.sent[-1]
        assert first['gender'] == 'male' and first['betas'].shape == (10,) and 'total_mass' not in first
        n.drop_message('drop', [3]); assert n.info_output.sent[-1]['frames'] == 3
        n.drop_message('drop', [0, 1, 2]); assert n.kept.sum() == 3 and 'cannot' in n.status_label()
        n.height_input.set(180.0); n.weight_input.set(80.0); n.fit_changed()
        assert abs(n.info_output.sent[-1]['height_cm'] - 180) < 0.01 and n.config_output.sent[-1]['total_mass'] == 80
        assert n.frames_output.sent[-1].shape == (112, 896, 3)

        # a failure is reported, and the node can run again
        def fail(path, **k): raise ValueError('nobody')
        bfv.estimate_betas = fail
        ready.clear(); n.run(); assert ready.wait(5); drain()
        assert n.status_label() == 'error: nobody' and n._job is None

        # deleted while running: the late result must not reach a dead node
        bfv.estimate_betas = lambda path, **k: fake
        sent = len(n.config_output.sent)
        ready.clear(); n.run(); n.custom_cleanup(); assert ready.wait(5); drain()
        assert len(n.config_output.sent) == sent
    finally:
        bfv.estimate_betas = real


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok  ', name)
