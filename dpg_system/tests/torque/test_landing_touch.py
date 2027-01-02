"""The test version smpl_torque_landing: which parts of the body may carry (check_touch).
Run: python tests/torque/test_landing_touch.py   (or pytest)"""
import copy
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_steady_torque as base
from dpg_system.contact_support import LEFT_FOOT, RIGHT_FOOT, SupportBalanceOptions
from dpg_system.contact_support import SupportBalanceEstimator
from dpg_system import smpl_torque_landing as landing
from dpg_system.smpl_torque_landing import G, GROUP_NAMES, TEACH, FootTilt, LandingPush, LandingSMPLProcessor, \
    LandingSupportEstimator, feet_low, height_doubt, nearness, needed, rising


def body(left, right, rest):
    """joint positions with the two feet and everything else at these heights"""
    pos = np.zeros((30, 3))
    pos[:, 1] = rest
    pos[list(LEFT_FOOT), 1], pos[list(RIGHT_FOOT), 1] = left, right
    return pos


def test_which_foot_can_hold_the_body():
    skin = np.zeros(30)
    low = lambda *h: feet_low(body(*h), skin)
    assert (low(0, 0, .3) == 1).all()                            # standing: exactly as before
    assert low(0, .1, .3)[0] == 1 and low(0, .1, .3)[1] > .99    # a step
    assert (low(.15, .15, 0) > .9).all()                         # a bridge whose feet are captured too high
    assert (low(.5, .6, 0) < .02).all()                          # a chest stand
    teach = lambda *h: feet_low(body(*h), skin, TEACH, each_other=False)
    assert (teach(0, .2, .3) == 1).all()                         # nothing but feet near the floor: exactly as before
    assert (teach(.05, .05, 0) > .95).all()
    assert (teach(.18, .2, 0) < .05).all()                       # feet coming down beside the head teach no height
    moved = body(.3, .2, .1)
    assert np.allclose(feet_low(moved, skin), feet_low(moved + [0, .4, 0], skin))   # tracker height does not matter
    steps = [low(h, h, 0)[0] for h in np.arange(0, .6, .005)]
    assert -np.diff(steps).min() < .05 and np.diff(steps).max() <= 0                # and it is gradual


def shared(evidence, stories, hand_at=.3, hand_height=.09):
    """a foot and a hand so far above it, the body balanced at hand_at of the way from foot to hand"""
    est = LandingSupportEstimator.__new__(LandingSupportEstimator)
    side, near, sb = np.array([0, -1]), np.ones(2), SupportBalanceOptions()
    near[1] = np.exp(-(hand_height / sb.height_scale) ** 2)
    ev = np.array([1.0, evidence])
    weight = (ev + sb.evidence_floor) * near + 1e-4
    x = np.array([0.0, .6]) - .6 * hand_at
    A = np.vstack([np.full(2, 30.0), x / sb.balance_scale, np.zeros(2), np.zeros((2, 2))])
    b = np.zeros(5)
    b[0] = 30.0
    return est._share_by_story(np.array(stories, float), A, b, side, weight, near, ev, sb)


def test_a_hand_carries_as_far_as_it_touches():
    down = [0, 1, 0, 0, 0]
    got = [shared(e, down)[1] for e in (0, .05, .1, .2, .4, .7, 1)]
    assert got[2] < .05 and (np.diff(got) >= 0).all(), got       # 9 cm up: next to nothing
    assert shared(1, down, hand_height=0)[1] > .2                # a real hand carries
    assert shared(1, down, hand_height=0).sum() > .99            # and nothing is lost
    assert shared(0, down, hand_at=0)[0] > .97                   # not touching: all of it on the foot


def test_a_lowest_hand_that_is_needed_carries_even_if_not_seen():
    down = [0, 1, 0, 0, 0]
    needed, spare = (shared(.05, down, hand_at=a, hand_height=0) for a in (.8, 0))
    assert needed[1] > .3 and needed.sum() > .95, needed         # a bridge
    assert spare[1] < .05, spare                                 # a hand resting low beside a balanced body


def test_off_is_the_old_version_and_standing_is_unchanged():
    pose, trans = base.movement(100, 2)
    o = base.options(100, 'standard')

    def play(touch):
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        p.check_touch, p.real_shoulders = touch, False           # the shoulders have their own test
        p.foot_width = False                                     # so has the width of the feet
        p.foot_ends = False                                      # and so has the tilt of the feet: here one is tilted 14 deg
        return base.play(p, pose, trans, o), p

    off, p = play(False)
    assert type(p._shared_body).__name__ == 'SharedBodyModel'
    on, p = play(True)
    assert type(p._shared_body).__name__ == 'TouchSharedBody'
    assert np.abs(on - off).max() < 1.0, np.abs(on - off).max()  # Nm


def test_the_floor_stays_where_it_is():
    pose, trans = base.movement(100, 2)
    trans[:, 1] += np.linspace(0, .3, len(trans))                # the body drifts upwards
    for height in (0.0, .1):
        o = base.options(100, 'standard', floor_height=height)
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        for i in range(0, len(pose), 20):
            base.play(p, pose, trans, o, start=i, n=1)
            assert p._inferred_floor_height == height


def test_contacts_are_drawn_on_the_incoming_body():
    pose, trans = base.movement(100, 1)
    places = []
    for lift in (0., .2):                                        # the drawing follows the body, whatever the floor is
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        base.play(p, pose, trans + [0, lift, 0], base.options(100, 'standard'))
        places.append(p.contact_places)
        joints = p._shared_body.raw.H[-1][[*range(26), 22, 23, 28, 29]]
        assert places[-1].shape == (30, 3) and np.abs(places[-1][:, [0, 2]] - joints[:, [0, 2]]).max() < .06
        assert (places[-1][:, 1] < joints[:, 1] + .06).all()     # the drawn arms sit a few cm off the torque ones
    assert np.allclose(places[1] - places[0], [0, .2, 0], atol=.005)
    p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
    base.play(p, pose, trans, base.options(100, 'standard', contact_method='logodds'), n=5)
    assert p.contact_places is None                              # other methods draw as before


def test_the_shoulders_are_where_the_body_has_them():
    still = np.zeros((1, 72)), np.zeros((1, 3))
    where = {}
    for name, method, on in (('real', 'shared_body', True), ('off', 'shared_body', False), ('other', 'logodds', True)):
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        p.real_shoulders = on
        base.play(p, *still, base.options(100, 'standard', contact_method=method), n=1)
        where[name] = np.array(p.last_world_pos).reshape(-1, 3)
        body = np.cumsum(p.limb_data['offsets'][[3, 6, 9, 13, 16, 18, 20]], axis=0)
        arm = where[name][[13, 16, 18, 20]] - where[name][0]
        assert np.allclose(arm, body[3:], atol=1e-6) == (name == 'real')
    spine = [0, 3, 6, 9, 12, 15]                                 # the spine keeps its curve
    assert np.allclose(where['real'][spine], where['off'][spine]) and np.allclose(where['off'], where['other'])


def test_heights_are_trusted_as_far_as_the_pose_allows():
    foot, hand = GROUP_NAMES.index('LF'), GROUP_NAMES.index('LH')
    p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
    base.play(p, np.zeros((1, 72)), np.zeros((1, 3)), base.options(100, 'standard'), n=1)
    pos = np.array(p.last_world_pos).reshape(-1, 3)
    level = pos[:, [0, 2, 1]]                                    # the same body lying down
    up, down = height_doubt(pos), height_doubt(level)
    assert np.allclose(up, up.T) and np.allclose(np.diag(up), 0)
    assert up[foot, GROUP_NAMES.index('RF')] < .03 and down[foot, hand] > .06
    turned = height_doubt(pos @ np.array([[.6, 0, .8], [0, 1, 0], [-.8, 0, .6]]) + [1, 2, 3])
    assert np.allclose(turned, up)                               # facing and place in the room do not matter
    height, group = np.array([.14, .20, 0, .02]), np.array([0, 0, 1, 1])
    sure, unsure = (nearness(height, group, np.array([[0, d], [d, 0]]), .08) for d in (0., .06))
    assert np.allclose(sure, np.exp(-(height / .08) ** 2))       # certain heights: exactly as before
    assert unsure[0] > 4 * sure[0] and np.allclose(unsure[2:], sure[2:], rtol=.02) and unsure[1] < unsure[0]


def lying(face_down, trunk, frames=60):
    """load on each point, kg, of a body lying flat"""
    p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
    p.trunk_contacts = trunk
    pose, trans = np.zeros((frames, 72)), np.zeros((frames, 3))
    pose[:, 0] = np.pi / 2 if face_down else -np.pi / 2
    trans[:, 1] = .12
    base.play(p, pose, trans, base.options(100, 'standard', enable_body_contacts=True, tracker_place='belt'))
    return np.ravel(p._stability_computed_pressure)[:30], p


def test_chest_and_shoulders_carry_when_lying_on_them():
    trunk = [9, 16, 17]
    with_it, p = lying(True, True)
    without, _ = lying(True, False)
    assert without[trunk].sum() == 0 and with_it[trunk].sum() > 5, (without[trunk], with_it[trunk])
    assert abs(with_it.sum() - without.sum()) < 5                # shared out differently, not added
    depth = {j: -(skin @ turn[1]).min() for j, turn, skin in p._trunk()}
    assert .07 < depth[9] < .16 and .04 < depth[16] < .12, depth


def test_chest_and_shoulders_change_nothing_on_the_feet():
    pose, trans = base.movement(100, 2)
    got = []
    for trunk in (True, False):
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        p.trunk_contacts = trunk
        got.append(base.play(p, pose, trans, base.options(100, 'standard', enable_body_contacts=True)))
    assert np.abs(got[0] - got[1]).max() < 1e-3                  # Nm; the solver rounds differently


def test_only_this_version_has_them():
    from dpg_system.contact_logodds import ALL_GROUPS, LogOddsContactOptions, get_active_groups
    assert get_active_groups(LogOddsContactOptions(enable_body_contacts=True)) is ALL_GROUPS
    assert not {9, 16, 17} & {j for g in ALL_GROUPS.values() for j in g}


def one_foot(up, ahead=.5, heel=True):
    """(ball, heel) shares of a foot with that belief of one end being up, balanced so far from heel to ball"""
    est = LandingSupportEstimator.__new__(LandingSupportEstimator)
    est.foot_ends, est._lifted = True, [(up, heel)]
    side, near, sb = np.array([0, 0]), np.ones(2), SupportBalanceOptions()
    x = np.array([.16, 0]) - .16 * ahead
    A = np.vstack([np.full(2, 30.0), x / sb.balance_scale, np.zeros(2), np.zeros((2, 2))])
    b = np.zeros(5)
    b[0] = 30.0
    return est._share_by_story(np.array([0, 1., 0, 0, 0]), A, b, side, near + 1e-4, near, np.ones(2), sb)


def test_a_raised_end_carries_nothing():
    assert one_foot(1.0)[1] < .01 and one_foot(1.0, .1)[1] < .01 and one_foot(1.0, heel=False)[0] < .01
    assert np.allclose([one_foot(u).sum() for u in (0, .5, 1)], 1)     # the other end takes it
    assert np.isclose(one_foot(.5)[1], one_foot(0)[1] / 2, atol=.01)
    assert one_foot(0, .9)[0] > .6 > .4 > one_foot(0, .1)[0]           # flat: balance decides


def tilt(gaps, down=1.0, dt=.01, foot=None):
    foot = foot or FootTilt()
    return np.array([foot.step(g, down, dt)[0] for g in gaps]), foot


def test_a_lift_is_a_shift_that_lasts():
    r = np.random.default_rng(0)
    for askew in (0, .012, -.015):                               # wherever the sensor sits
        stood, foot = tilt(askew + r.normal(size=500) * .003)    # a shaking but flat foot
        assert stood[50:].max() < .05 and abs(foot.flat - askew) < .003
        one = askew + np.r_[np.zeros(20), .06, np.zeros(20)]
        assert tilt(one, foot=copy.deepcopy(foot))[0].max() < .1                   # one wild frame
        up = tilt(np.full(100, askew + .05), foot=copy.deepcopy(foot))[0]
        assert 2 <= np.argmax(up > .5) <= 5 and up[-1] > .98                       # a clear lift: 3-5 frames
        small = tilt(np.full(100, askew + .025), foot=copy.deepcopy(foot))[0]
        assert np.argmax(small > .5) >= np.argmax(up > .5) and small[-1] > .9      # a small one: later
    raised, foot = tilt(np.r_[np.zeros(300), np.full(6000, .06)])                  # a minute on the toes
    assert raised[-1] > .98 and abs(foot.flat) < .005                              # does not become the new flat
    back = tilt(np.zeros(50), foot=foot)[0]
    assert np.argmax(back < .5) <= 6
    slow, fast = (tilt(np.r_[np.zeros(3 * f), np.full(f, .05)], dt=1 / f)[0] for f in (50, 200))
    assert abs(np.argmax(slow > .5) / 50 - np.argmax(fast > .5) / 200) < .021      # frame rate


def two_feet(u, high=0.0, width=True, gap=.35, story=3, ahead=.08):
    """loads of (left ball, heel, right ball, heel), balanced u of the way from left to right; left foot so much higher"""
    est, sb = LandingSupportEstimator.__new__(LandingSupportEstimator), SupportBalanceOptions()
    side, near = np.array([0, 0, 1, 1]), np.exp(-(np.array([high, high, 0, 0]) / sb.height_scale) ** 2)
    pos = np.zeros((30, 3))
    pos[[11, 29], 0], pos[[10, 11], 2] = gap, .16
    if width:
        est._soles(pos, sb.balance_scale)
    x = (pos[[10, 28, 11, 29]][:, [0, 2]] - [u * gap, ahead]).T / sb.balance_scale
    A, b = np.vstack([np.full(4, 30.0), x, np.zeros((4, 4))]), np.zeros(7)
    b[0] = 30.0
    return est._share_by_story(np.eye(5)[story], A, b, side, near + 1e-4, near, np.ones(4), sb)


def test_a_foot_that_is_not_needed_carries_little():
    right = lambda *a, **k: two_feet(*a, **k)[2:].sum()
    got = np.array([right(u) for u in np.linspace(0, 1, 41)])
    assert (np.diff(got) > -1e-6).all() and np.diff(got).max() < .06     # gradual
    assert np.allclose(got + got[::-1], 1, atol=.01) and abs(got[20] - .5) < .01   # an even stance stays even
    assert right(.1) < .08 < right(.1, width=False)              # 3.5 cm off the left foot's middle, still on its sole
    assert right(.2) < .75 * right(.2, width=False)
    assert right(.8) > .8 and right(1) > .98                     # and one that is needed carries
    assert two_feet(.5, .05)[:2].sum() < .47                     # less on the higher one
    assert np.allclose(two_feet(.5), .25, atol=.01)              # heel and ball as before
    assert right(.1, ahead=.19) < .05                            # leaning onto the toes needs no second foot
    assert two_feet(.3, story=1)[2:].sum() < 1e-6                # one foot down: nothing on the other


def test_two_feet_that_carry_follow_the_balance_point():
    sb = SupportBalanceOptions()

    def right(u, gap, ahead=0.0, high=0.0, carried=(1.0, 1.0), middle=True):
        """load on the right foot, balanced u of the way from the left foot to it; the right foot so far ahead, so much higher"""
        est = LandingSupportEstimator.__new__(LandingSupportEstimator)
        pos = np.zeros((30, 3))
        pos[[11, 29], 0], pos[[10, 11], 2] = gap, .16
        pos[[11, 29], 2] += ahead
        est._soles(pos, sb.balance_scale)
        est._carried, est.middle_split = list(carried), middle
        at = np.array([u * gap, .105 + u * ahead])               # the sole goes on 5 cm in front of the ball
        x = (pos[[10, 28, 11, 29]][:, [0, 2]] - at).T / sb.balance_scale
        A, b = np.vstack([np.full(4, 30.0), x, np.zeros((4, 4))]), np.zeros(7)
        b[0] = 30.0
        near = np.exp(-(np.array([0, 0, high, high]) / sb.height_scale) ** 2)
        return est._share_by_story(np.eye(5)[3], A, b, np.array([0, 0, 1, 1]), near + 1e-4, near, np.ones(4), sb)[2:].sum()

    for gap in (.12, .18, .3, .6):                               # however close together they are
        for ahead in (0.0, .2):
            got = [right(u, gap, ahead) for u in np.linspace(0, 1, 11)]
            assert np.allclose(got, np.linspace(0, 1, 11), atol=.03), (gap, ahead, got)
    assert right(.4, .18, middle=False) < .35                    # by need alone a lean is made too much of
    assert right(.5, .3, high=.05) < .47                         # still less on a higher foot
    need = right(.3, .3, middle=False)
    assert abs(right(.3, .3, carried=(1.0, 0.0)) - need) < 1e-9  # a foot that has not carried: by need
    steps = np.diff([right(.3, .3, carried=(1.0, c)) for c in np.linspace(0, 1, 21)])
    assert steps.min() >= -1e-9 and steps.max() < .02            # and gradual between the two


def test_a_foot_carries_once_the_balance_point_goes_there():
    est, sb = LandingSupportEstimator.__new__(LandingSupportEstimator), SupportBalanceOptions()
    side, near = np.array([0, 0, 1, 1]), np.ones(4)
    pos = np.zeros((30, 3))
    pos[[11, 29], 0], pos[[10, 11], 2] = .35, .16
    est._soles(pos, sb.balance_scale)
    est._dt, est._carried, est._seen = .01, [1.0, 1.0], [3.0, 3.0]

    def right(at, calm=1.0, story=3, frames=30, middle=True):
        """load on the right foot with the balance point so far (m) from the left foot"""
        est._calm, est.middle_split = calm, middle
        x = (pos[[10, 28, 11, 29]][:, [0, 2]] - [at, .08]).T / sb.balance_scale
        A, b = np.vstack([np.full(4, 30.0), x, np.zeros((4, 4))]), np.zeros(7)
        b[0] = 30.0
        for _ in range(frames):
            got = est._share_by_story(np.eye(5)[story], A, b, side, near + 1e-4, near, np.ones(4), sb)
        return got[2:].sum()

    carried = right(.07)                                         # both down from the start: as without this
    est._calm = 0.0
    assert abs(carried - right(.07, calm=0.0)) < .005
    right(.0, story=1)                                           # the right foot lifts
    hover = right(.07, frames=300)                               # and comes near; the point 2.5 cm off the left sole
    assert hover < .4 * carried and hover < .04
    need = right(.07, calm=0.0, middle=False)
    assert right(.07, calm=.1) > .8 * need                       # moving fast: not judged by the balance point
    steps = np.diff([right(at, frames=5) for at in np.linspace(.07, .30, 47)])
    assert steps.min() > -.01 and steps.max() < .09              # the transfer itself is gradual
    assert abs(right(.07) - carried) < .01                       # it has carried: it does not lose it by standing still


def test_a_strike_that_bounces_off_is_no_landing():
    t = np.arange(4) * .01

    def up(heel, ball):
        """the right foot's ends going up at these speeds (m/s)"""
        H = np.zeros((12, 30, 3))
        H[-4:, 29, 1], H[-4:, 11, 1] = heel * t, ball * t
        return rising(H, .05)[1]

    assert up(0, 0) == 0 and up(-.5, -.5) == 0                   # still, or coming down
    assert up(.3, 0) == 0                                        # only the heel lifts: that is no rebound
    assert up(.02, .02) < .1 and up(.2, .2) > .99                # within the error of a leg, and well beyond it
    H = np.zeros((12, 30, 3))
    H[:, 29], H[:, 11] = [1, 0, 0], [1, 0, 0]
    H[:, :, 2] += np.linspace(0, .6, 12)[:, None]                # a slide, however fast
    assert (rising(H, .05) == 0).all()

    pos = np.zeros((30, 3))
    pos[[11, 29], 0] = .3
    need = lambda x, acc=(0, 0, 0): needed(pos, np.array([x, 1.0, 0]), np.array(acc, float))
    assert np.allclose(need(.04), [1, 0]) and np.allclose(need(.26), [0, 1])   # over the sole of one foot
    assert np.allclose(need(.15), .5) and np.allclose(need(.15, (.15 * G, 0, 0)), [1, 0])
    for apart in (0.0, .05):                                     # feet on each other: still a number
        pos[[11, 29], 0] = apart
        assert np.isfinite(need(.1)).all()


def test_a_tap_counts_though_balance_does_not_need_it():
    est, sb = LandingSupportEstimator.__new__(LandingSupportEstimator), SupportBalanceOptions()
    side, near = np.array([0, 0, 1, 1]), np.ones(4)
    pos = np.zeros((30, 3))
    pos[[11, 29], 0], pos[[10, 11], 2] = .35, .16
    est._soles(pos, sb.balance_scale)
    x = (pos[[10, 28, 11, 29]][:, [0, 2]] - [.06, .08]).T / sb.balance_scale
    A, b = np.vstack([np.full(4, 30.0), x, np.zeros((4, 4))]), np.zeros(7)
    b[0] = 30.0
    load = lambda: est._share_by_story(np.eye(5)[3], A, b, side, near + 1e-4, near, np.ones(4), sb)
    plain = SupportBalanceEstimator._share_by_story(np.eye(5)[3], A, b, side, near + 1e-4, near, np.ones(4), sb)

    def come_down(speed, stop):
        """the right foot comes down at speed (m/s) and stops within so many frames"""
        est._hit, est._ends_were, est._fall = (0.0, 0.0), None, np.zeros(4)
        p, most = pos.copy(), 0.0
        p[[11, 29], 1] = .1
        for v in [speed] * 8 + list(np.linspace(speed, 0, stop + 1))[1:] + [0.0] * 3:
            p[[11, 29], 1] -= v * .01
            est._strikes(p, .01)
            most = max(most, load()[2:].sum())
        return most

    still = load()[2:].sum()
    tap, hover = come_down(.8, 2), come_down(.05, 20)
    assert still < .5 * plain[2:].sum() and hover < still + .001 # put down slowly: nothing more than standing there
    assert tap > .12 and tap <= plain[2:].sum() + 1e-6           # stopped by the floor: a contact, not more than before
    est._strikes(pos, .01)
    for _ in range(40):
        est._strikes(pos, .01)
    assert abs(load()[2:].sum() - still) < .005                  # and it dies away



def glide(sliding, leap=False):
    """standing, then gliding at 2.5 m/s in the same pose, and if asked thrown up from there: load over body weight"""
    p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
    p.sliding = sliding
    pose, trans = np.zeros((170, 24, 3)), np.zeros((170, 3))
    pose[:, 16, 2], pose[:, 17, 2] = -1.0, 1.0
    t = np.arange(170) * .01
    trans[:, 0] = 2.5 * .01 * np.cumsum(np.clip((t - .5) / .15, 0, 1))
    trans[:, 1] = .95
    if leap:
        air = np.clip(t - 1.1, 0, None)
        trans[:, 1] += np.maximum(2.5 * air - 4.905 * air ** 2, 0)
    o, load = base.options(100, 'standard'), []
    for i in range(170):
        base.play(p, pose, trans, o, i, 1)
        load.append(np.ravel(p.contact_mass).sum() / 75.)
    return np.array(load)


def test_a_foot_carries_while_it_slides_but_not_in_the_air():
    on, off, leap = glide(True), glide(False), glide(True, leap=True)
    assert np.abs(on[30:50] - off[30:50]).max() < .01            # standing: the same
    assert on[90:160].mean() > .9, on[90:160].mean()             # sliding: held up
    assert off[90:160].mean() < .5, off[90:160].mean()           # and it was not
    assert leap[125:150].mean() < .1, leap[125:150].mean()       # in the air nothing holds the body



def passing(rise, push):
    """0..1, a right foot moving up at so many m/s while the body shows so many body weights: may it carry as it moves"""
    est = LandingSupportEstimator.__new__(LandingSupportEstimator)
    H = np.zeros((4, 30, 3))
    est.shared = SimpleNamespace(fixed=SimpleNamespace(H=H), second=SimpleNamespace(acc=np.array([0.0, (push - 1) * 9.81, 0.0])))
    for i in range(30):
        H[:, [11, 29], 1] = rise * .01 * (i + np.arange(4))[:, None]
        est._passing(.01)
    return est._runs


def test_a_foot_that_swings_past_the_floor_does_not_carry():
    assert np.allclose(passing(0, 0), 1)                         # level: it may slide
    assert passing(.25, 0)[1] > .9                               # as level as real slides are
    assert passing(1, 0)[1] < .1 and passing(-1, 0)[1] < .1      # on its way up or down, and the body falls
    assert passing(1, 0)[0] == 1                                 # the other foot does not mind
    assert passing(-1, 1)[1] > .99                               # the body is held: it has landed
    assert passing(50, 0)[1] == 1                                # the tracker jumped, the foot did not


def slanted(reach, out, stories=(0, 0, 0, 0, 1)):
    """(upright, stolen) for a right foot so far to the side of a body 1 m up, going out at so many m/s, the left in the air"""
    est = LandingSupportEstimator.__new__(LandingSupportEstimator)
    est._away, est._out = None, np.zeros((2, 2))
    H = np.zeros((1, 30, 3))
    H[:, [10, 28], 1] = .6
    est.shared = SimpleNamespace(fixed=SimpleNamespace(H=H, com=np.array([0.0, 1.0, 0.0])))
    for i in range(-30, 1):
        H[:, [11, 29], 0] = reach + out * .01 * i
        got = est._slant(np.array(stories, float), .01)
    return got


def test_a_sliding_foot_takes_from_the_spring():
    assert np.allclose(slanted(0, 0), (1, 0), atol=1e-3)                    # straight down: a full spring
    assert np.allclose(slanted(1, 0), (.5, 0), atol=1e-3)                   # at 45 degrees half of it, nothing stolen
    assert abs(slanted(1, 1)[1] - .5) < .01                      # running out steals
    assert slanted(1, -1)[1] < -.45                              # coming in under the body loads it
    assert np.allclose(slanted(1, 1, (0, 0, 1, 0, 0)), (1, 0), atol=1e-3)   # a foot that stands: as before
    load = {}
    for name, way in (('spring', (1, 0)), ('slide', (.8, .4))):
        push = LandingPush()
        for i in range(60):
            last = push.step(1 - .5 * .01 * max(i - 30, 0), 1.0, .01, *way)
        load[name] = last
    assert load['slide'] < load['spring'] - .1, load             # the same sinking, less load


def test_the_floor_may_push_between_a_foot_and_a_hand():
    reach = lambda off, other, may: landing.reach(off, np.array(other, float), np.array(may, float))
    foot, hand = np.array([.6, 0.0]), np.array([[-.5, 0.0]])     # from each to the body's centre, which is between them
    assert np.allclose(reach(foot, hand, [1.0]), 0)              # held up by both: nothing makes it fall
    assert np.allclose(reach(foot, hand, [0.0]), foot)           # a hand that does not touch: as before
    assert np.allclose(reach(foot, foot + [[.3, 0]], [1.0]), foot)     # a hand further out is no help
    assert np.allclose(reach(foot, [[-.5, .2]], [1.0]), reach(foot, [[-.5, .2], [.9, .9]], [1.0, 1.0]))
    steps = np.diff([reach(foot, hand, [m])[0] for m in np.linspace(0, 1, 21)])
    assert steps.max() <= 0 and -steps.min() < .04               # gradual


def test_hands_that_push_hardly_matter_when_standing():
    pose, trans = base.movement(100, 2)
    got = []
    for push in (True, False):
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        p.hands_push = push
        got.append(base.play(p, pose, trans, base.options(100, 'standard', enable_body_contacts=True)))
        assert (p._shared_body.parts is not None) == push
    # not zero: a hand hanging still counts a little as one that may carry (open, 2027-01-02)
    assert np.abs(got[0] - got[1]).max() < .5                    # Nm, of 43
    p._shared_body.parts = np.array([22]), np.ones(1)
    p._shared_body.restart()
    assert p._shared_body.parts is None                          # a cut in the stream: what touched before is forgotten


def test_the_solver_finds_the_least():
    from scipy.optimize import nnls
    r = np.random.default_rng(0)
    for k in range(400):
        n = r.integers(2, 28)
        A = np.vstack([np.full(n, 30.0), r.normal(size=(2, n)) * 3, np.diag(.35 / np.sqrt(10 ** r.uniform(-6, 0, n)))])
        b = np.r_[30.0, np.zeros(n + 2)]
        x = landing.least_squares(A, b)
        slope = A.T @ (A @ x - b)
        assert (x >= 0).all() and slope.min() > -1e-8 and np.abs(slope * x).max() < 1e-8      # what makes it the least
        if k < 100:
            assert np.allclose(x, nnls(A, b)[0], atol=1e-7)
    twice = np.ones((3, 2))                                      # no single answer: still one of them
    assert np.allclose(twice @ landing.least_squares(twice, np.ones(3)), 1, atol=1e-6)


def held(at, move=lambda t: 0 * t, hand=None, may=1.0):
    """not_held for feet 30 cm apart, the body's centre 1 m up and so far (m) to the side, moved so; a hand so far out"""
    H, t = np.zeros((30, 3)), np.arange(-landing.PATH.shape[2] + 1, 1) * .01
    H[[11, 29], 0], H[[10, 11], 2] = .3, .16
    path = np.zeros((len(t), 3))
    path[:, 0], path[:, 1], path[:, 2] = at + move(t), 1.0, .08
    joints, far = (np.zeros(0, int), np.zeros(0)) if hand is None else (np.array([22]), np.array([may]))
    H[22] = [hand or 0, .5, .08]
    return landing.not_held(path, landing.PATH, H, path[-1], joints, far)


def test_what_the_feet_explain_needs_nothing_else():
    assert held(.15) == 0 and held(.0) == 0 and held(.33) == 0   # over the soles
    assert held(.37) < .25 and held(.8) > .99                    # a little outside, as it can read; and held up far outside
    steps = np.diff([held(x) for x in np.linspace(.3, .8, 51)])
    assert steps.min() >= 0 and steps.max() < .2                 # gradual
    falls = held(.6, lambda t: .5 * G * (.6 - .3) * t ** 2)      # as far out, but it does fall over, as it should
    assert falls < .01, falls
    assert held(.8, hand=1.2) == 0                               # a hand that is seen to touch explains it, however high it reads
    assert held(.8, hand=1.2, may=0.0) > .99
    assert held(.15, lambda t: np.where(t > -.1, 30 * (t + .1) ** 2 / 2, 0)) < .5        # only just pushed off: not believed


def test_a_part_that_is_needed_carries_whatever_its_height_reads():
    down = [0, 1, 0, 0, 0]

    def hand(must, height=.3, hand_at=.8):
        est = LandingSupportEstimator.__new__(LandingSupportEstimator)
        est.shared, est._may_slide = SimpleNamespace(fixed=SimpleNamespace(must=must)), lambda side, lowest: lowest
        side, near, sb = np.array([0, -1]), np.ones(2), SupportBalanceOptions()
        near[1] = np.exp(-(height / sb.height_scale) ** 2)
        x = np.array([0.0, .6]) - .6 * hand_at
        A, b = np.vstack([np.full(2, 30.0), x / sb.balance_scale, np.zeros(2), np.zeros((2, 2))]), np.zeros(5)
        b[0] = 30.0
        return est._share_by_story(np.array(down, float), A, b, side, (sb.evidence_floor + 1) * near + 1e-4, near,
                                   np.array([1.0, 0.0]), sb)
    assert hand(0.0)[1] < .01                                    # 30 cm up and not seen to touch: nothing
    assert hand(1.0)[1] > .6 and hand(1.0).sum() > .99           # but without it the body would fall
    assert hand(1.0, hand_at=0)[1] < .1                          # the foot is under the body: the foot has it
    got = [hand(m)[1] for m in np.linspace(0, 1, 11)]
    assert np.allclose(np.diff(got), np.diff(got)[0])            # gradual


def test_standing_needs_no_hands_and_must_carry_can_be_off():
    pose, trans = base.movement(100, 2)
    got = []
    for must in (True, False):
        p = base.quiet(LandingSMPLProcessor, framerate=100., **base.KW)
        p.must_carry = must
        got.append(base.play(p, pose, trans, base.options(100, 'standard', enable_body_contacts=True)))
        assert p._shared_body.must_carry == must
    assert np.abs(got[0] - got[1]).max() < .5                    # Nm


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok    ', name)
