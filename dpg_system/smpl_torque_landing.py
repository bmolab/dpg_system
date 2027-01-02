"""TEST VERSION: smpl_torque with two changes to contact_method 'shared_body', as its own node, smpl_torque_landing.

1. THE LANDING PUSH: how hard the floor pushes in all.
smpl_torque reads that from how the body's height curves over the last 60 ms, so it comes about 50 ms late: on
fast jumps the landing is cut down and load is left over in the air.  Here a small model of the body predicts it:

  in the air     nothing pushes, the body falls freely
  on the floor   the legs are a spring: going down makes the push grow, going up makes it shrink

and the measured height corrects the prediction.  How far each holds is the contact model's own belief that something
is on the floor; there are no thresholds.  Who carries the load is worked out as before.  Past frames only.
Made for torque_method 'standard'; 'steady' has its own push, which would replace this one.
How it was made and measured: logodds_evaluator/PIPELINE_INVESTIGATION_NOTES.md, 2026-12-30, landing push.

2. TOUCH (check_touch = False on the processor turns it off): who may carry.
  a foot                    not when another part of the body is well below it.  This compares the body with itself,
                            so tracker error cancels.  Without it, feet held high in a chest stand could be taken for
                            planted, and the height correction pulled the whole body down until they met the floor.
  hands, knees, seat, head  only as far as they are seen to touch, or are the lowest surface of the body, which has
                            to touch if anything does.  Without being seen to touch they are the last choice, used
                            when the feet cannot balance the body.  What nothing justifies stays unassigned.
  the hips' skin            is that around the hip.  smpl_torque takes a box around the whole thigh, which in a plank
                            reaches 27 cm down, to the floor, and loaded the seat; the skin itself reaches 13.
  the floor                 stays at floor_height, where the shared body model puts the feet.  smpl_torque also lets a
                            second floor estimate follow the lowest foot, at up to 2 mm a frame; it went after feet
                            that were not planted, and took the contact circles and the contact evidence with it.
  the shoulders             hang where the body has them.  smpl_torque bends the spine into an S for the torques, which
                            moves the joint the collars hang from by 3-4 cm, and took both arms along.
3. BALANCE BEFORE HEIGHT (trust_heights = True on the processor turns it off): how the weight is split.
A part of the body counts less as a carrier the higher it is above the lowest one.  But that height is only as good as
the directions of the segments between the two, which the suit measures to a few degrees: across a segment that lies
level such an error is a height error, along an upright one it is not.  So the pose itself says how far the heights can
be told apart.  Standing, they can; in a bridge, or folded up, they cannot, and balance decides who carries.

4. CHEST AND SHOULDERS (trunk_contacts = False on the processor turns it off): they may carry too.
smpl_torque knows feet, hands, knees, hips, seat, elbows and head; in a chest stand the weight had nowhere else to go.
Their skin is measured on the body of the performer: 7-10 cm from the joint, where the usual nearest skin gives 1-3.
Without a body model they stay out.
5. HEEL AND BALL (foot_ends = False on the processor turns it off): which end of a foot carries.
Before, the higher end counted less by the same 8 cm as any other part of the body, so a heel 5 cm up kept half the load.
Now each foot has a running belief that one end is off the floor (FootTilt).  It goes by the tilt of the foot against
its own flat position, learned while it stands, so a sensor that sits askew does no harm; and it needs several frames that
agree, so a shaking reading does nothing.  The load is worked out with and without the raised end, and mixed by that belief.
Between two ends that are down, balance decides as before; its flicker is left alone, since on one foot it can be real.
6. SOLES (foot_width = False on the processor turns it off): how two feet share.
A foot was a line from heel to ball, so standing on the inner or the front edge of one foot counted as weight on the other,
and a foot that only touched, or hovered, took a fifth of the body.  Now a foot has a sole, with width and toes.  How much
must the left foot carry at the least, how much the right?  Only balance is asked.  What is left over is shared in the same
proportion, less to a foot that is higher.  So a foot that balance does not need gets next to nothing, and a landing foot
takes its weight as it is needed.
That is for a foot that may only be touching.  Between two feet that both carry (item 7 tells) it made too much of a lean:
"at the least" lets the pressure run to the edge of each sole, so a lean counted 1.4 times with the feet 30 cm apart, twice
at 18.  People stand with the pressure near the middle of each sole and shift weight between the legs, so there the split
follows the balance point (middle_split = False on the processor turns this off).  Whether a foot is down is
not touched: hovering and touching look alike in height and movement, but where the body is tells whether a foot carries
(David; in the marks it separates touching from carrying at .89, the evidence for contact at .47).

7. HAS IT CARRIED YET? (calm_balance = False on the processor turns it off): a hovering foot.
Weight goes to a foot only if the balance point goes there (David).  In calm movement the point reads up to STRAY outside of
the only foot that carries, so on that alone a foot that has come down is not given weight.  It has carried once the point
has been where the other foot could not hold it; from then until it lifts the split follows the balance point, so quiet
standing near one foot is left alone.  All of it fades as the body moves faster, where the balance point gets wild (error in the marks: 4 cm
standing, 8 at .45 m/s, 12 above).  The body's own place is a worse guide than the balance point, also when calm.
A foot that strikes (a tap, while the other holds the body) is needed by no balance, but the floor did stop it: it gets at
least that push, from the speed it lost and the mass of foot and shank, never more than without soles.  A hovering foot has
no such stop (David; checked against the sound of Subject 19's taps).

8. CALIBRATION (spot_calibration = False on the processor turns it off): start afresh.
When the suit is calibrated all joints but the root go to identity in one frame.  That is no movement: taken for one it
threw the body into the air, and what was learned before belongs to the old calibration (David).  No movement brings all
joints within 1 degree of that pose, so one frame tells (28 calibrations in 147 takes, none seen where there was none).
Everything remembered is dropped then; the size of the body and the settings stay.  Only a jump into the pose counts.

9. REBOUND (rebound = False on the processor turns it off): a strike that bounces off is no landing.
A foot that stops sharply was taken to have landed for the next 80 ms, also when it came straight back up: quick stomps and
glancing blows kept weight on the raised foot.  Two signs together tell them apart (David): the foot reverses, and balance
does not need it, because the weight is on the other leg.  Either alone does not do: a hop or a running step reverses too,
but carries, and a foot that slides under full weight moves fast, but does not rise.  The stop counts less by the chance
that the foot is rising, times the part of the weight that balance does not need it for.  Rising is judged against the
error the model expects of a leg up and down.  Only what has happened already is used.

10. SLIDES (sliding = False on the processor turns it off): a foot can carry while it moves.
In the model a foot that carries stands still, so in a fast slide on one foot nothing carried, and nothing held the body up.
But a body that does not fall freely is held by something (David).  The model has a story for that, "something else", which
looks at the body alone; only it left out the feet, and could hardly be reached from "nothing".  Now a foot may be that
something, however fast it goes, if it is the lowest part of the body and at the floor; and it is reached from "nothing"
as easily as standing on both feet is.  In the air nothing changes: there the body does fall freely.
The leg of such a foot is a spring at a slant (David).  It pushes along the line from the foot to the body's centre, so only
the part of the sinking along that line loads it, and only the upright part of its push holds the body up.  And a foot that
runs out from under the body steals from it: that much of the sinking goes into the slide, not into the leg.  Not for a foot
that stands: there the body moving off the foot is the leg at work.
But in a jump a leg may swing past just above the floor, while noise in the measured path makes the body seem held.  A foot
pinned under the body's weight runs along the floor; one that comes down and goes up again only passes.  So a sliding foot
carries as far as it has kept level over the last moments, or as far as the body shows a clear push: a hard landing into a
slide comes down fast too, but there the push is plain.

With the feet lowest, and nothing else near the floor, 1 to 4 change nothing.
"""
import os
from dataclasses import replace

import numpy as np
import torch
from numba import njit

from scipy.optimize import nnls
from scipy.spatial.transform import Rotation as R

from dpg_system.contact_logodds import WITH_TRUNK, get_active_groups
from dpg_system.contact_shared_body import SharedBodyModel, _Body, _Stories
from dpg_system.contact_support import LEFT_FOOT, RIGHT_FOOT, SupportBalanceEstimator, SupportBalanceOptions
from dpg_system.remote_worker import RemoteObject
from dpg_system.smpl_processor import RemoteSMPLProcessor, SMPLProcessor, _get_cached_smplx_model
from dpg_system.smplh_models import smplh_gender_tag

G = 9.81
STIFF = 200.0      # 1/s2, leg stiffness over body mass; a hop on such legs is on the floor for about .22 s
CHANGE = 5.0       # body weights per root second, how freely the push may depart from the spring
CHANGE_AIR = 3.0   # the same in the air
SEEN = .004        # m, how closely the measured height is followed
AIR = .02          # s, how fast a leftover push dies away in the air
SETTLE = .15       # s, on the floor the push drifts back to body weight
MOST = 4.0         # body weights
OUT = .02          # s, over which the speed of a foot away from the body is taken
RAISED = .25       # m above the body's lowest surface at which a foot is half believed to hold it; at .17 still .9
TEACH = .10        # m, the same for a foot that may teach the body's height: that brings the foot to the floor, so
                   # whatever is lower goes through it
TOUCH = .2         # contact evidence, 0..1, at which a hand, knee, seat or head is half allowed to carry
LEVEL = .5         # m/s, speed up or down at which a moving foot is half believed to be held on the floor (slides: under .3)
SWING = .05        # s, over which that speed is taken
LOWEST = .04       # m above the body's lowest surface at which it is half allowed to without that evidence
AROUND_HIP = .10   # m along the thigh, how much of its skin counts as the hip's
AROUND_SHOULDER = .12  # m from the joint, the same for the shoulder
UNDER = .04        # m, how far to the side of a contact point its skin is looked for, to draw it
TILT = np.radians(6)   # how well the direction of a body segment is known
FLAT = .007        # m, how closely heel and ball of a flat foot repeat the same difference in height (.1-.7 cm, 11 performers)
USUAL = .012       # m, how far that difference may be from 0 for a given foot
LIFT = .20         # m, how high an end that is off the floor may be; anything up to that is as likely
TOGETHER = .02     # s, frames closer than this say the same thing
AT_MOST = 1.5      # evidence (natural log) from one frame of 10 ms: a clear lift takes 3-4 frames, one wild frame does nothing
CHANGES = 1.       # per s, how often a foot goes from flat to tilted or back
STANDING = .5      # s, of standing count as one reading of the flat position
FORGET = 60.       # s, after which that is learned afresh
HALF_WIDTH = .045  # m, of the sole
EDGE = .1          # how much it costs to stand on the edge of it
TOES = .05         # m, how far the sole goes on in front of the ball
STRAY = .035       # m, how far the balance point can read outside of the only foot that carries, when calm (3 of 4 marked)
CALM = .3          # m/s, sideways speed of the body at which the balance point is trusted half
APART = .12        # m, the same with weight on both feet
LEG = .057         # of the body: foot and shank, what a striking foot has to stop
STRIKE = .04       # s, how fast the push of a strike dies away
TELLING = .05      # s, readings closer together than this tell the same
STOPS = slice(44, 47)   # where the model keeps the sharp stops of a foot among the signs of contact
RISE = np.array([-15., -5., 5., 15.]) / .5     # per s, speed from 4 frames of 10 ms
HOLD = 3.0         # how firmly the split between two feet is asked for, against .15 m of balance error
FIRM, LEAST = 10., .3      # balance against load on the foot, when asking how little it can carry
SPARE = .08        # how readily it is then chosen; a foot that is down has 1
CALIBRATED = np.radians(1)       # how near to the calibration pose every joint is in the frame of a calibration (seen: .7 at most)
NOT_YET = np.radians(3)          # how far from it some joint was the frame before (seen: 6.7 and more)
# The suit's identity pose after conversion to SMPL: the arms get fixed turns about the joint's y axis, as y/w
# (_BIND_OFFSETS in smpl_utilities/shadow_to_smpl_aligned.py, and the same in smpl_nodes.py).
ARMS = {13: .025, 14: -.025, 16: -.05, 17: .05, 18: -.1, 19: .1, 20: .05, 21: -.05}


@njit(cache=True)
def push_step(x, P, height, down, dt, upright=1.0, stolen=0.0):
    """One frame.  x: height, speed upwards, push in body weights; P: their uncertainty.  Both change in place."""
    rest, gone = np.exp(-dt / SETTLE), np.exp(-dt / AIR)
    F = np.zeros((3, 3))
    F[0, 0] = F[1, 1] = 1.0
    F[0, 1] = dt
    F[0, 2] = .5 * G * dt * dt
    F[1, 2] = G * dt
    F[2, 1] = -down * upright * STIFF / G * dt
    F[2, 2] = down * rest + (1 - down) * gone
    x[:] = F @ x
    x[0] -= .5 * G * dt * dt
    x[1] -= G * dt
    x[2] += down * (1 - rest) - down * stolen * STIFF / G * dt
    P[:] = F @ P @ F.T
    P[0, 0] += 1e-9
    P[1, 1] += 1e-6
    P[2, 2] += (down * CHANGE ** 2 + (1 - down) * CHANGE_AIR ** 2) * dt
    S = P[0, 0] + SEEN ** 2
    e = height - x[0]
    K = P[:, 0] / S
    if e * e > 25 * S:                 # a wild reading counts, but not without limit
        K = K * 25 * S / (e * e)
    x += K * e
    row = P[0].copy()
    for a in range(3):
        for b in range(3):
            P[a, b] -= K[a] * row[b]
    x[2] = max(x[2], 0.0)              # the floor cannot pull
    return min(x[2], MOST)


class LandingPush:
    def __init__(self):
        self.x = None
        self.P = np.zeros((3, 3))

    def step(self, height, down, dt, upright=1.0, stolen=0.0):
        """upright: how much of the sinking loads the legs; stolen: m/s of sinking that goes into a slide instead"""
        if not np.isfinite(height) or not np.isfinite(down):
            return 1.0 if self.x is None else min(float(self.x[2]), MOST)
        if self.x is None or abs(height - self.x[0]) > .5:      # a cut in the stream
            self.x = np.array([height, 0.0, 1.0])
            self.P[:] = np.diag([1e-4, .1, .1])
        return push_step(self.x, self.P, float(height), min(max(float(down), 0.0), 1.0), float(dt), float(upright),
                         float(stolen))


NOT_FEET = np.array(sorted({j for g in WITH_TRUNK.values() for j in g if j < 24} - set(LEFT_FOOT + RIGHT_FOOT)))


def off_calibration(pose, options):
    """How far the joint furthest from the calibration pose is from it, root left out, radians.  None if it is not one
    readable frame.  The pose counts as it comes in, before any smoothing, with or without the fixed turns of the arms."""
    size = 4 if options.input_type == 'quat' else 3
    pose = np.asarray(pose, dtype=float)
    joints = pose.size // size
    if joints * size != pose.size or joints < 22 or (pose.ndim > 1 and pose.shape[0] not in (1, joints)):
        return None
    turns = pose.reshape(joints, size)[1:22]                         # what follows are hands and fingers
    if not np.isfinite(turns).all():
        return None
    if size == 3:
        turns = R.from_rotvec(turns)
    else:
        turns = np.roll(turns, -1, 1) if options.quat_format == 'wxyz' else turns
        if (np.linalg.norm(turns, axis=1) < 1e-6).any():
            return None
        turns = R.from_quat(turns)
    return min(turns.magnitude().max(), (_ARMS.inv() * turns).magnitude().max())


_ARMS = R.from_quat([[0, ARMS.get(j, 0), 0, 1] for j in range(1, 22)])


def _paths():
    """For each two contact groups, which segments lie between them.  Segments: (from, to) joints; the trunk is one,
    since its sensors are few and its errors go together."""
    up = {1: 0, 2: 0, 4: 1, 5: 2, 7: 4, 8: 5, 10: 7, 11: 8, 9: 0, 12: 9, 15: 12, 13: 9, 14: 9, 16: 13, 17: 14, 18: 16,
          19: 17, 20: 18, 21: 19, 22: 20, 23: 21}
    ends = sorted(up)
    first = {24: 10, 25: 11, 28: 7, 29: 8, 26: 22, 27: 23, 3: 0, 6: 0}

    def chain(j):
        c, j = set(), first.get(j, j)
        while j in up:
            c.add(ends.index(j))
            j = up[j]
        return c
    names = list(WITH_TRUNK)
    chains = [set.intersection(*(chain(j) for j in WITH_TRUNK[g])) for g in names]
    between = np.zeros((len(names), len(names), len(ends)))
    for a, x in enumerate(chains):
        for b, y in enumerate(chains):
            between[a, b, list(x ^ y)] = 1.0
    return names, np.array([(up[j], j) for j in ends]), between


GROUP_NAMES, SEGMENT_ENDS, BETWEEN = _paths()


def height_doubt(pos, tilt=TILT):
    """(groups, groups) m, how uncertain the height of each contact group is against each other one.  y up."""
    level = pos[SEGMENT_ENDS[:, 1]] - pos[SEGMENT_ENDS[:, 0]]
    return tilt * np.sqrt(BETWEEN @ (level[:, 0] ** 2 + level[:, 2] ** 2))


def nearness(height, group, doubt, scale):
    """How near each contact point is to the lowest, 0..1, as exp(-(height / scale)^2) but allowing for the doubt.
    Within a group, as between heel and ball, heights are compared as before."""
    lowest = np.array([height[group == g].min() if (group == g).any() else np.inf for g in range(len(doubt))])
    here = np.exp(-(lowest / scale) ** 2)                            # which group is the lowest, without a hard choice
    s2 = 2 * (doubt ** 2 @ here / here.sum())[group]                 # exp(-h2 / 2 sd2) is the usual bell curve
    trust = scale ** 2 / (scale ** 2 + s2)
    base, over = lowest[group], height - lowest[group]
    return np.exp(-(over ** 2 + trust * (2 * over * base + base ** 2)) / scale ** 2)


class FootTilt:
    """How likely one end of a foot is off the floor, 0..1, from how much higher the heel reads than the ball."""

    def __init__(self):
        self.up, self.flat, self.unsure = .1, 0.0, USUAL ** 2        # belief; flat position (m) and its uncertainty

    def step(self, gap, down, dt):
        """gap: heel above ball, m; down: how far this foot is believed to hold the body.
        Returns the belief and whether it is the heel that is up."""
        if not np.isfinite(gap):
            return self.up, True
        off, spread = gap - self.flat, FLAT ** 2 + self.unsure
        level = -.5 * off * off / spread - .5 * np.log(2 * np.pi * spread)
        says = min(dt / TOGETHER, 1.0) * (-np.log(2 * LIFT) - level)
        most = AT_MOST * dt / .01
        turn = min(CHANGES * dt, .5)
        p = self.up + turn * (1.0 - 2.0 * self.up)
        self.up = 1.0 / (1.0 + np.exp(-np.log(p / (1.0 - p)) - min(max(says, -most), most)))
        standing = down * (1.0 - self.up) * np.exp(-.5 * off * off / spread)   # a raised heel teaches nothing
        gain = self.unsure * standing / (self.unsure * standing + FLAT ** 2 * STANDING / dt)
        fade = min(dt / FORGET, 1.0)
        self.flat += gain * off
        self.flat -= fade * self.flat
        self.unsure += -gain * self.unsure + 2 * fade * (USUAL ** 2 - self.unsure)
        return self.up, off > 0


def feet_low(pos, surface, half=RAISED, each_other=True):
    """How far each foot can be holding the body, 0..1, given where its other surfaces are.  y up.
    each_other: whether a foot is also compared with the other foot."""
    if surface is None:
        return np.ones(2)
    h = pos[:, 1] - surface[:len(pos)]
    feet = np.array([h[list(f)].min() for f in (LEFT_FOOT, RIGHT_FOOT)])
    lowest = min(h[NOT_FEET].min(), feet.min()) if each_other else h[NOT_FEET].min()
    return 1.0 / (1.0 + (np.maximum(feet - lowest, 0.0) / half) ** 6)


class _TouchStories(_Stories):
    owner = None

    @property
    def feet(self):
        """Which feet may teach the slow corrections.  Foot against foot is left to the model, which knows better."""
        o = self.owner
        return super().feet * feet_low(o.raw.H[-1], o.surface, TEACH, each_other=False)


def rising(H, error):
    """Chance per foot that it goes up, heel and ball, and not only reads so.  H: positions of the last frames, newest last."""
    up = np.array([min(RISE @ H[-4:, heel, 1], RISE @ H[-4:, ball, 1]) for heel, ball in ((28, 10), (29, 11))])
    return 1.0 - np.exp(-.5 * (np.maximum(up, 0.0) / error) ** 2)


def needed(pos, com, acc):
    """Part of the weight that each foot must carry at the least, with the pressure at the near edge of the other sole."""
    left, right = (pos[10] + pos[28]) / 2, (pos[11] + pos[29]) / 2
    across = (right - left)[[0, 2]]
    apart = max(np.sqrt(across @ across), 1e-3)
    balance = com - (com[1] - min(left[1], right[1])) / max(G + acc[1], 4.0) * acc
    at = (balance - left)[[0, 2]] @ across / apart                  # m from the middle of the left foot to the right
    room = max(apart - 2 * HALF_WIDTH, .03)
    return np.clip(np.array([apart - at - HALF_WIDTH, at - HALF_WIDTH]) / room, 0.0, 1.0)


class _TouchBody(_Body):
    """What the model is shown of a body, with a stop counted less if the foot bounces off and is not needed."""
    owner = story = None

    def see(self, *a):
        super().see(*a)
        if self.owner.rebound:
            off = rising(self.H, self.owner.leg_error) * (1.0 - needed(self.H[-1], self.com, self.story.acc))
            self.X[:, STOPS] *= 1.0 - off[:, None]


class TouchSharedBody(SharedBodyModel):
    """SharedBodyModel in which a foot high above the rest of the body is not taken for a planted one."""
    surface = None       # m from each joint to the skin below it, from the last frame
    rebound = True
    sliding = True

    def adopt(self):
        self.first.__class__ = _TouchStories
        self.first.owner = self
        self.leg_error = float(self._par[1]['legv'])                 # m/s, up and down
        for body, story in ((self.raw, self.first), (self.fixed, self.second)):
            body.__class__ = _TouchBody
            body.owner, body.story = self, story
        if self.sliding:
            nothing, both, other = 0, 3, 4
            chance = np.array(self.second.T)                         # per frame, from one story to another
            chance[nothing, nothing] += chance[nothing, other] - chance[nothing, both]
            chance[nothing, other] = chance[nothing, both]
            self.second.T = chance

    def restart(self):
        super().restart()
        self.adopt()

    @property
    def stories(self):
        none, left, right, both, other = self.second.p
        l, r = feet_low(self.fixed.H[-1], self.surface)
        return np.array([none, left * l + both * l * (1 - r), right * r + both * r * (1 - l), both * l * r,
                         other + left * (1 - l) + right * (1 - r) + both * (1 - l) * (1 - r)])


class LandingSupportEstimator(SupportBalanceEstimator):
    """support_balance's estimator with its first step, how much push, taken from LandingPush."""
    shared = None        # the SharedBodyModel in use, set by the processor below
    push = None
    check_touch = True
    trust_heights = False
    foot_ends = True
    _doubt = _group = _tilt = None
    foot_width = True
    _across = None       # (2, 2) sideways across each foot, m, half its width
    calm_balance = True
    middle_split = True
    sliding = True
    _away = None         # m, 2x2, sideways from the body's centre to each foot, and how fast that grows
    _out = np.zeros((2, 2))
    _swing = np.zeros(2)     # m2/s2, per foot: its speed up or down of late, squared
    _runs = np.ones(2)       # 0..1, per foot: does it run along the floor if it moves, rather than swing past
    _carried = None      # per foot: belief that it has carried since it came down
    _hit = 0.0, 0.0      # the push that stopped each foot, in body weights
    _calm, _dt = 0.0, .01    # how far the balance point is trusted
    _lifted = ()         # per foot: belief that one end is up, whether that is the heel
    hips = None          # [(rotation of the thigh, skin around the hip), left and right], set by the processor
    trunk = None         # [(joint, its rotation, its skin)] for chest and shoulders, likewise; None = they cannot carry

    def _share_by_story(self, stories, A, b, side, weight, near, evidence, sb):
        """As in SupportBalanceEstimator, but what is not a foot carries only if seen to touch, or if lowest."""
        if not self.check_touch:
            return SupportBalanceEstimator._share_by_story(stories, A, b, side, weight, near, evidence, sb)
        seen = evidence ** 2 / (evidence ** 2 + TOUCH ** 2) * (1 + TOUCH ** 2)
        height = sb.height_scale * np.sqrt(-np.log(np.maximum(near, 1e-300)))
        lowest = 1.0 / (1.0 + (height / LOWEST) ** 4)
        if self._doubt is not None and len(self._group) == len(side):
            allowed = nearness(height, self._group, self._doubt, sb.height_scale)
            weight = 1e-4 + (weight - 1e-4) * allowed / np.maximum(near, 1e-300)
            near = allowed
        lifted = {}                                                  # foot: its higher end, how likely that is off the floor
        if self.foot_ends:
            near = np.array(near)
            for f, (up, heel) in enumerate(self._lifted):
                ends = np.flatnonzero(side == f)                     # ball, heel
                if len(ends) == 2:
                    lifted[f] = ends[int(heel)], up
                    near[ends] = near[ends].max()                    # if it is down it is as low as the other
        other = (weight - 1e-4) / (evidence + sb.evidence_floor) * (evidence * seen + SPARE * lowest) + 1e-6
        may = 1.0 - (1.0 - seen) * (1.0 - lowest)
        slides = self._may_slide(side, lowest) if self.sliding else None
        share = np.zeros(len(side))
        A = A.copy()
        if self._across is not None and self._calm > 0:
            self._shown(stories, A, side)
        for story, down in ((1, (0,)), (2, (1,)), (3, (0, 1)), (4, (0, 1) if self.sliding else ())):
            if stories[story] < 1e-3:
                continue
            foot = np.isin(side, down)
            feet = (1.0 + sb.evidence_floor) * near
            feet = feet * slides + 1e-6 if story == 4 and self.sliding else feet + 1e-4
            w = np.where(side < 0, other, np.where(foot, feet, 1e-6))
            cases = [((), 1.0)]
            for f in down:
                if f in lifted and lifted[f][1] > 1e-3:
                    end, up = lifted[f]
                    cases = [(off + more, c * q) for off, c in cases for more, q in (((), 1.0 - up), ((end,), up))]
            for off, chance in cases:
                if chance < 1e-3:
                    continue
                v, idle = w.copy(), (side >= 0) & ~foot
                v[list(off)], idle[list(off)] = 1e-6, True
                A[3:] = np.diag(0.35 / np.sqrt(v))
                x, _ = nnls(A, b)
                x[idle] = 0.0
                if self._across is not None:
                    plain = x / max(x.sum(), 1e-9)
                    x = self._on_soles(A, b, side, story == 3, idle)
                    x[idle] = 0.0
                    if story == 3 and max(self._hit) > 0:
                        x = self._struck(x / max(x.sum(), 1e-9), plain, side)
                can = np.where(side < 0, may, slides if story == 4 and self.sliding else 1.0)
                share += stories[story] * chance * can * x / max(x.sum(), 1e-9)
        return share

    def _may_slide(self, side, lowest):
        """How far each point may be a foot that holds the body while it moves: the lowest part of the body, and at the floor."""
        if self.shared is None:
            return lowest
        return lowest * np.where(side < 0, 1.0, self._at_floor()[np.maximum(side, 0)])

    def _at_floor(self):
        """0..1 for left and right: is an end of the foot at the floor, and does it stay there"""
        ends = self.shared.fixed.H[-1][[10, 28, 11, 29], 1].reshape(2, 2).min(1)
        return self._runs / (1.0 + (np.maximum(ends, 0.0) / LOWEST) ** 4)

    def _passing(self, dt):
        """A foot that goes up and down swings past the floor, unless the body shows that something pushes it."""
        feet = self.shared.fixed.H[-4:][:, [[10, 28], [11, 29]], 1].mean(2)
        speed = np.where(np.abs(np.diff(feet, axis=0)).max(0) < .2, RISE @ feet, 0.0)     # .2 m in one frame: no movement
        self._swing = self._swing + (1.0 - np.exp(-dt / SWING)) * (speed ** 2 - self._swing)
        level = 1.0 / (1.0 + (self._swing / LEVEL ** 2) ** 2)
        push = min(max(1.0 + self.shared.second.acc[1] / G, 0.0), 1.0)                    # body weights
        self._runs = level + (1.0 - level) * push ** 2

    def _slant(self, stories, dt):
        """(upright, stolen) for LandingPush: the slant of the legs whose feet slide, and the sinking the slide takes"""
        com = self.shared.fixed.com
        feet = self.shared.fixed.H[-1][[10, 28, 11, 29]].reshape(2, 2, 3).mean(1)
        away = (feet - com)[:, [0, 2]]
        cut = self._away is None or np.abs(away - self._away).max() > .2      # m in one frame
        speed = np.zeros((2, 2)) if cut else (away - self._away) / dt
        self._away = away
        self._out = self._out + (1.0 - np.exp(-dt / OUT)) * (speed - self._out)
        side = np.linalg.norm(away, axis=1)
        high = np.maximum(com[1] - feet[:, 1], .2)
        long = np.hypot(side, high)
        cos, sin = high / long, side / long
        out = (self._out * away).sum(1) / np.maximum(side, 1e-3)
        floor = self._at_floor()
        slides = stories[4] * floor / max(floor.sum(), 1.0) / max(1.0 - stories[0], 1e-6)
        return 1.0 - slides.sum() + (slides * cos * cos).sum(), (slides * cos * sin * out).sum()

    def _struck(self, x, plain, side):
        """A foot that hits the floor is pushed at least as hard as it was stopped, but not more than without soles."""
        for foot in (0, 1):
            on = side == foot
            now, least = x[on].sum(), min(self._hit[foot], plain[on].sum())
            if least > now:
                x = np.where(on, plain * least / max(plain[on].sum(), 1e-9), x * (1.0 - least) / max(1.0 - now, 1e-9))
        return x

    def _strikes(self, pos, dt):
        """Falling speed that a foot loses in a frame was taken by the floor."""
        ends = pos[[10, 28, 11, 29], 1]
        last, self._ends_were = getattr(self, '_ends_were', None), ends
        fall = np.zeros(4) if last is None else np.minimum((ends - last) / dt, 0.0)
        lost = np.maximum(fall - getattr(self, '_fall', fall), 0.0) / dt
        self._fall = fall
        push = LEG * lost.reshape(2, 2).max(1) / G
        self._hit = np.maximum(push, np.array(self._hit) * np.exp(-dt / STRIKE))

    def _on_soles(self, A, b, side, both, idle):
        """The same weights and balance as A, b, but feet have soles, and two feet share by need.

        A foot is carried by the corners of its sole: the sides of the heel, of the ball and of the toes.  There is no
        point at the toes: what they carry goes to the ball, with some of the heel's, so that the pressure stays where it is."""
        n, feet = len(side), np.flatnonzero(side >= 0)
        point, shift = list(range(n)), [np.zeros(2)] * n
        for i, j in enumerate(feet):
            across, ahead = self._across[side[j]], self._ahead[side[j]]
            ends = [np.zeros(2)] if i and side[feet[i - 1]] == side[j] else [np.zeros(2), ahead]        # ball first, then heel
            for k, end in enumerate(ends):
                for sign in (1, -1):
                    if k == 0 and sign == 1:
                        shift[j] = across
                    else:
                        point.append(j)
                        shift.append(end + sign * across)
        point, shift = np.array(point), np.array(shift)
        m = len(point)
        spread = np.zeros((m, m))                                    # a little dearer away from the middle of the sole
        where = [np.flatnonzero(point == j) for j in feet]
        for q in where:
            spread[q[0], q[:2]] = EDGE, -EDGE
            for c in q[2:]:
                spread[c, c] = EDGE
        M = np.vstack([A[:, point], spread, np.zeros((1, m))])
        M[1:3] += shift.T / self._scale
        b = np.concatenate([b, np.zeros(m + 1)])
        rows = 3 + np.arange(n)

        def loads(M):
            x, _ = nnls(M, b)
            total = np.bincount(point, x, n)
            for q, j in zip(where, feet):
                if len(q) > 2 and j + 1 < n and side[j + 1] == side[j] and not idle[j + 1]:
                    back = min(x[q[2:]].sum() * self._beyond[side[j]], total[j + 1])
                    total[j] += back                                 # the pressure stays as far forward as it was
                    total[j + 1] -= back
            total[idle] = 0.0
            return total

        if not both:
            return loads(M)

        # How much must each foot carry at the least?  Only balance counts here, not how the load would like to lie.
        used = feet[~idle[feet]]
        bare = M.copy()
        bare[1:3] *= FIRM
        bare[rows[used]] = 0.0
        bare[3 + n:3 + n + m] *= .1
        sure, astray = [], np.zeros(2)
        for foot in (0, 1):
            asked, doubt = bare.copy(), 0.0
            asked[-1] = LEAST * (side[point] == foot)
            if self._calm > 0:
                # Has this foot taken weight, or does the balance point only read a little outside of the other one?
                out = self._outside(A, side, 1 - foot, idle)
                doubt = self._calm * (1.0 - self._carried[foot]) * np.exp(-.5 * (out @ out) / STRAY ** 2)
                astray += doubt * out @ self._axes(1 - foot)
            x = loads(asked)
            sure.append((1.0 - doubt) * x[side == foot].sum() / max(x[side >= 0].sum(), 1e-9))

        # A asks for equal loads everywhere.  Between heel and ball, and between feet and hands, that stays; between the
        # two feet it would put weight on a foot that need not carry.
        firm = A[3 + np.arange(n), np.arange(n)]
        pairs = [np.flatnonzero((side == f) & ~idle) for f in (0, 1)]
        near = [float((.35 / firm[q]).max() ** 2) if len(q) else 0.0 for q in pairs]    # how low each foot is
        M[rows[used]] = 0.0
        for q in pairs:
            if len(q) == 2:
                M[rows[q[0]]] = firm[q].mean() / np.sqrt(2) * ((point == q[0]) * 1.0 - (point == q[1]))
        if len(used):
            M[rows[used[-1]]] = np.sqrt((firm[used] ** 2).mean() / 4) * np.isin(point, used)
        left, right = ((part + 1e-3) * low for part, low in zip(sure, near))
        part = left / max(left + right, 1e-9)
        if self.middle_split and self.calm_balance and self._carried is not None:    # two feet that carry stand on the middle of their soles
            both_carry, over = self._carried[0] * self._carried[1], self._between(A, side, idle)
            if over is not None:
                left, right = (1.0 - over) * near[0], over * near[1]
                part += both_carry * (left / max(left + right, 1e-9) - part)
        M[1:3] += astray[:, None] / self._scale                      # what is not believed is not to be balanced either
        M[-1] = HOLD * np.where(side[point] == 0, 1.0 - part, np.where(side[point] == 1, -part, 0.0))
        return loads(M)

    def _between(self, A, side, idle):
        """How far the balance point is from the middle of the left sole (0) to that of the right (1), or None.
        Off the line between them the pressure shifts inside the soles, more easily along than across."""
        middle, give = [], np.zeros((2, 2))
        for foot in (0, 1):
            ends = np.flatnonzero((side == foot) & ~idle)            # ball, heel
            if not len(ends):
                return None
            at, half = A[1:3, ends].mean(1) * self._scale, HALF_WIDTH
            if len(ends) == 2:
                at = at + self._ahead[foot] / 2
                half = (np.linalg.norm(A[1:3, ends[0]] - A[1:3, ends[1]]) * self._scale + TOES) / 2
            middle.append(at)                                        # from the balance point
            ahead, across = self._axes(foot)
            give += half ** 2 * np.outer(ahead, ahead) + HALF_WIDTH ** 2 * np.outer(across, across)
        apart = middle[1] - middle[0]
        pull = np.linalg.solve(give, apart)
        return float(np.clip(-(pull @ middle[0]) / max(pull @ apart, 1e-9), 0.0, 1.0))

    def _axes(self, foot):
        """unit vectors ahead and across"""
        return np.stack([self._ahead[foot] / TOES, self._across[foot] / HALF_WIDTH])

    def _outside(self, A, side, foot, idle):
        """How far (ahead, across) the balance point is outside of the sole of a foot, m"""
        ends = np.flatnonzero(side == foot)                          # ball, heel
        if len(ends) < 2:
            return np.full(2, 1e3)
        axes = self._axes(foot)
        at = -(axes @ A[1:3, ends[1]]) * self._scale         # from the heel
        length = axes[0] @ (A[1:3, ends[0]] - A[1:3, ends[1]]) * self._scale
        back, front = length if idle[ends[1]] else 0.0, 0.0 if idle[ends[0]] else length + TOES
        return at - np.clip(at, [back, -HALF_WIDTH], [max(front, back), HALF_WIDTH])

    def _shown(self, stories, A, side):
        """Which feet have been seen to carry since they came down.

        A foot that arrives has yet to show it: the balance point must go where the other foot alone could not hold it.
        Once shown it stays so until the foot leaves the floor.  A foot down from the start is taken to carry."""
        both, idle = stories[3], np.zeros(len(side), bool)
        for foot in (0, 1):
            down = stories[1 + foot] + both + stories[4]
            out = self._outside(A, side, 1 - foot, idle)
            # reads this far out: likelier with weight on both feet than with all of it on the other?
            more = .5 * (out @ out) * (STRAY ** -2 - APART ** -2) - 2 * np.log(APART / STRAY)
            seen = self._seen[foot] + both * min(self._dt / TELLING, 1.0) * np.clip(more, -3, 3)
            self._seen[foot] = min(max(seen, -3.0), 3.0) if down > .5 else -3.0
            self._carried[foot] = max(min(self._carried[foot], down), 1 / (1 + np.exp(-self._seen[foot])) if down > .5 else 0.0)

    def _calmness(self, dt):
        """1 for a body that hardly moves sideways, .5 at CALM"""
        self._dt = dt
        if getattr(self, '_carried', None) is None:
            self._carried, self._seen = [1.0, 1.0], [3.0, 3.0]
        if not self.calm_balance or self.shared is None:
            return 0.0
        com = np.array(self.shared.fixed.com)[[0, 2]]
        last, self._com_was = getattr(self, '_com_was', None), com
        if last is None:
            self._speed = np.zeros(2)
            return 0.0
        self._speed += (1.0 - np.exp(-dt / .05)) * ((com - last) / dt - self._speed)
        return 1.0 / (1.0 + self._speed @ self._speed / CALM ** 2)

    def _soles(self, pos, scale):
        """Where the sides and the toes of the feet are."""
        along = (pos[[10, 11]] - pos[[28, 29]])[:, [0, 2]]
        length = np.maximum(np.linalg.norm(along, axis=1, keepdims=True), .03)
        along /= length
        self._beyond = TOES / length[:, 0]
        self._across = HALF_WIDTH * np.stack([-along[:, 1], along[:, 0]], 1)
        self._ahead = TOES * along
        self._scale = scale

    def _acceleration(self, window_ms, dt):
        if self.push is None:
            return super()._acceleration(window_ms, dt)
        return np.array([0.0, (self.push - 1.0) * G, 0.0])

    def process_frame(self, pos, com, com_vel, com_acc, floor_height, dt, opts, surface_dists=None, sb=None,
                      stories=None, **k):
        self.push = None
        if self.hips is not None and surface_dists is not None:
            surface_dists = np.array(surface_dists, dtype=float)
            for j, (turn, skin) in zip((1, 2), self.hips):
                surface_dists[j] = max(.01, -(skin @ turn[1]).min())      # y up
        if self.trunk and surface_dists is not None:
            surface_dists = np.array(surface_dists, dtype=float)
            for j, turn, skin in self.trunk:
                surface_dists[j] = max(.01, -(skin @ turn[1]).min())
            opts = replace(opts, trunk_contacts=True)
        if isinstance(self.shared, TouchSharedBody):
            self.shared.surface = surface_dists
        self._lifted = ()
        if self.check_touch and self.foot_ends and stories is not None and len(pos) > 29:
            if self._tilt is None:
                self._tilt = FootTilt(), FootTilt()
            low = pos[:, 1] - (0.0 if surface_dists is None else np.asarray(surface_dists)[:len(pos)])
            self._lifted = [t.step(low[heel] - low[ball], stories[1 + f] + stories[3], dt)
                            for f, (t, ball, heel) in enumerate(zip(self._tilt, (10, 11), (28, 29)))]
        self._across = None
        if self.check_touch and self.foot_width and stories is not None and len(pos) > 29 and np.isfinite(pos).all():
            self._soles(pos, (sb or SupportBalanceOptions()).balance_scale)
            self._calm = self._calmness(dt)
            self._strikes(pos, dt)
        self._doubt = None
        if self.check_touch and not self.trust_heights and stories is not None:
            groups = get_active_groups(opts)
            self._doubt = height_doubt(pos)
            self._group = np.array([GROUP_NAMES.index(g) for g, js in groups.items() for j in js if j < len(pos)])
        if stories is not None and self.shared is not None:
            if getattr(self, '_landing', None) is None:
                self._landing = LandingPush()
            if self.sliding:
                self._passing(dt)
            self.push = self._landing.step(self.shared.fixed.com[1], 1.0 - stories[0], dt,
                                           *(self._slant(stories, dt) if self.sliding else ()))
            # no caution after impacts, no filling in for lag, no smoothing: the model does those jobs
            sb = replace(sb or SupportBalanceOptions(), impact_caution=0.0, fill_half=1e6, load_tau=1e-6)
        return super().process_frame(pos, com, com_vel, com_acc, floor_height, dt, opts, surface_dists=surface_dists,
                                     sb=sb, stories=stories, **k)


class LandingSMPLProcessor(SMPLProcessor):
    """SMPLProcessor whose load estimator and shared body are the ones above."""
    check_touch = True
    real_shoulders = True
    trust_heights = False
    trunk_contacts = True
    foot_ends = True
    foot_width = True
    calm_balance = True
    middle_split = True
    rebound = True
    sliding = True
    spot_calibration = True
    _off_pose = None             # how far the last frame was from the calibration pose
    _shoulders_now = False       # does skeleton_offsets have them at the moment

    def _compute_skeleton_offsets(self):
        offsets = super()._compute_skeleton_offsets()
        if self._shoulders_now and self.use_s_curve_spine and isinstance(self.limb_data, dict) \
                and 'offsets' in self.limb_data:
            chain = [3, 6, 9]
            offsets[[13, 14]] += self.limb_data['offsets'][chain].sum(0) - offsets[chain].sum(0)
        return offsets

    @property
    def _shared_body(self):
        return self.__dict__.get('_landing_body')

    @_shared_body.setter
    def _shared_body(self, made):
        if self.check_touch and type(made) is SharedBodyModel:
            made.__class__ = TouchSharedBody
            made.rebound, made.sliding = self.rebound, self.sliding
            made.adopt()
        self.__dict__['_landing_body'] = made

    @property
    def _support_estimator(self):
        return self.__dict__.get('_landing_estimator')

    @_support_estimator.setter
    def _support_estimator(self, made):
        if type(made) is SupportBalanceEstimator:
            made.__class__ = LandingSupportEstimator
            made.check_touch, made.trust_heights = self.check_touch, self.trust_heights
            made.foot_ends, made.foot_width = self.foot_ends, self.foot_width
            made.calm_balance, made.middle_split = self.calm_balance, self.middle_split
            made.sliding = self.sliding
        self.__dict__['_landing_estimator'] = made

    @property
    def _inferred_floor_height(self):
        fixed = self.__dict__.get('_fixed_floor')
        return self.__dict__.get('_moving_floor') if fixed is None else fixed

    @_inferred_floor_height.setter
    def _inferred_floor_height(self, height):
        self.__dict__['_moving_floor'] = height

    def process_frame(self, pose_data, trans_data, options, effort_pose_data=None):
        if self.spot_calibration and options.contact_method == 'shared_body':
            off, before = off_calibration(pose_data, options), self._off_pose
            if off is not None:
                self._off_pose = off
                if before is not None and before > NOT_YET and off < CALIBRATED:
                    self._start_afresh()
                    # the first frame only fills the memories and has no load yet, so this one is given twice
                    self._process(pose_data, trans_data, options, effort_pose_data)
        return self._process(pose_data, trans_data, options, effort_pose_data)

    def _start_afresh(self):
        """Forget everything remembered from earlier frames, not what belongs to the body or to the count of noise."""
        body = ('_off_pose', '_hip_body', '_hip_skin', '_trunk_skin', '_skin_part', '_skin_from_joint', '_skin_joints',
                '_skin_parents', '_skin_groups', '_shoulders_now', 'noise_stats')
        kept = {k: self.__dict__[k] for k in body if k in self.__dict__}
        self.reset_physics_state()
        self.__dict__.update(kept)

    def _process(self, pose_data, trans_data, options, effort_pose_data):
        one_floor = self.check_touch and options.contact_method == 'shared_body'
        self._fixed_floor = float(options.floor_height) if one_floor else None
        if self._shoulders_now != (one_floor and self.real_shoulders):
            self._shoulders_now = not self._shoulders_now
            self.skeleton_offsets = self._compute_skeleton_offsets()
        result = super().process_frame(pose_data, trans_data, options, effort_pose_data)
        self.contact_places = self._places() if one_floor else None
        return result

    def _places(self):
        """Each contact point put on the skin below it, (30, 3), y up.  Of the body as it came in, without the
        corrections of the shared body model, because that is the body being drawn."""
        shared = self._shared_body
        if shared is None or shared.surface is None:
            return None
        points = np.array(shared.raw.H[-1])
        points[26:28] = points[22:24]                                # fingertips are not kept there: use the hands
        skin = self._skin_now(points)
        for j, p in enumerate(points):
            under = np.empty(0)
            if skin is not None:
                own = skin[self._skin_groups[j]]
                under = own[np.hypot(own[:, 0] - p[0], own[:, 2] - p[2]) < UNDER, 1]
            # no skin of its own straight below, as for the head when upright: the usual distance
            p[1] = under.min() if len(under) and under.min() < p[1] else p[1] - shared.surface[j]
        return points

    def _skin_now(self, points):
        """The skin with each part moved rigidly by its own joint, or None.  Moves points onto the drawn body: the
        torque skeleton has its own spine curve, and the arms, which hang from it, sit 3-4 cm off the drawn ones."""
        if self._hips() is None:
            return None
        turns = self._shared_body.raw.gl                             # not _prev_global_rots: those are corrected
        drawn = points[:22].copy()
        for j in range(1, 22):
            up = self._skin_parents[j]
            drawn[j] = drawn[up] + turns[up] @ (self._skin_joints[j] - self._skin_joints[up])
        moved = drawn - points[:22]
        points[:22] = drawn
        points[22:] += moved[[20, 21, 7, 8, 20, 21, 7, 8]]           # hands, toes, fingertips, heels
        return points[self._skin_part] + np.einsum('vij,vj->vi', turns[self._skin_part], self._skin_from_joint)

    def _hips(self):
        """Thigh rotations and the skin around each hip (m from the joint, as in the rest pose), or None."""
        if self.__dict__.get('_hip_body') is not self.limb_data:
            self._hip_body, self._hip_skin, self._trunk_skin = self.limb_data, None, []
            path = self.model_path or os.path.dirname(os.path.abspath(__file__))
            try:
                model = _get_cached_smplx_model(path, smplh_gender_tag(self.gender, path))
                betas = torch.zeros(1, 10)
                b = torch.tensor(np.ravel(self.betas)[:10], dtype=torch.float32)
                betas[0, :len(b)] = b
                body = model(betas=betas)
                v, J = body.vertices[0].detach().cpu().numpy(), body.joints[0].detach().cpu().numpy()
                w = model.lbs_weights.detach().cpu().numpy()
                skin = [v[w[:, j] > .3] - J[j] for j in (1, 2)]
                self._hip_skin = [s[np.abs(s[:, 1]) < AROUND_HIP] for s in skin]
                part = w.argmax(1)                                   # fingers move with the wrist
                part[part >= 37], part[(part >= 22) & (part < 37)] = 21, 20
                self._skin_part, self._skin_from_joint = part, v - J[part]
                self._skin_joints, self._skin_parents = J[:22], model.parents.detach().cpu().numpy()[:22].astype(int)
                chest = np.isin(part, (9, 13, 14))                   # the collars lie on the ribs
                self._trunk_skin = [(9, v[chest] - J[9])]
                for j in (16, 17):
                    own = v[np.isin(part, (j, j - 3))] - J[j]        # upper arm and collar
                    self._trunk_skin.append((j, own[np.linalg.norm(own, axis=1) < AROUND_SHOULDER]))
                foot = {j: side for side in ((7, 10, 24, 28), (8, 11, 25, 29)) for j in side}
                hand = {22: (20,), 26: (20,), 23: (21,), 27: (21,)}
                trunk = {9: (9, 13, 14), 16: (16, 13), 17: (17, 14)}
                own = {**foot, **hand, **trunk}
                self._skin_groups = [np.flatnonzero(np.isin(part, own.get(j, (j,)))) for j in range(30)]
            except Exception as e:
                print(f'smpl_torque_landing: no skin model for the hips ({e}); using boxes')
        turns = getattr(self, '_prev_global_rots', None)
        if self._hip_skin is None or turns is None:
            return None
        turns = turns[0] if turns.ndim == 4 else turns
        return [(turns[j], s) for j, s in zip((1, 2), self._hip_skin)]

    def _trunk(self):
        """[(joint, rotation, skin)] for chest and shoulders; call after _hips.  None without a body model."""
        turns = getattr(self, '_prev_global_rots', None)
        if turns is None or not self._trunk_skin:
            return None
        turns = turns[0] if turns.ndim == 4 else turns
        return [(j, turns[j], s) for j, s in self._trunk_skin]

    def _compute_probabilistic_contacts_logodds(self, *a, **k):
        # the estimator is made inside this call on its first frame; from the next one on it knows the body
        if self._support_estimator is not None:
            self._support_estimator.shared = getattr(self, '_shared_body', None)
            hips = self._hips() if self.check_touch and self._shared_body is not None else None
            self._support_estimator.hips = hips
            self._support_estimator.trunk = self._trunk() if hips is not None and self.trunk_contacts else None
        return super()._compute_probabilistic_contacts_logodds(*a, **k)


class RemoteLandingSMPLProcessor(RemoteSMPLProcessor):
    """The same in a worker process."""
    snapshot_after = {'process_frame': (
        RemoteSMPLProcessor.snapshot_after['process_frame'][0] + ('contact_places',),
        RemoteSMPLProcessor.snapshot_after['process_frame'][1])}

    def __init__(self, **processor_kwargs):
        RemoteObject.__init__(self, 'dpg_system.smpl_torque_landing:LandingSMPLProcessor', **processor_kwargs)
