"""
Support-first floor contact ('support_balance').

The log-odds methods ask of each limb alone "is this touching the floor?" and
let the total load fall out of the answers, so a root-height error that moves
both feet together reads as both feet lifting, and body weight disappears.

Here the two questions are separated:

  1. How much support does the body need?  Newton: body mass x (g + vertical
     acceleration of the centre of mass), from a short causal fit.  Free fall
     is simply this going to zero; a landing takes it above body weight.
  2. Who provides it?  Non-negative loads on the candidate joints which add up
     to that total and balance the body, preferring joints that the log-odds
     evidence favours, that are close to the body's OWN lowest surface, and
     that are not travelling relative to the stillest candidate.  Those last
     two are relative measures, so an error in root position cancels.

The log-odds estimator is used unchanged for the evidence, but with its
free-fall test fed the fitted acceleration instead of a single raw frame.

'shared_body' (contact_shared_body.py) uses the same two steps, but its stories
say what the feet are doing, and the sideways balance uses its estimate of the
body's own acceleration, with tracker error already taken out.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from dpg_system.contact_logodds import (
    LogOddsContactEstimator, PRIMARY_GROUPS, ALL_GROUPS)

G = 9.81
LEFT_FOOT, RIGHT_FOOT = (7, 10, 24, 28), (8, 11, 25, 29)


def _foot_side(joints):
    """0 for a group on the left foot, 1 for the right, None for anything else."""
    for side, foot in enumerate((LEFT_FOOT, RIGHT_FOOT)):
        if any(j in foot for j in joints):
            return side
    return None


@dataclass
class SupportBalanceOptions:
    support_window_ms: float = 60.0   # causal fit for the vertical support needed
    balance_window_ms: float = 120.0  # causal fit for the horizontal acceleration
    max_support: float = 4.0          # x body weight
    fill_half: float = 0.35           # support level at which evidence half fills in for lag
    height_scale: float = 0.08        # m above the body's lowest surface
    speed_scale: float = 0.20         # m/s faster than the stillest candidate
    speed_power: float = 4.0          # how sharply travel rules a joint out
    speed_tau: float = 0.015          # s, smoothing of the joint speeds
    evidence_power: float = 1.0       # weight given to the log-odds evidence
    evidence_floor: float = 0.03      # no joint near the floor is ever ruled out
    balance_scale: float = 0.15       # m of balance error traded against plausibility
    # Weight given to a joint that is not a believable carrier goes unassigned
    # rather than to someone else, so the loads need not add up to the need.
    doubt_speed: float = 0.0          # m/s in the room at which belief halves; 0 = off
    doubt_evidence: float = 0.0       # 0-1, how much missing contact evidence costs
    load_tau: float = 0.015           # s, smoothing of the total load
    share_tau: float = 0.015          # s, smoothing of how it is shared out
    # The root tracker stands off the body on a belt and rings after a hard
    # contact, at a rate that changes with belt tightness.  For a while after
    # an impact, as far as contact stays confident, the support estimate leans
    # on a longer fit, which averages ringing of any rate.  0 = off.
    impact_caution: float = 0.5
    caution_window_ms: float = 160.0  # the longer fit
    caution_delay_ms: float = 80.0    # leaves the impact itself alone
    caution_tau: float = 0.25         # s, how long the caution lasts
    takeoff_speed: float = 0.5        # m/s upward at which caution is half released:
                                      # a jump needs it, ringing seldom reaches it


class SupportBalanceEstimator:

    def __init__(self, framerate, total_mass_kg, frame_evaluator=None):
        self.total_mass = total_mass_kg
        self.evidence = LogOddsContactEstimator(
            framerate=framerate, total_mass_kg=total_mass_kg,
            frame_evaluator=frame_evaluator)
        self._com = deque()
        self._prev_pos = None
        self._vel = None
        self._total = None
        self._share = None
        self._kernels = {}
        self._impact = 0.0            # recent hard contact, 0..1, dying away
        self._impact_past = deque()
        self._confidence = 0.0
        self.support_needed = 1.0     # last frame, x body weight (diagnostic)

    @property
    def structural_stream(self):
        return self.evidence.structural_stream

    def _acceleration(self, window_ms, dt):
        """Acceleration of a quadratic fitted to the last window of CoM."""
        n = max(5, int(round(window_ms / 1000.0 / dt)))
        if len(self._com) < n:
            return np.zeros(3)
        key = (n, dt)
        if key not in self._kernels:
            t = np.arange(n) * dt
            basis = np.stack([np.ones(n), t, t * t], axis=1)
            self._kernels[key] = 2.0 * np.linalg.pinv(basis)[2]
        return self._kernels[key] @ np.array(list(self._com)[-n:])

    @staticmethod
    def _share_by_story(stories, A, b, side, weight, near, evidence, sb):
        """Who carries under each story, averaged by how far each is believed.
        If nothing holds the body nobody carries, so shares may add up to less
        than one: the rest of the need stays unassigned."""
        share = np.zeros(len(side))
        A = A.copy()
        for story, down in ((1, (0,)), (2, (1,)), (3, (0, 1)), (4, ())):
            if stories[story] < 1e-3:
                continue
            carries = np.isin(side, down)
            w = np.where(side < 0, weight,
                         np.where(carries, (1.0 + sb.evidence_floor) * near + 1e-4, 1e-6))
            A[3:] = np.diag(0.35 / np.sqrt(w))
            x, _ = nnls(A, b)
            x[(side >= 0) & ~carries] = 0.0
            believed = stories[story]
            if story == 4:            # something else: only as far as it is seen to touch
                x = x * np.clip(evidence / 0.5, 0.0, 1.0)
                believed *= min(1.0, float(evidence[side < 0].max(initial=0.0)) / 0.5)
            share += believed * x / max(x.sum(), 1e-9)
        return share

    def process_frame(self, pos, com, com_vel, com_acc, floor_height, dt, opts,
                      surface_dists=None, gravity_torque_vecs=None, sb=None,
                      stories=None, body_acc=None, share_stories=None):
        """stories: chances that the body is held by (nothing, left foot, right
        foot, both, something else); body_acc: its acceleration, cleaned of
        tracker error.  Both come from SharedBodyModel; None = work them out here.
        share_stories: the same chances as used for sharing the weight only."""
        sb = sb or SupportBalanceOptions()
        up = opts.up_axis
        plane = [0, 2] if up == 1 else [0, 1]

        # --- 1. how much support ---
        self._com.append(np.array(com, dtype=float))
        longest = max(5, int(round(max(sb.support_window_ms, sb.balance_window_ms,
                                        sb.caution_window_ms)
                                   / 1000.0 / dt)))
        while len(self._com) > longest:
            self._com.popleft()
        a_up = self._acceleration(sb.support_window_ms, dt)[up]
        self._impact = max(self._impact * np.exp(-dt / sb.caution_tau),
                           float(np.clip(2.0 * a_up / G, 0.0, 1.0)))
        self._impact_past.append(self._impact)
        while len(self._impact_past) > 1 + int(round(sb.caution_delay_ms / 1000.0 / dt)):
            self._impact_past.popleft()
        if sb.impact_caution > 0:
            n = min(len(self._com), max(2, int(round(sb.support_window_ms / 1000.0 / dt))))
            rising = max(0.0, (self._com[-1][up] - self._com[-n][up]) / (max(n - 1, 1) * dt))
            caution = min(1.0, sb.impact_caution * self._impact_past[0] * self._confidence)
            caution /= 1.0 + (rising / sb.takeoff_speed) ** 4
            a_up += caution * (self._acceleration(sb.caution_window_ms, dt)[up] - a_up)
        if body_acc is None:
            a_hz = self._acceleration(sb.balance_window_ms, dt)[plane]
        else:
            a_hz = np.asarray(body_acc)[plane]
        need = float(np.clip(1.0 + a_up / G, 0.0, sb.max_support))

        fitted_acc = np.zeros(3)
        fitted_acc[up] = a_up
        result = self.evidence.process_frame(
            pos, com, com_vel, com_acc, floor_height, dt, opts,
            raw_com_acc=fitted_acc, surface_dists=surface_dists,
            gravity_torque_vecs=gravity_torque_vecs)

        if stories is not None:
            feet_down = np.array([stories[1] + stories[3], stories[2] + stories[3]])
            for g in result.intensity:
                side = _foot_side(ALL_GROUPS.get(g, ()))
                if side is not None:
                    result.intensity[g] = float(feet_down[side])

        # The fit lags by about half its window, so a landing arrives late and
        # noise makes brief dips.  Confident contact fills those in, except
        # where the body is plainly falling.
        confidence = self._confidence = max(result.intensity.values(), default=0.0)
        if need < 1.0:
            valve = need ** 2 / (need ** 2 + sb.fill_half ** 2)
            need += (1.0 - need) * confidence * valve
        self.support_needed = need

        # --- 2. who provides it ---
        groups = ALL_GROUPS if opts.enable_body_contacts else PRIMARY_GROUPS
        J = pos.shape[0]
        points = [(g, j) for g, js in groups.items() for j in js if j < J]
        joints = np.array([j for _, j in points])
        evidence = np.array([result.intensity.get(g, 0.0) for g, _ in points])

        if self._prev_pos is None:
            self._vel = np.zeros((J, 3))
        else:
            v = (pos - self._prev_pos) / dt
            self._vel += (1.0 - np.exp(-dt / sb.speed_tau)) * (v - self._vel)
        self._prev_pos = pos.copy()

        surface = pos[joints, up].astype(float)
        if surface_dists is not None:
            surface = surface - surface_dists[joints]
        height = surface - surface.min()
        near = np.exp(-(height / sb.height_scale) ** 2)
        # speed relative to the stillest joint that could be holding the body
        speeds = np.linalg.norm(
            self._vel[joints][:, None] - self._vel[joints][None], axis=2)
        absolute = np.linalg.norm(self._vel[joints], axis=1)
        still = int(np.argmin(absolute + 2.0 * (1.0 - near)))
        settled = 1.0 / (1.0 + (speeds[:, still] / sb.speed_scale) ** sb.speed_power)

        if stories is not None:       # a foot may carry while it slides
            side = np.array([0 if j in LEFT_FOOT else 1 if j in RIGHT_FOOT else -1 for j in joints])
            settled = np.where(side >= 0, 1.0, settled)

        weight = (evidence + sb.evidence_floor) ** sb.evidence_power * near * settled + 1e-4

        h = max(float(com[up] - floor_height), 0.05)
        balance = com[plane] - h / max(G + a_up, 4.0) * a_hz
        arms = (pos[joints][:, plane] - balance).T / sb.balance_scale
        A = np.vstack([np.full(len(joints), 30.0), arms,
                       np.diag(0.35 / np.sqrt(weight))])
        b = np.zeros(len(A))
        b[0] = 30.0
        if stories is None:
            share, _ = nnls(A, b)
            share /= max(share.sum(), 1e-9)
        else:
            share = self._share_by_story(stories if share_stories is None else share_stories,
                                         A, b, side, weight, near, evidence, sb)
        if sb.doubt_speed > 0:
            doubt = (absolute / sb.doubt_speed) ** 4
            if stories is not None:
                doubt = np.where(side >= 0, 0.0, doubt)
            share = share / (1.0 + doubt)
        if sb.doubt_evidence > 0:
            share = share * (1.0 - sb.doubt_evidence
                             * (1.0 - np.minimum(evidence / 0.5, 1.0)))

        # The total has to follow a landing; who carries it changes more slowly.
        per_joint = np.zeros(J)
        np.add.at(per_joint, joints, share)
        if self._share is None:
            self._share, self._total = per_joint, need
        else:
            self._share = self._share + (1.0 - np.exp(-dt / sb.share_tau)) * (per_joint - self._share)
            self._total += (1.0 - np.exp(-dt / sb.load_tau)) * (need - self._total)
        result.pressure_array = self._share * self._total * self.total_mass
        return result
