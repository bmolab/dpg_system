# SMPL Torque Pipeline — Investigation & Refinement Notes

Working notes for the long-running project of validating, challenging, and
improving the `smpl_torque` pipeline (torque, effort, floor contact, ZMP,
log-odds) by examining specific frame ranges of specific SMPL motion-capture
files.

This document is **the single source of truth across sessions** for this
project. Update it as we go.

## Goal

Build a body of validated understanding of the pipeline's behavior. For a
user-supplied (file, frame-range, question) tuple, run targeted diagnostics,
decide whether the pipeline's output is correct, and — when it isn't — find
the root cause and improve the code. Each investigation should leave the
codebase or our understanding measurably better.

## How a session works

The loop is:

1. **User names a case.** "In file X, at frames A–B, the right knee torque
   looks too high during the foot plant. Is it right?"
2. **Pick or write a diagnostic.** Use the existing `TESTS` registry in
   `muscle_activation_tester.py`, or add a new test function that exposes
   the specific internals the question needs.
3. **Run it.** Capture relevant per-frame numbers (torques, contact forces,
   surface distances, log-odds, CoM, ZMP).
4. **Judge.** Is the output physically plausible? Compare against expected
   behavior (kinematic intuition, equivalent simpler model, prior validated
   cases).
5. **If wrong, drill down.** Inspect the underlying signals along the path
   from input → output: pose smoothing → world_pos → CoM/velocity → contact
   detection → forces → dynamic torques.
6. **Decide action.** Code fix, threshold change, "this is correct and our
   intuition was wrong," or "need more data — investigate further."
7. **Log it below.** Even null results are useful — they tell us a
   behavior was checked and validated.

## Diagnostic harness reference

**Template / canonical entry point:**
`dpg_system/logodds_evaluator/muscle_activation_tester.py`

This script is the model for all pipeline investigation. It:
- Loads an NPZ, makes a `SMPLProcessor` with the canonical option set
  (matching the live `smpl_torque` node's defaults).
- Runs `process_frame` in streaming mode (no batch shortcuts) so the
  pipeline behaves identically to live patches.
- Exposes per-frame internals via `processor.last_world_pos`,
  `_inferred_floor_height`, `_prev_com_for_stability`, `_logodds_result`,
  `contact_pressure`, `_frame_eval_result`, `_joint_surface_extents`,
  `_joint_surface_min_dists`, `_prev_global_rots`, `_logodds_estimator`.

**Existing test modes** (extend or write new ones):
- `torque_jitter` — frame-to-frame torque vector magnitude jitter.
- `body_contact` — body-contact gating: CoM height, surface distances,
  per-joint intensities.
- `zmp_pipeline` — ZMP decomposition: position vs. acceleration noise.
- `pressure` — per-joint contact pressure (kg equivalent).
- `logodds_streams` — per-stream log-odds increments per group.
- `coherence_gated` — prototype: coherence+envelope-gated lift of the
  adaptive-effort `alpha_max` cap vs canonical, referenced to pre-EMA
  torque. Re-implements the EMA in-tester (bit-exact to the processor —
  see sanity line) so `alpha_max` gating can be tried without touching
  `smpl_processor.py`. Kinematic gate helper: `_arm_kinematic_gate`.

**When to add a new test:** if a question needs internals not exposed by
the existing tests. Keep new tests in the same file under the `TESTS`
registry so they're invocable as `python muscle_activation_tester.py
--test <name>`.

## Where we left off

_(Update at end of each session — one short paragraph)_

- **2026-07-11 (live responsiveness + asymmetric gate EMA):** User live-tested
  the gate on popping_1 in the smpl_torque node: gate fires, subtle at
  strength 1, clear at 8-16, and engaging the front-end CRUSHED the gate
  peaks. Diagnosed (quantified, frames 500-1000, R_shoulder exemplar):
  (1) node runs `smooth_input_window=0` (RAW pose), so the front-end —
  calibrated to REPLACE the detector-legacy MA-5 — instead ADDS smoothing in
  live use and can only pull peaks down (raw pk 63.2, gate-only s8 90.1,
  fe s8 31.8). (2) strength>1 saturates the 3-valve product against the
  [0,1] clamp → near-binary gate; that's why 8-16 feels qualitatively
  different (and hints valve thresholds are too shallow for this material if
  binary is what feels right). (3) the symmetric 25 ms gate EMA opens the
  cutoff only AFTER a 1-2 frame pop's energy has passed. ADDED asymmetric
  attack/release gate EMA (`coherence_gate_attack_ms`/`_release_ms`, default
  -1 = symmetric fallback, byte-identical — verified by exact reproduction of
  all pre-edit configs) + exposed both on the node. Results (R_shoulder pk):
  fe s8 sym 31.8 → asym(5/50) 50.4; with cutoff_hi=40 → 79.9 (above raw,
  near gate-only 90.1). Eyes_Japan nail re-check (takiguchi 250 fps + aita
  120 fps): shipped config (s1, 4/18) with asym = numerically identical to
  symmetric (gate never opens on quiet) → NO regression; aggressive combo
  (s8+hi40+asym) reintroduces small isolated transients on takiguchi
  (L_elbow pk 3.5→9.5, 3 frames) — cause is s8 saturating marginal gate
  flickers × wide cutoff, not the asymmetry. Also: popping elbow/wrist pk in
  the s8+hi40+asym config EXCEED gate-only raw-pose peaks (L_elbow 30.3 vs
  18.3) → some OEF slew-artifact energy in the aggressive config's peaks.
  Live guidance: clean input → gate-only high strength; front-end live →
  asym 5/50 + moderate cutoff_hi (~25-30), keep strength moderate. OPEN:
  scratchpad tests (live_config_compare / nail_transient_check) not yet
  folded into muscle_activation_tester TESTS.
  SAME-DAY FOLLOW-UP — Hill sharpening replaces strength saturation:
  added `coherence_gate_hill_n` (0=off, legacy path byte-identical) +
  `coherence_gate_hill_p50` — Hill valve on the 3-valve product,
  gate = p^n/(p^n+p50^n), applied before strength/clamp. Rationale: real
  pops yield product ~0.3-0.5, quiet flicker ~0.01-0.12; strength 8 is a
  linear clamp fully open at 0.125 (passes the biggest flickers), Hill
  n=3/p50=0.15 maps 0.4→0.95 but 0.1→0.23. VALIDATED on popping_1
  (gate-only asym: hill s1 pk 92.7 ≈ s8's 96.4, ambient gate duty 0.20 vs
  0.28) and takiguchi nail 250 fps (fe asym hi40: L_elbow transient pk
  9.5→4.7, excess 6.9→2.2, flagged frames 3→1, gate_mn 0.013→0.003; aita
  unchanged). Same responsiveness, ~3× less quiet-material artifact →
  Hill n=3, p50=0.15, strength=1 is the recommended decisive-gate config.
  ALSO exposed on the smpl_torque node: hill_n, hill_p50, and all six
  valve thresholds (coh/env/abs lo-hi) — previously processor-only.
  REMAINING: fe+cutoff_hi 40 configs still carry some OEF slew energy in
  elbow/wrist peaks (popping L_elbow ~30 vs gate-only 18) regardless of
  hill vs s8 — inherent to wide-cutoff slew after fast attack; prefer
  cutoff_hi 25-30 live if wrist/elbow flicker visible.
  NODE DEFAULTS updated to the live config (hill_n=3, p50=0.15, strength 1,
  attack/release 5/50 ms, cutoff_hi 30); masters still default OFF, and
  SMPLProcessingOptions dataclass defaults stay conservative (hill 0,
  symmetric EMA, cutoff_hi 18) so the detector pipeline is untouched.
  TRANS DECOUPLED (same day): David clarified the trans sensor is a
  body-mounted projecting mass that flops in extreme (esp. vertical)
  movement — trans noise is worst exactly when the gate is open, and trans
  tolerates filtering far better than pose. So trans filtering must be
  fixed, separate from pose, and NEVER gate-driven. Added
  `smooth_trans_window_ms` (ms-denominated → fps-scaled; 0 = legacy: trans
  follows smooth_input_window / adaptive_frontend_trans_window; >0
  supersedes both, streaming + batch; split pose/trans ring buffers).
  Processor default 0 → verified byte-identical (max Δ = 0.0 exactly over
  400 popping_1 frames). Node default 50 ms so live patches protect trans
  out of the box. Effect profile at 50 ms as intended: pelvis/hips/knees
  torque shifts (pelvis meanΔ ~20 Nm — trans noise leaving root dynamics/
  contact), arms untouched (meanΔ 0.37 Nm). Also fps-fixes the old 5-frame
  fe trans window (was 20 ms at 250 fps). NOTE batch mode: pre-existing
  crash (unrelated to this change, verified on pure legacy options) —
  multi-frame process_frame with the canonical contact config dies at
  `_global_rot_mats` broadcast (smpl_processor.py ~7505, streaming-only
  assumption in world-frame dynamics); adds detail to open issue (e).

- **2026-07-06 (audit + 3 fixes):** Fresh audit of the adaptive-front-end
  work. APPLIED 3 quick fixes: (1) trans was left UNSMOOTHED by the candidate
  config (MA block gated by `win>=2`, but `smooth_input_window=0`) — now forces
  a trans MA via `adaptive_frontend_trans_window` (default 5) when the OEF
  replaces pose smoothing; this drops Subject10 f1137 recovery 21.3→16.0 (the
  previous value was inflated by raw-trans noise into CoM/contact — 16.0 is the
  correct number). (2) clamp gate to [0,1] (strength>1 would push alpha_max>1 /
  cutoffs>cutoff_hi). (4) VERIFIED `frontend_overrides` genuinely engage inside
  `analyze_file` via a process_frame spy: detector-internal torque changes on
  845/846 frames (max 217 Nm) while report metrics stay byte-identical — the
  clean-regression guarantee is now proven, not assumed. Default-off still
  byte-identical.
  OPEN ISSUES FLAGGED (not yet fixed), priority order:
  HIGH — (a) everything downstream of the pose is unvalidated (contact, ZMP,
  logodds, balance, render, LEG gates during footwork); only arm torque tested.
  (b) [RESOLVED 2026-07-06] clean-section torque distribution shift. Two parts:
  fix-1 (trans smoothing) removed the gross RMS gap; then CALIBRATED cutoff_lo
  1→4 Hz + cutoff_hi 12→18 Hz against legacy (5,7) quiet/clean-moving stats.
  Result on a Subj13 clean-moving segment: RMS adp/leg=1.01, jitter adp/leg=1.05
  (was ~0.80 at cutoff_lo=1); glitch still suppressed (−0.06); Subject10 burst
  peak 19.0 >= legacy 17.6 (recovery preserved). Fundamental limit found:
  single-pole OEF can't match BOTH legacy jitter AND legacy 1-frame-glitch
  rejection (boxcar MA rejects impulses harder at matched passband) — cutoff_lo
  >6 Hz starts leaking glitches, so 4 Hz is the jitter-match/glitch-safe knee.
  cutoff_hi paired at 18 to hold recovery above legacy with the higher baseline.
  MED — (c) [RESOLVED 2026-07-06] state reset. reset_physics_state now fully
  restores a fresh processor via a SNAPSHOT approach: __init__ records
  `_init_attr_snapshot = frozenset(self.__dict__)` after fresh init, and reset
  deletes every attribute created since (all per-frame streaming state re-inits
  lazily). Verified max|reset-fresh|=0.00 (byte-identical) vs
  max|contaminated-fresh|=232 Nm without reset. This also fixed a PRE-EXISTING
  incompleteness — reset_physics_state never cleared prev_pose_q, CoM/gravity/
  prob-contact filters, or the world-kinematics rings, so calling it used to
  inject a ~1290 Nm frame-0 spike. WIRING GAP (still open): the smpl_torque
  node reuses the processor across same-framerate takes and never calls reset
  (execute() rebuilds only when framerate changes) → cross-take seam +
  (adaptive) normalization carryover. Seam is pre-existing for legacy; adaptive
  adds the longer-lived cumulative-mean channel. WIRING RESOLVED 2026-07-06:
  added a `reset_state` button input to the smpl_torque node (smpl_nodes.py,
  parallels reset_noise_stats) → `_reset_state` → processor.reset_physics_state().
  Being an input, it can be clicked or wired to an upstream new-take/load
  signal; user connects their take-loader to it. (d) cumulative-mean normalization is nonstationary-
  hostile (quiet-then-active files mis-scale; never stabilises for open-ended
  live perf) — a long-window EMA mean would be better; also the 0.5 deg/FRAME
  norm floor is fps-dependent (should be deg/s like abs_lo). (e) batch mode
  silently gets NO pose smoothing with the candidate config (OEF streaming-only
  + MA win=0). (f) segment teleports still open the gate (~29% of DanceDB
  flagged clusters at gate>0.3, some verified true teleports) — safe for
  training (excluded) but open for live viz; likely also amplifies post-impact
  soft-tissue ringing (impacts are real coordinated fast motion → gate opens,
  25ms closing lag lets 15-25Hz through sharpened). (g) axis-angle componentwise
  OEF filtering can flip near theta=pi with long (~30-frame) memory → transient.
  (h) frozen-collar SMPL fits → shoulder coherence min includes ~0 collar speed
  → shoulder gate never opens for that dataset.
  LOW — SMPL-X finger joints crushed at 1Hz (only first 24 get gate cutoffs);
  frontend_overrides setattr accepts typos silently; tester `coherence_gated`
  prototype gate now out of sync with shipped gate; L_shoulder adaptive peak
  overshoots raw ceiling at gate transitions; EMA-only mode (coherence_gate_
  enable without adaptive_frontend) not re-validated after the gate refactor;
  guard-band ~50-frame recommendation rests on ONE boundary (multi-boundary
  sweep not run).

- **2026-07-06 (campaign):** Started cross-AMASS regression campaign for the
  adaptive front-end (candidate list = 16 files across 3 buckets: noisy-quiet,
  problematic, clean; from `noise_results_lenses_2026_06_17` + `/AMASS`). The
  two hardest files each surfaced a tuning need: DanceDB Vasso_Tired (120 fps,
  low-energy) — cumulative-mean normalisation over-fired on absolutely-slow
  motion; Eyes_Japan nail (250 fps) — gate opened too briefly → isolated OEF
  transient spikes. Teleport safety otherwise held (jump-and-return teleports
  carry little torque, stay suppressed). FIXED both: (1) absolute speed floor
  (`coherence_gate_abs_lo/_hi`, deg/s, max-over-neighbourhood so proximal
  joints driven by distal motion pass); (2) fps-scaled envelope window
  (`_env_window_ms=50`) + gate temporal EMA (`_smooth_ms=25`). Re-test:
  Subject10 recovery preserved (f1137 0.3→21.3, glitch −0.05, regression 0),
  DanceDB gate_mn 0.10→0.02 (adaptive≈legacy, f1203 0.88→0.00), Eyes_Japan
  peaks tamed + quiet protected.
  CLEAN-REGRESSION TEST (the priority — clean training segments must not
  regress to noisy): ran the real detector `estimate_noise_torque.analyze_file`
  legacy vs adaptive (added a `frontend_overrides` hook, default None = no-op).
  Result: BYTE-IDENTICAL clean-segment metrics (noise_score, clean_fraction,
  clean_section_score, classification, n clean segments) on a clean file
  (Subj61), a noisy-quiet file (Subj13, despite a 112 Nm torque change), and
  the popping file (Subject10: 95% clean / 19 segments unchanged despite
  f1137 0.3→21.3). STRUCTURAL REASON: the detector's clean marking runs on
  raw-pose lenses (spike/corruption/teleport, estimate_noise_torque.py:1270),
  which the front-end cannot touch → the adaptive front-end can never change
  which sections are clean, only the torque output of clean sections (sharper
  only where the gate opens on real motion; on clean segments gate=0 →
  adaptive≈legacy).
  BREADTH BATCH DONE: 10 files total (clean / noisy-quiet / problematic,
  100-250 fps) through the detector legacy vs adaptive — ALL clean-segment
  metrics byte-identical, including tennis/scamper where the gate DOES open
  and torque DOES change. Clean-regression guarantee confirmed at breadth.
  Milestone: adaptive front-end implemented + switchable (default OFF, legacy
  byte-identical) + tuned on the two hardest files + proven safe for the
  training-data pipeline. OPEN (optional): abs_lo=400 may be too conservative
  for mid-range (400-1000 deg/s) gestures; live-viz spot-check of cutoff_hi
  overshoot at gate transitions.

- **2026-07-06:** Popping over-filtering investigation on Subject10
  (Shadow, 100 fps, genuine — no 2,2,1 cadence). Built + validated the
  `coherence_gated` prototype (in-tester EMA reconstruction bit-exact to
  the processor). Key finding: the adaptive-effort `alpha_max` cap is
  NOT the dominant filter for popping — it accounts for only ~4-8% of
  the attenuation; the **front-end smoothing windows**
  (`smooth_input_window=5`, `acc_smooth_window=7`, sized for 60 fps,
  running on a 100 fps file where a pop is 1-2 frames) do ~45%. The
  coherence+envelope gate is validated as SAFE and SELECTIVE (fires
  37-52% of popping frames, real recovery where coherence is high) but
  is currently pointed at the minor stage. SHIPPED the EMA gate into the
  processor opt-in (`coherence_gate_*`, default OFF, regression byte-
  identical; gate-on R_shoulder jitter +13%). NEXT (high-value, not yet
  done): apply the same gate to the front-end windows
  (`smooth_input_window`/`acc_smooth_window`) and/or fps-scale them —
  that stage holds ~45% of the popping attenuation vs the EMA's ~4%.

- **2026-07-06 (cont.):** Front-end gating. Ruled out an intermediate
  crossfade (heavy↔light of pose/accel): it can't recover, because a
  light derivative can't be reconstructed from a heavy history buffer
  (state continuity). Then reframed the target — verified f1137 is a
  REAL popping accent (clean ballistic ramp, ~10-frame torque burst
  peaking 106 Nm raw), NOT noise; canonical crushes it 27× AND phase-lags
  it ~4 frames. Global-light was ruled out too: on marker-based files
  (which have 1-frame optical glitches in quiet sections, unlike this
  clean IMU file) a large glitch leaks past light+EMA (+3.2 Nm) but heavy
  fully suppresses. So gating IS required. SHIPPED (per David's design)
  an **adaptive front-end filter** as a switchable opt-in
  (`adaptive_frontend`, default OFF → legacy byte-identical): one
  per-joint One Euro Filter on the pose whose cutoff is driven by the
  coherence gate (NOT by speed — speed can't tell glitch from accent).
  One recursive state → no dual pipeline, no state-continuity issue.
  Validated config `adaptive_frontend + coherence_gate +
  smooth_input=0 + acc_smooth=3`: f1137 0.3→19.1 (peak at the RIGHT
  frame), 50° glitch fully suppressed (excess −0.05 vs legacy −0.34),
  quiet +4%; region-wide peaks +2-3.3×, jitter +3-3.5×. NEXT: regression-
  test across noise types using the AMASS per-file/per-joint noise
  assessment at `dpg_system/noise_estimation/noise_results_lenses_2026_06_17/`
  (19 sub-datasets, `classification`/`glitch_fraction`/`joint_profiles`);
  AMASS files at `/Users/drokeby/dpg_system/AMASS`. Pick glitch-heavy
  (marker), sustained-noise, and clean files; tune cutoff_lo/hi + accSG.

- **2026-05-19:** Three changes applied in one session. (1) Upper-limb
  over-filtering fixed via effort-based threshold in
  `adaptive_effort_smooth`. (2) R_knee oscillation case (take 3 frames
  5492-5532) drove design of signal-change-aware alpha — median-of-K
  |Δeff| over a sliding window, combined with effort-blend via max.
  Spike-resistant by construction (a single-frame spike contributes 2
  large deltas out of K=5; median picks the 3rd, small, value). (3)
  Both fixes validated on diagnostic. Side finding: `acc_smooth_window`
  does negligible useful work when the EMA is active. Next: user to
  spot-check in live viz on both files; if knee shows pulsing-during-
  oscillation, design works; if user wanted sustained-activation
  visualization, separate magnitude-EMA approach needed.

## Investigations log

For each investigation, record file/range/question/finding/action.
Even null results matter — they document validated behaviors.

### Template

```
### <YYYY-MM-DD> — <one-line summary>
- File: <path>
- Frames: <start–end> (t=<...>s)
- Question: <what does the user want to know / challenge>
- Diagnostic(s) used: <test names / new test added>
- Observation: <relevant numbers>
- Judgement: CORRECT / INCORRECT / AMBIGUOUS
- Root cause (if INCORRECT): <where in the pipeline it goes wrong>
- Action: <code change / threshold change / no action — already correct / pending>
- Files touched: <if any>
```

### 2026-12-26 — How David actually marks landing/lifting, and first scores against his marks

**David's convention (his words, supersedes the weight wording for landing and lifting).** Lifting STARTS when the ankle begins to move
towards lifting; OFF is when the foot appears to leave, usually where the ankle/knee abruptly stops moving. Landing runs from contact until
the ankle (perhaps knee) stops softening to absorb it. Hard contact: one frame of landing, or straight off -> carrying. Foot position is
sometimes clearly unstable on hard landings. Consequences: inside landing/lifting the load can be anything, including full weight (push-off);
the landing/carrying and carrying/lifting edges are motion events, NOT weight edges. Score contact start (off -> landing/carrying) and contact
end (lifting/carrying -> off), and load in carrying/off/touching. A drop in weight at the start of lifting is not required.

**82 usable marks** (78 adjusted by him, 4 kept as painted; 13 clips open). 12 contact edges in the unannounced repeats all agree within 20 ms.

**The cues are in the data** (cues2.py, medians, all performers): ankle opening ~175 deg/s until he marks off, then ~0 within 20 ms and
reversing; ankle folding peaks 20 ms after contact and is over ~40 ms after his carrying mark; ankle opening and heel rise start ~40 ms before
his lifting mark. While carrying, both are ~0. Alone they are only moderate detectors (cues3.py, tuning performers, up to 30 ms after the
event): ankle stop at leaving .74, ankle fold at contact .72, ankle opening at start of lifting .76; strongest ankle stop within 20 ms of his
off mark 49% (chance ~24%). Value: ankle and knee angles do not depend on root position or heading, so they are independent evidence for the
shared-body model. Not a detector or gate.

**Both live methods against his marks** (score.py, 77 clips without repeats, contact = over .1 body; nothing tuned on them), old / support_balance:
contact start within 20 ms 8 / 33%, over 50 ms late 58 / 37%, middle 70 / 40 ms late; contact end within 20 ms 16 / 38%, over 50 ms late 47 / 13%,
middle 60 / 25 ms late; carrying but under .1 15 / 11%; off but over .1 17 / 9%; touching but over .3 32 / 20%; contact switching inside
carrying/off .65 / 1.16 a second; weight dropped again within .25 s of landing 35 / 42% (so the old method does it too; the earlier 3% vs 39%
came from automatic landings). 20 random clips: start within 20 ms 12 / 48%, end 15 / 35%, switching .65 / 1.73. Same direction on tuning and
test performers. Late, not early, is the shared fault: early contact over 50 ms is 2 / 0%.
Worst for support_balance: Moments 92, 58, 93, 29, 27. Shared-body model not scored yet (toe-tip heights to be removed first).

### 2026-12-26 (later) — Unseen weight split, swivels, both feet rising; shared-body model on David's marks

**David's notes.** He cannot always see how weight is split: a foot marked carrying may only be touching while the other holds everything.
Many ball/heel swivels; the weight probably lifts slightly for most, not all. Root and both feet rising without reason = root sensor error
and must be recognised as such.

**Scoring rule.** With both feet marked carrying, never fault the split, only the pair (is anyone holding the body?). Judge a single foot's
load only while the other is off. Recount, under .1 body, old / support_balance: sole support missed 13 / 3%; both carrying, a foot under .1
17 / 17% (not an error by itself); both together under .3 body 11 / 1%. So most of support_balance's "carrying but unloaded 11%" was unjudgeable.

**Swivels** (swivload.py, 186, Subjects in tricky.pkl, hindsight acceleration): weight the body needs falls from ~1.05 to .91 at the fastest turn, back to
1.0 after ~100 ms; under .8 in 39% (10% standing); at or over full weight in 35%. As David says: usually lighter, not always.

**Both feet rising** (rise.py, rise2.py, tuning performers): while one foot or more is marked carrying, the lower foot is over 3 cm above its lowest point of the last
.6 s in 23% of frames. With both feet carrying, 90% of the height movement is shared by both feet (50% if unrelated). Two kinds: pelvis rises with the feet
(Moments 93, 88, 22, 9: root too high) and feet rise as the pelvis sinks (50, 21: root does not follow the legs folding down). Telling it from
flight by vertical acceleration: separation .80, but only 4 flight clips, so unproven. Principle: rise + weight still needed = root error.

**Shared-body model** (mk4.py writes shared4.py; score4.py; 40 tuning clips; model scored on contact probability .5, methods on .1 body):
sole support missed old 11, support_balance 3, model 15 -> 11% without the toe tip; switching .59 / 1.26 / 2.37 -> 1.98 a second; contact start within 20 ms
8 / 40 / 60 -> 55%, over 50 ms late 57 / 37 / 12 -> 18%; end within 20 ms 11 / 40 / 51 -> 55%; off but held 23 / 10 / 12 -> 15%.
A looser vertical root error (four settings) did not help. Reason (why4.py): the misses are not the risen feet (9% missed when risen 3+ cm, 11% when
not) but moving planted feet: 4% missed under .2 m/s, 59% over .7; missed feet turn 3.6 rad/s against 1.4. It then believes "held by something
else" (.47) or falling (.28). NEXT: planted = one still point that may be heel or ball with the foot turning about it; "something else" only
when there is evidence for it. Held-back performers not looked at for the model.

### 2026-12-27 — The leg as a spring (David's question), skating as a glide: shared-body model on held-back performers

**David:** still points are unreliable because of skating; is the hip-knee-ankle spring behaviour in the model? It was not.

**Leg give and push-back** (spring.py): hip, knee, ankle angles, leg length, their speeds and changes of speed, both legs, past frames only, no root or
heading. A plain weighted sum fitted on David's carrying/off frames, each tuning performer judged by the other three. Separation .94 over all
frames (stillness .93, together .97). On hard frames (carrying foot over .4 m/s, off foot under 1.5; chosen by foot speed, which handicaps
stillness) .89 against .62. It is a learned pattern of leg motion, not an explicit spring with stiffness.
**Pivot:** the best point anywhere from heel to toe is no better than the stiller of heel and ball (.933, .928 vs .939), so kept simple.

**Model** (mk5.py -> shared5.py, score5.py, grid5.py, held5.py): leg + stillness evidence added to each story at .3 strength (frames are not independent);
planted-foot error glide .16 -> .24 m/s; "something else" rarer; switching rates counted from David's marks (the old fitted file was lost to
the temp clean-up). Per-frame random sliding fails outright (up to 99% of support lost): skating is a glide, not jitter. .054 ms a frame.
12 settings compared on the 44 tuning clips, then ONE look at the 45 held-back clips (S2, S5, S6, S10; 50 contact starts, 52 ends). Do not tune on these figures.

Held-back, old / support_balance / shared+legs: start within 20 ms 10 / 26 / 52%; start over 50 ms late 58 / 36 / 12%; end within 20 ms 21 / 38 / 58%;
end over 50 ms late 33 / 12 / 8%; sole support missed 12 / 2 / 3%; both down but neither held 2 / 0 / 2%; OFF BUT HELD 12 / 6 / 13%; switches a second .63 / .89 / 1.46.
Tuning clips, support_balance / shared+legs: 39 / 52, 38 / 23, 39 / 67, 16 / 9, 3 / 2, 1 / 1, 11 / 10, 1.28 / .81. So timing and support carry over; off-foot and flicker do not.
Off-but-held is Subjects 2 and 6 (contemporary; few edges there, 7 starts each), flicker is Subject 10 (popping, 3.99 a second).
Legs + stillness with NO body model on held-back: 48, 16, 44, 6, 2, 1, 11, 1.21, so much of the gain is the leg signal itself.
Not in the node. Still gives contact, not weight.

**Files:** the scratch folder is cleaned of files over 3 days old; caches and the corrected Subject 4 copies now live in contact_labels/work (git-ignored).

### 2026-12-27 (later) — Flicker and raised feet in the shared-body model

**Causes, from the tuning clips only.** Flicker: 44 of 48 isolated wrong switches drop a CARRYING foot for 10-40 ms (quartiles) during a jolt (foot
acceleration ~41 m/s2 against ~9 typical), the stomp-jolt case. Held raised feet: a planted foot's error had no practical limit, so a whole step
could be written off as sliding (Moment 84: 3.6 m/s, held 230 ms, though the leg evidence said off).

**Changes** (mk6/7/8.py -> shared8.py; score6-8.py, held_why.py, held8.py):
- up/down foot error separate from sideways skating (.05 vs .24 m/s);
- height above the other foot added to the leg evidence (no root error in it);
- foot motion trusted less in proportion to how hard the foot is being shaken (.01 m/s per m/s2, dying away over 50 ms; past frames only);
- a planted foot's error returns within ~.1 s instead of 1 s, so it stays a few cm.
Tried, no help: weakening leg evidence while shaken; less extra error for turning feet (helps alone, adds nothing with the bounded error).

Tuning clips (44), before -> after: switches .81 -> .38 a second; off but held 10 -> 8%, away from David's edges 5 -> 2%; sole support missed 2 -> 0%; start
within 20 ms 52 -> 56%, over 50 ms late 23 -> 21%; end within 20 ms 67 -> 68%, late 9 -> 9%.
SECOND look at the same 45 held-back clips, support_balance / before / now: switches .89 / 1.46 / .56; off but held 6 / 13 / 9%; sole support missed
2 / 3 / 2%; both down, neither held 0 / 2 / 0%; start within 20 ms 26 / 52 / 42%, late 36 / 12 / 20%; end within 20 ms 38 / 58 / 67%, late 12 / 8 / 4%.
Subject 10 switching 1.68 / 3.99 / 1.25. Subject 2 off but held 9 / 31 / 16%, Subject 6 1 / 21 / 12% (Moments 89, 59 worst).
So flicker and support are fixed, raised feet only partly, and some landing timing was paid for it (likely: a landing is itself a jolt; not
tested). 50 starts, 52 ends: one landing is 2 points. These clips have now been seen twice; new marks are needed for a clean final test.
.056 ms a frame. Offline only.

### 2026-12-27 (evening) — "A foot that has just landed hard cannot bounce off" (David)

**His point:** a hard contact makes a flicker-length bounce impossible, so removing flicker should cost no landing delay. Right in principle; it was never a
deliberate wait. Tested on tuning performers only (mk9.py -> shared9.py, score9.py, drops9.py; 44 clips + 76 hard landings in 12 whole-take
stretches found from the motion alone). Shortest whole contact in his tuning-clip marks: 130 ms (22 whole ones, clips are 1 s).
- WRONG guess withdrawn: the shake rule does not delay landings here. Without it 44% within 20 ms, with it 56%; hard landings caught +30 ms either way.
  Applying it only to a foot already down, or only in stories where the foot is down, makes landings later (38%). The held-back drop (52 -> 42%)
  is therefore unexplained; five landings.
- Leaving merely UNLIKELY just after landing: overpowered by the jolt (drops 17 -> 14%). Leaving RULED OUT, easing off smoothly around 80 ms: hard-landing drops
  17 -> 12% (old method 12, support_balance 40), switches .38 -> .34 a second, both down but neither held 1 -> 0%, landing and lift-off timing unchanged.
  60 to 130 ms all behave the same, so the value is not delicate.
- Ruling out alone, no shake rule: still 61% dropped (69% without either). Both are needed.
- When they happen (drops9.py): even with leaving ruled out, the remaining drops start ~30 ms after the landing is caught and last ~20 ms. So most likely
  they are not modelled bounces (those are blocked) but the model going back on whether the foot had landed at all: at the moment of catching it
  is only just over half sure. NEXT: count the jolt itself as evidence FOR a landing (the floor delivers it), so belief firms up at once.
Kept: shake rule always on + ruled out for 80 ms (stay=.08). The 80 ms is a clock, not yet the momentum the leg must absorb. Not run on held-back clips.

### 2026-12-27 (night) — The jolt as evidence of landing; 20 new clips for a clean last test

**Jolt as evidence** (hit10.py, tuning performers, each judged by the other three): how sharply a foot that was coming DOWN is stopped by an UPWARD push, more so when level
with the other foot; pose only, past frames, fades over 80 ms. 20 ms after a landing vs a shaken foot in mid-air: separation .87 (other sharp stops
.75). Added to the leg evidence, with landing frames also taught as "down". Before -> after: start over 50 ms late 21 -> 13%, within 20 ms 56 -> 59%;
hard landings dropped again 12 -> 8%, middle +30 -> +25 ms; switches .34 -> .32 a second; off but held 8 -> 9%; end within 20 ms 68 -> 68%.
Mid-air jolts called contact 2 -> 1% (192 frames, 21 clips). No popping among the tuning performers: that risk is only tested by Subject 10 in the last test.
Both changes are needed; either alone does little.

**Twenty new clips, Moments 107-126** (add20.py): 5 each from Subjects 2, 5, 6, 10; 8 landings, 8 random, 4 raised foot, chosen from motion only. Subjects 2 and 10
have no unused usable takes: at least 2.5 s from any earlier clip. Painted first, none blank. Tagged batch "final" in the meta. Backup: work/backup_1227.
**Last test fixed beforehand:** work/frozen10.pkl; run `final10.py final` once from contact_labels/work when they are marked. Do not tune on them.

### 2026-12-27 — RESULT of the frozen last test (Moments 107-126, run once; work/final10_result.txt)

David's reminder: lifting and landing cover the whole ankle gesture; no judgement of weight; touching vs support often undecidable. Scoring already respects both.

20 new clips, 31 starts, 29 ends, old / support_balance / shared-body: start within 20 ms 16 / 35 / 35%; over 50 ms late 52 / 26 / 35%; never 19 / 3 / 10%; end within 20 ms
7 / 34 / 41%; late 38 / 14 / 10%; sole support missed 8 / 3 / 1%; off but held 16 / 10 / 14%; switches .41 / .67 / .29 a second; mid-air jolts called contact 8% (tuning 1%).
**The landing-timing lead did NOT hold on fresh clips.** Flicker and support did. All 65 held-back clips (45 of them seen twice before), support_balance / shared: start within 20 ms 30 / 40%
(95% range of the difference -5 to +25 points), late 32 / 21%, never 5 / 10%; end 37 / 52% (-1 to +30); sole support missed 3 / 1%; off but held 8 / 12%; switches .83 / .42.

**Faults shown** (final_why.py, final_all.py): (1) Moment 124: a raised still foot 30 cm above the standing one, leg evidence clearly "off" (-6), yet "both down" reaches .88. The model
checks height only at the moment of landing and never requires two planted feet to be level. That is a hole in the physics. (2) David marked 6 contacts under .1 s (taps of
20-30 ms up): shared 2 of 6 starts within 20 ms, support_balance 0. "A landed foot cannot leave for 80 ms" is wrong for light taps; it should depend on how much the
foot has to stop. The earlier "shortest 130 ms" came from the tuning clips only.
These 20 clips are now spent as a clean test.

### 2026-12-27 — The two faults: uneven feet, and light taps

**David:** feet not reading level is plausibly the root sensor being rotated a little; height relative to the floor is rarely a reliable guide.

**Measured** (tilt11.py, tuning performers, both feet marked carrying): the feet differ by 2.8 cm (middle), 7.6 cm (90%), 26 cm (99%). It does NOT grow with their distance apart (middle 2.0
cm at .2-.35 m, 3.6 at .35-.5, 1.5 at .5-.8), so a tilted root is not the main source here; leg and foot angle error more likely (not tested).
**Fault 1, a raised still foot held** (mk11.py -> shared11.py): the feet are compared with each other every frame, never with the floor. Two planted feet may differ by a few cm with long
tails, plus 3 degrees of tilt; a free foot is usually above the one that holds the body. Soft evidence at .2 strength, no limit. Moment 124 held 330 -> 0 ms. 20 newest clips: off but held
14 -> 11%, end within 20 ms 41 -> 48%, switches .29 -> .23 a second. All 65: off but held away from his edges 6 -> 4%. 45 earlier: 12 -> 11%, switches .47 -> .51. Tuning clips: 9 -> 8%, .32 -> .38.
**Fault 2, taps:** "cannot leave for 80 ms" now eases off as the other foot is believed to hold the body. Nothing measured tells a tap from a landing by hardness (shake .34, i.e. taps are
shaken MORE; only 6 taps in 2 clips). Correct in principle, but it was NOT why taps linger. 20 taps under .1 s in the held-back clips: 2 missed; the model lasts 90 ms against his 35, held ~55 ms past his end.
Cause is how long shaking is remembered (taps11.py): 50 -> 20 ms cuts that to ~20 ms, but hard landings dropped again go 7 -> 18% and switches .38 -> .59. Kept at 50 ms. Real trade-off, unsolved.
Landing times on the 20 newest clips are unchanged by both fixes (35% within 20 ms). Current version: work/frozen11.pkl. None of these clips is a clean test any more.

### 2026-12-27 — ERROR LEDGER, first measurement (archive suit takes)

**Design agreed with David:** compare complete explanations each frame (feet down + body motion + the capture errors that requires). Physics binds the true body, not the measured one. Correct
slow errors, only distrust fast ones. Put errors at their source. Every error has a cost measured separately. **Slow corrections feed through to the torques** (his decision). Errors may
differ between sessions and, less often, between takes (his note), so learn per session with room to move per take. The contact-only prototype does not go into the node first.

**How** (ledger1.py collects, ledger2.py and ledger3.py analyse; work/ledger/raw.pkl): 251 windows of 20 s across 58 takes, 8 performers (each treated as one session), 5769 planted stretches found by
the shared-body model at over 90% sure, so very large errors are probably under-represented. Hindsight measurement, not a live method.
- **Heading, suit against tracker: steady, correctable.** Per performer: S1 +8.7, S2 +0.6, S3 -0.7, S4 +2.1, S5 +8.3, S6 -6.8, S7 -4.8, S10 +3.0 deg. Real spread between takes after removing measuring
  error: S4 .5, S6 0, S10 1.8, S2 3.5, S1 3.8, S3 4.3, S5 6.3, S7 8.1. Agrees with the earlier independent measure (55 takes, likeness .79, typical gap 3 deg).
- **Root tilt: small, plausible.** Heights fit a forward tilt of about 3-4 deg in S1, S2, S4, S5, S6 (S7 9 with 6.4 between takes; S3, S10 near 0); sideways 0-4 deg. Explains 8-9% of the height spread. NOT
  separated from another reading: a foot behind the body tends to be on its ball, which reads at another height.
- **Planted height: mostly NOT correctable.** Spread within 20 s: middle 1.6 cm, 90% 5.8. Two plants under 1 s apart already differ by 2.7 cm, 20-60 s 3.3, over 200 s 6.3: mostly new at each step, plus slow
  drift over minutes. Fixed patterns (leg direction, knee bend, tilt) explain 13-16% together.
- **Session or take?** Those fixed patterns learned from OTHER takes of the performer predict as well (13%) as from the take itself (15%); from other people 11%.
- **Legs, not root, make most planted-foot movement.** Error speeds sideways per axis: root .054, left leg .160, right leg .140 m/s; up-down .034 / .091 / .070; each lasts 80-90 ms. Over 1.5 s: sideways 1.8 / 4.1 / 4.4 cm,
  up-down 1.1 / 2.3 / 1.8 cm. Up-down the right leg is steadier than the left in all 8, as expected with the position sensor on the right thigh. "Separate" movement includes real rocking or sliding of
  one foot. This CORRECTS the earlier "90% of height change is shared, so it is the root" (29 stretches, tuning marks, dominated by a few large rises such as crouches).
- **Fast error grows with motion:** planted-foot speed, middle, .075 m/s when shaken under 5 m/s2, .24 at 10-20, .41 over 80; calm but turning: .06 under .5 rad/s, .30 at 2-4, .47 over 4.
- **Unexplained:** the tracker travels further than the leg swings in S2, S4, S7 (ratio 1.13-1.15; others .93-1.06). Limb length, thigh mounting or plain noise not told apart.
**Limits:** archive only. The live belt tracker is a different error list and must be measured on a live recording with the same scripts.
NEXT: errors at their source in one model; test on clean optical captures with errors of THESE sizes added.

### 2026-12-27 — Error ledger, second part: the tracker on the thigh, ball against heel, takes to leave out

**David:** in early sessions the tracker was on the leg; lifting that leg can lift the whole body because it sat where the solver did not expect. Ball against toe tip is a source of discrepancy. Some takes are simply bad (loose
bands) and should be flagged, not fitted around.
- **Tracker leg: confirmed, and still there after the current hip correction** (ledger6.py; lifts found from the pose, no contact method). Standing foot when the RIGHT (tracker) leg lifts: middle +.6 cm, over +3 cm in 19% of 276.
  When the left lifts: -.2 cm, 4% of 463. Grows with how far the thigh rises: under 20 deg +.2, 20-40 +1.4, over 40 +4.7 cm (14 lifts); left lifts 0 throughout. Right / left lifts over 3 cm: S1 24/2, S2 44/8, S3 33/7, S4 27/4,
  S5 17/6, S6 32/3%; NOT S7 (4/1) or S10 (0/14, few lifts). A fixed offset in the thigh explains almost none of planted-foot error overall (2%, no better than the left-thigh control), so it is an error of LIFTS: correct it as
  root error that depends on the right thigh's angle. Few lifts per take, so learn per session.
- **Ball against heel:** the ball reads within 1 cm of the heel once planted and explains none of the height spread, so it is NOT what makes the root tilt. Tilt still explains 10-12%. The toe tip is never used.
- **Loose bands:** no reliable automatic flag. Sideways knee bend fails (ordinary takes reach the same values). Left foot sliding against right, relative to the performer, puts S10 takes 2 (known loose) and 3 on top at 1.84 and 1.83;
  it does NOT catch S10 take 6, named loose. List with reasons: contact_labels/flagged_takes.json, now read by chain.files().

### 2026-12-27 — Subject 10, a better loose-band check, and arm symmetry

**David:** S10 take 3 is like take 2 but seemed better at the time; takes are often called good or bad on hand SYMMETRY, e.g. arms hanging at a strong angle to one side after the T-pose calibration. S10 does a lot of fancy footwork, so he is
probably really sliding on the floor.
- **WITHDRAWN:** "left foot slides more, so take 3 is loose". Takes 2 and 3 are the same style and would share footwork. S10's sliding does not inflate the overall leg error (sideways L .160 -> .156, R .140 -> .137 without him), but
  sliding under load must stay a normal state in the model, not an error to correct away.
- **Better check, no floor needed** (ledger7/8.py): how much the knee turns off its hinge when that leg is jolted, left against right, relative to the performer. The 3 most unusual of 63 takes are S10 take 6 (named loose; points to the RIGHT leg),
  S10 take 3 (left, all 3 windows) and S2 take 2 (named; one window only). S10 take 2 looks normal, S4 take 11 (named) is 9th, S1 take 1 is cleared. A hint to go and look, not a flag by itself. Ordinary 90%: 1.25x.
- S6 take 7 and take 8: compared directly; see flagged_takes.json.
- **Add to the ledger, not yet measured here:** arm rest angle after calibration (steady, per session or take). Matters for arm torques and slightly for the balance point.

### 2026-12-27 — Sliding supporting foot against swinging foot: the distinction to protect

**David:** this difference must be kept, regular walking included. Earlier contact models leaned on the foot being still; AMASS, being optical, is forgiving of that. So CLEAN OPTICAL DATA REWARDS STILLNESS and can pass a model that fails on the suit.

**On his marks** (slide12.py, 109 clips, over 50 ms from any edge; shared model = frozen11 settings, leg evidence refitted without the performer judged; settings were tuned on some of these clips). Share called down, old / support_balance / shared:
- supporting foot at .4-.6 m/s 85 / 90 / 97%, .6-.9 75 / 83 / 94%, .9-1.5 71 / 56 / 92% (289 frames), over 1.5 56 / 54 / 56% (52).
- swinging foot at .4-.6 6 / 5 / 11%, .6-.9 10 / 5 / 15%, .9-1.5 7 / 3 / 9%, over 1.5 9 / 0 / 2%.
- swinging foot passing low (within 4 cm of the standing foot) under the body, 341 frames: 21 / 2 / 7%. Only supporting foot, sliding over .4 m/s, 986 frames: 81 / 94 / 97%.
So the shared model keeps sliding support far better, and lets through more swinging feet than support_balance. That second part must come down.
**Same-speed test** (.4-1.2 m/s, speeds matched, each performer judged by the others; .5 = cannot tell): this leg's hip-knee-ankle motion .89, both legs .92, height against the OTHER foot .94, all .94. Stillness tells nothing here, by
construction. Height foot to foot is free of root height but not of root tilt, so it must not carry the decision alone.
**Rules for the rebuilt model's tests:** (1) skating and leg error of the ledger's sizes are always added to optical data, never clean only; (2) report supporting and swinging feet separately at matched speed; (3) ordinary walking is its
own test, mostly missing from the marks (dance), so take it from optical walks with added error; (4) must not fall below support_balance on low passing swings (2%), nor below 97% on sliding sole support; (5) real sliding must survive correction.

### 2026-12-27 — Rebuilt model: slow errors removed at their source, then contact. Four tests

Scripts in contact_labels/prototype: optic12/walk12/walks (walking set), source12 (slow errors), suit12 (real-suit check), prep12, fuse12, grid12*, final12, why12, kinds12, freeze12b, fresh12, fast12. Settings: work/frozen12b.pkl. OFFLINE
ONLY, causal; the live pipeline is unchanged. Two passes over each frame's past: frozen shared-body contact -> slow errors -> corrected body -> contact again.
**Source stage:** heading, pelvis tilt fore-aft and sideways, tracker place on the right thigh, slow height, estimated live from planted feet; sliding is long-tailed noise, never corrected. Glided in over .6 s so learning does not shake
the root. Session start = evidence added up over the performer's other takes (not an average of per-take answers).
- Known errors added to walks, held-back people, inside 10 s: heading 4.6 -> 1.5 deg, tilt 4.1 -> 1.4 (partly the 3 deg starting guess), root height 1.2 -> .6 cm, false sliding .154 -> .107 m/s, real sliding kept 97-101%.
  The added errors have the same form as those estimated, so this alone proves little.
- REAL SUIT (58 takes, contact from the old model so it does not mark its own work): standing foot over 3 cm up when the RIGHT leg lifts 29 -> 16% (left lifts 4 -> 6%); from the performer's OTHER takes only, 19%. Uneven steps 2.4 -> 1.9 cm.
  Planted slide only .245 -> .232 m/s rms: most skating is leg error, not these sources. Headings S1 +7.6, S5 +6.0, S6 -4.2, agree with the ledger.
- BUG FIXED: heel-to-ball switches were read as the foot swinging 15 cm, which hid heading (S1 1.5 instead of 7.6). My first explanation (short windows too timid) was wrong.
**Contact stage:** leg error excused .24 -> .12; shaking counted only when a limb STOPS sharply, x.7 (straps overshoot on stopping; counting push-off excused lift-offs; counting floor hits only made landings late); leg evidence .3 -> 1.4,
from a small net (8 units, 4 averaged) taught on marks (x3) and walks, because one linear weighting could not hold both walking and quick dance lifts.
**Tests** (old / support_balance / shared-body before / rebuilt b):
1. Low passing swing called down, marks: tuning 20.3 / 2.1 / 8.6 / 1.1%; held-back 20.8 / 1.9 / 5.8 / 5.8% (9 of 154 frames, 6 feet, range 1.8-13%). NOT MET on held-back marks. All 109 clips 20.5 / 2.1 / 7.3 / 3.2%.
2. Sliding sole support kept, held-back 82.3 / 95.4 / 97.4 / 97.1% (tuning 97.0). MET.
3. Walks with suit errors, held-back people: low swing 14.5 / .3 / 3.6 / .7%, sole support 99.1 / 99.8 / 99.7 / 100%. Clean test on 9 people never used: 0 / 1.6 / 0% (sb / before / rebuilt). MET.
4. Real sliding survives the correction: 97-101%. MET for the corrected body; torques themselves NOT yet computed from it.
Contact times, held-back marks, within 20 ms: start 12 / 30 / 41 / 42%, end 16 / 37 / 54 / 49%; starts over 50 ms late 56 / 32 / 22 / 12%. Tuning start 59 -> 69%, end 68 -> 49%. Ends got WORSE.
**Regression:** second foot sliding at .9-1.5 m/s while the other foot carries: 90 -> 62% (held-back, 90 frames; support_balance 42%), mostly S10 house dance. Sole support at that speed unchanged, 89%.
**Caveats:** the net came from looking at held-back failures, so the held-back marks are not a clean test of it; walk contact times come from foot height and speed, so trust David's marks for timing.

### 2026-12-27 — Directed travel before the low point of a swing

**David:** in walking, a swinging foot generally gets closest to the ground after a significant amount of very directed travel. (travel12.py, travel12b.py)
- **True on the clean walks.** 233 of 765 swings have a real dip (down, then up again, so not just the approach to landing). By then the foot has gone .85 m (10-90%: .36-1.03), 81% of the step, at 71% of the swing time.
  Straightness .99 (over all swings, that measure includes the approach to landing).
- **Where it matters, rebuilt model b, walks with suit errors:** low passing swing called down by travel since the true lift-off: under .1 m 12.9% of 420 frames, .1-.2 m 3.1% of 673, over .2 m .2% or less of about 7600. So the pass itself
  is solved; ALL that is left in walking is letting go in the first 20 cm.
- **On the marks** travel over .3 s: sliding support .07 m, swinging .17, low passing swing .26, fast-sliding second foot .09 (medians). Separation at the same speed .69-.75, below the leg evidence (.92).
- **Tried as an extra input to the leg evidence: NOT adopted.** Tuning people unchanged; held-back marks low swing 5.8 -> 9.1% (14 against 9 frames, within chance), fast second foot 62 -> 56%.
- Use: report low swings by travel since lift-off from now on. Possible later: a planted foot that remembers how far it is from where it landed, inside the model rather than as an extra input (the model forgets in about .1 s).

### 2026-12-27 — Ankle kicks at impact and release, used as events (version c)

**David:** there is usually ankle-angle evidence of the actual impact and sometimes of release. (ankle12.py, mk12.py -> shared12.py, event12.py, freeze12c.py; settings work/frozen12c.pkl)
- Measure: sudden change of ankle speed, signed the way the floor would push (ball first bends the ankle up, heel first presses the foot flat; at release the push-down stops). "Clear" = above 9 in 10 quiet stretches, within 50 ms.
- **Release is the clearer one.** Clear kick at release: marks 78%, clean walks 86%, walks with suit errors 86%. At landing: marks 60-70% (floor direction / any jerk), walks 52-54% / 43%. When clear, the peak is typically 10-30 ms after the event,
  part of it the measure's own delay. Standing against landing is not compared: landings are judged against mid-air, releases against standing.
- CAREFUL: David marks partly BY the ankle, so agreement with the marks is partly built in. The clean walks do not have that problem, but their truth is foot height and speed.
- As one more input to the leg evidence: hardly helps. A kick is an event, so it now changes the chance of SWITCHING at that instant (likelihood ratio learned from tuning marks and walks), not the evidence for being up or down.
- Tuning marks, within 20 ms, strength 0 / .5 / 1 / 1.5: starts 69 / 77 / 82 / 80%, ends 49 / 56 / 61 / 60%, switches .32 / .36 / .48 / .55 per s. Chosen .5 for flicker. Walks: no change in timing at any strength.
- Held-back marks (not clean), b -> c: starts 42 -> 47% (gain 5 points, 95% range 0 to 11), ends 49 -> 52% (2 points, -2 to 7), low passing swing 5.8 -> 5.2% (8 of 154 frames), sliding sole support 97.1% both, switches .40 -> .43.
- Test 1 still not met; quick lifts let go 32 of 37 in both. Version c kept as the current offline model.

### 2026-12-27 — Rebuilt model carried through to the torques

View: `python contact_labels/compare_torques.py` (port 8770, this machine only). Data in work/torque13 (git-ignored), made by prototype/run13.py; loads13.py builds a patched copy of the live load sharing in memory. LIVE FILES UNCHANGED.
Seven stretches of 30-40 s: S10 house (take 4), S10 take 1, S6 takes 1, 9, 11, S5 take 6, S2 take 1 (picked at random). Versions: old / support_balance / support_balance on the corrected body / rebuilt (corrected body + version c contacts).
- **Loads come from the model's stories:** left only = left carries, right only = right, both = shared by balance, neither = none. First try (each foot's share times belief in that foot) threw weight away: in 76-100% of its dips one
  foot was surely down and the discarded share had been offered to the other.
- **Support under 80% of what is needed**, share of held frames, support_balance -> rebuilt: S10 house 29.9 -> 15.0, S10 t1 13.1 -> 3.5, S6 t1 2.6 -> .2, S6 t11 3.9 -> .7, S6 t9 .3 -> 0, S5 t6 33.5 -> 10.1, S2 3.6 -> 2.4%. (old 60 / 29 / 0 / 4 / .5 / 65 / 9.5)
- **Sliding over .5 m/s, S10, share of body weight on that foot:** only support .55-.57 -> .95-1.02; other foot also down .34 -> .55. (Which feet count is decided by the rebuilt model itself, so this shows what it does, not that it is right.)
- **Worse:** leg torque change from frame to frame up 8-24% in all seven; more load kept in flight in S5 t6 (.20 -> .30, 128 frames) and S6 t11 (.08 -> .51, 10 frames); S2 support under half unchanged (1.3 / 1.4%).
- **Source correction alone** changes torques little: standing ankle lower (S6 t9 33 -> 27, S2 29 -> 20 Nm middle), waist 1-3 Nm lower. Right-leg lifts: standing foot 8.2 -> 4.9 cm and 5.0 -> 2.9 cm up in S6 t9 and t1 (2 lifts each), so about 40%
  of the float goes, NOT all of it; S6 t11's 12 lifts had no typical float to begin with. Standing-leg torques there barely change.
- S5 take 6 heading is about 12 deg off (+-.6, this take alone; the rest of the session 1-10). Correcting it lowers planted slide .221 -> .177 m/s.
- TRAPS: a pool worker that has run the patched code keeps it (made support_balance look as if it lost all support for 30 s); the estimator is not called on the first frame. Earlier diagnostic lists in this session numbered clips by
  their place in my list, not by Moment: "Moment 53" said to David is Moment 57.

### 2026-12-27 — Left-right load wave (S6 take 1, moment 4 of compare_torques): the tracker, not music

**David:** almost regular left-right oscillation in the knees while she stands; real, or the music? Also: in some S6 leg lifts the left-leg flicker looks like a good picture of the effort of balancing. (wave14.py, b, c, d)
- **Where it comes from:** 3-4 swings a second with both feet down, in support_balance and the rebuild alike. Her lean over the feet is nearly flat through it; all of it is the SIDEWAYS ACCELERATION term of the balance. 1-2 m/s2 at that rate is a
  1-3 mm movement, but it shifts tens of % of body weight between feet .4 m apart.
- **Not in the body as the suit sees it:** share of the tracker's sway (2.5-6 per s, both feet planted) matched by the pelvis moving over the feet in the pose: this take 0 (12 stretches), this moment -.1. Other performers .3-.9 (S2 .86, S1 .54), all
  .52, so elsewhere part of it is real. Limit: 1-3 mm is about .1-.2 deg at the hip, which the suit may not register.
- **Not music, as far as this can tell:** no steady tempo in the take (sharpest 2.0 times its surroundings; chance gives 2.0 one time in 20). Slower dance movement to music is not excluded.
- **Leg lifts:** standing on the left leg alone, the tracker's sway is not matched by the pose either (S6 0 over 104 stretches; all performers .13). The tracker is on the RIGHT thigh, the leg in the air. So the flicker there cannot be confirmed as
  balance effort; it may be a mixture.
- **Fix = version new2:** the model already separates the body's own movement from tracker error; its acceleration now feeds the sideways balance (it was still taken straight from the tracker). No added smoothing, causal. This moment's load wave
  14.6 -> 8.0% of body weight (support_balance 15.9). Leg flicker, new -> new2: 10.5 -> 8.3, 7.1 -> 4.9, 3.3 -> 1.9, 3.7 -> 2.6, 2.7 -> 1.6, 9.0 -> 7.0, 4.4 -> 2.8 Nm: now below support_balance in all seven. Support under 80% unchanged.
  Left knee wave on the left leg alone falls 4-47% (S6 t9 22.9 -> 15.5, t11 13.9 -> 12.4 Nm): some of that could be real effort lost. David's eye to decide.

### 2026-12-27 — contact_method 'shared_body': the rebuilt model, live in smpl_torque (David asked for it after seeing new2)

Files: contact_shared_body.py (model, one frame at a time), contact_shared_body.json (its numbers, written by prototype/export_live.py; excepted by name in .gitignore), contact_support.py (optional stories= and body_acc=), smpl_processor.py (_shared_body_correct,
before smoothing), smpl_nodes.py (option + `tracker_place`). Copies from before: contact_labels/work/backup_1227/live. Default method NOT changed. Checks: prototype/parity14.py, live14.py.
- **Same as new2** when started the same way: foot load differs .0000-.0006 of body weight (middle), leg torque .01-.6 Nm. Old methods identical bit for bit.
- **Started cold, as in the node** (general start, corrections glide in from nothing over .6 s): support under 80%, flicker and load wave all within .2 points / .15 Nm of new2 on the seven stretches. Torques themselves differ 3-4 Nm in the middle, more
  where the heading is far off (S10 house 10, S5 t6 16 Nm). Heading error is mostly found in 5 s of stepping, then settles over 20-30 s.
- 3-4 ms a frame (support_balance 2.3-3); the model itself .3 ms. First ever use compiles for about 14 s, then cached.
- Runs at 100/s inside; 50-240/s in give the same carrying foot 98.6-99.5% of the time. Quaternions, z up, 22 joints, dropped frames (bridged to .25 s), no position, 30 minutes non-stop, reset, worker process, save and reload: fine.
- **The body that goes to the torques is the corrected one**, so joint_positions, com_pos and contact_points are too; a body drawn from the incoming pose will stand a few cm and degrees off from them.
- **Belt is untested on real data**: no archive take has it. 'right_thigh' is the default because the takes have it.
- Fine balance: in S10 house some moments are so even between two stories that a rounding error tips them (first pass; offline too). A 1 micrometre jitter changed a foot's load by over .2 on .8% of frames there, none elsewhere. Suspect: a reading far from
  every story pulls less the further off it is, so a lost story can stay lost. Not changed; worth a look.
- A cut of metres between takes spikes the torques about 3400 Nm in every method, old ones included: use reset_state.

### 2026-12-23 — Contact labels: agreed definitions, painted first, checked by David

**Definitions (agreed).** Defined by weight, not ankle angle. Off: not on the floor. Landing: first
contact until the foot has its share of the weight. Carrying: holding the body up, on any part of the
foot (a raised heel still counts); if it vanished the body would fall or tip. Lifting: weight starts to
drain until the foot leaves. Touching: on the floor, but the body would carry on the same without it; a
tap, brush or slide is only touching, with no landing or lifting. Any part of the foot counts, top or side
included. Marks are about the foot only: when knees, seat or hands hold the body, a resting foot is
touching and a raised one off; it is carrying only if it really holds weight (sitting back on the heel).
Mark what the person was doing, not where the capture puts the limb: in Moment 86 the left leg lies on
the floor but is captured 14-29 cm up, and the painting wrongly said off. The painter knows nothing of
knee, seat or hand support, so its carrying is suspect in kneeling clips (34, 72). Labels saved under these carry
`definitions: 2`; David's 17 earlier marks do not, and are queued last to check again (originals kept in
the label's `earlier` field and in `contact_labels_before_painting.json`).

**Painting.** `contact_labels/painting.json`, made by `prototype/paint.py`. It looks both ways in time,
so it can never run live, and uses neither method's output. Each foot is off, planted or sliding; the
evidence is sole speed, height over a slowly followed floor, sharp stops from below, whether the body
needs support, and whether the push can pass where the feet are. The load under each foot is then solved
from the body's motion. All 83 unmarked clips were looked at by eye; errors led to changes in the model,
except Moments 60 and 86 (body lying or sitting), which were set by hand.

**Agreement with the 17 earlier marks:** foot down or not 94%, exact state 86%; 97% and 88% without
Moment 13's left foot, which looks like a missed "off". NOT independent: the painter was adjusted while
looking at these marks. The ten blank clips (36, 40, 60, 61, 69, 78, 87, 92, 96, 105) are the clean
check, and the six repeats among them (61, 69, 78, 87, 96, 105) also show whether paint sways the marker.

**Heading of the tracker against the suit (David, by eye, Moment 2: the body walks forward but slides sideways).**
Found by turning the travel until the supporting foot is stillest (`prototype/yawcheck.py`, `yawfix.py`; poses untouched).
- Gaia, both walks: 69 and 65 deg off (+-2), steady through the take. Supporting-foot speed .64 -> .20 and .55 -> .18 m/s.
  All 11 Gaia clips have it (Moments 2, 12, 19, 38, 40, 51, 55, 62, 73, 98, 102): leave them out of scoring.
- Same known fault as Subjects 10 and 11 (their files were already turned 59-72 deg). Check: the method finds about -70 on
  Subject 10's `uncorrected/` files and 0 to -3 on the corrected ones.
- No other take in the marking set is grossly off. Small steady leftovers: Subject 1 +7 to +16, Subject 5 +3 to +16,
  Subject 6 0 to -16 deg; Subjects 2, 3, 4 mostly within 7. Turning them lowers supporting-foot speed by 0-25%.
  Not corrected; whether it is the room or a sensor error in the legs or pelvis is not known.
- Two conclusions drawn from the Gaia walks were wrong and are corrected in the side-to-side entries.

**Scoring:** use only labels with `accepted: true` and not `faulty`. `painting_kept` says the paint was
accepted unchanged: report those apart from corrected and blank ones.

**Useful for the live model:** (1) a foot moving over 1 m/s cannot be carrying unless it is the only
support; without that rule quick steps are painted straight through; (2) sliding is its own case, and
differs from a low swing by staying within about 1 cm of the floor, level and at steady height; (3) when
the body needs no support for 50 ms, no foot is down.

**Two tricky cases (David, 2026-12-24)**, measured on 12 takes of S1, S3, S4, S7 (`prototype/tricky.py`, `tricky4.py`):
- *Partial lift with a swivel on the heel or ball.* The foot turns about one still spot while the rest moves (.19 vs .74-.80 m/s;
  spot at ball/toe 62-71%, heel 17-23%, median 17 deg in 70 ms, about 22 a minute). So "planted" must mean ONE still point that
  may be heel, ball or toe, not the whole foot still. Marking: carrying while it holds weight, however it turns.
- *Stomp jolt: the landing foot jumps away for a few frames and comes back.* 27 of 76 hard landings that stay down jump over 10 mm,
  median 24 mm, nearly all sideways, and NOT in the root (0 mm): it is the leg sensors, so the root smoothing in the `_stomp`
  files does not touch it (and that looks ahead). Marking: ignore the jump, the foot stays down.
  After hard landings support_balance drops the foot under .1 body within .25 s in 39% (old 3%), typically for 30 ms, with the
  weight going to the other foot in 28 of 30. No more often after a jump (44%) than without (52%), so the jump is not the cause.
  Some may be real weight shifts; the other foot was over 8 cm up in 3. Check against David's marks.
  For the model: right after a hard landing, trust the foot's position less for a few frames, while the fact that it landed stays.

**False lift of the standing foot (David, 2026-12-24, Moment 49, Subject 4 take 13):** the root sometimes goes up when the left
leg lifts, and the standing right foot seems to leave the floor. Archive root = position sensor on the RIGHT thigh plus the hip fix,
so this is an archive matter; the live belt tracker has its own errors.
- Moment 49, ball of the right foot: about +6.5 cm while it carries and the left lifts, -2 cm later in the clip. (An earlier version
  of this entry said the right sole read higher than the lifted left foot, so the leg angles must be off. That compared toe tips,
  see the next entry; at the ball the two feet are level there and a root error alone can explain it.)
- Against David's marks there: support_balance keeps the weight on the left for about .15 s and leaves the right near zero, then
  jumps to it. Carrying foot under .1 body: L 19%, R 24% of frames (old 44 / 45%).
- How often (`prototype/rootup3.py`, heel and ball only; clean lifts, standing foot still, no hop; rootup2.py included toe tips
  and is wrong): it follows the leg that WEARS THE SENSOR. Right lifts raise the standing left foot over 3 cm in 9 of 20 in Subject 4
  (root +5.7 cm), 15% S1, 13% S2, 7% S6, 0 of 16 S5, 0 of 37 S7. Left lifts: 0 of 45 in Subject 4, 0-3% elsewhere. Moment 49 has
  the right-lift case too, half a second before the line. David described left lifts: those may be in krump steps the clean-lift test skips.
- For the model: if both feet rise while the body still needs its weight held, the measurement is wrong, not the contact.

**Better hip correction, scratch trial on Subject 4 (2026-12-24, David asked; originals untouched, NOT adopted).**
Uncorrected root rebuilt from the `_belt_offset_*` fields, within 1 mm of the raw Shadow files. 11 takes (10 and 11, sensor fall,
left out), each corrected with a fit on the other ten; 57 right lifts, 48 left (`prototype/s4raw.py`, `s4fit.py`, `s4fit2.py`, `s4make.py`, `s4score.py`, `s4per.py`).
- Current correction uses the SIZE of the thigh tilt only. New: fixed spot on the thigh + thigh direction in the pelvis (3 parts) + knee bend.
- Standing foot rises over 3 cm in right lifts: no correction 81%, current 32%, new 5% (plus 5% sinking over 3 cm; current 2%). Sliding .127 -> .118 m/s,
  lower in all 11 takes. Height wander 2.07 -> 1.98 cm, worse in 4 takes. Take 7 gets worse on lifts (1 -> 3 of 6). Root shake +3%.
  The version was picked among several on the same left-out tests, so expect slightly less.
- Not the cause: the .5 s smoothing (leaves 1 mm typical, 1-2 cm at 99%, up to 5 cm in fast moves) or a time offset (0 ms best among 0, +-20, +-40).
- Against David's marks (Moments 8, 9, 49, 103): NO gain. Carrying foot under .1 body: support_balance 17 -> 18%, old 24 -> 25%;
  off but over .1: 10 -> 12%, 22 -> 28%. Moment 49's right foot still floats 5-6 cm while the left lifts: the LEFT-lift case is not this error, cause unknown.
- So the contact methods are not limited by this root error there. Better files would help drawing and sliding, not contact.

**The foot is rigid in the capture (David, 2026-12-24):** no sensor on the toes, SMPL joints 10 and 11 are exactly 0 in every suit
file. With the heel up, the real toes stay flat but the model's sink: toe tip 3 / 6 / 9 / 13 cm below the ball with the heel 2-5 /
5-8 / 8-11 / 11-15 cm up (about a fifth of standing frames, `prototype/toe.py`).
- Never use toe-tip height, or the lowest point of the sole, for contact or floor. Use the ball and heel.
- The live methods already do (groups 10+28, 11+29; toes 24, 25 ignored). My offline tools do NOT: the shared-body prototype, the
  painter and the bench (FT in contact_bench.py) include the toe tip. Fix the prototype before its next fit.
- With the heel up, ball rolling and toe push cannot be told apart, and push through bent toes is unseen.

**Viewer** now draws the SMPL-H body with each performer's betas (all zero for the drummer beside Subject 7 and for Gaia's test takes where none were fitted; the dancer, Subject 7, has real ones).

**Pipeline flaw found, NOT fixed:** `SMPLProcessor._compute_limb_properties_from_model` has no neutral
model and silently uses the MALE one, with betas fitted to neutral. Ankles are 32-58 mm off relative to
the pelvis for Gaia and the drummer. Male and female performers match the mesh exactly at the ankles. The
spine differs for everyone by design (S-curve). `SMPLH_NEUTRAL.npz` is in `assets/smplh`.
Left alone on purpose (David, 2026-12-23): only the drummer and the Gaia tests are neutral, and neither matters.

**Who is who in the Subject 7 folder (David, 2026-12-23):** `_a_` files are the dancer, Subject 7: good data, count
them. `_b_` files (`second/`, `video_corrected/second/`) are the drummer, once called Subject 8, nearly
stationary: never use. All 8 clips marked Subject 7 had been the drummer; they were replaced by dancer clips of the same
kinds (Moments 21, 22, 25, 52, 68, 82, 88, 99; `prototype/swap7.py`). The Gaia clips are out of the viewer too
(`removed` in painting.json); numbers unchanged, 95 clips left.
Earlier Subject 7 figures mixed both people, 10 files each: treat them as unreliable (sliding by turn rate .03/.39,
sliding common to both feet 72%, its share of the pooled suit figures). The suit-error fit used 2 drummer takes in 16.
The file picker in `prototype/chain.py` now skips `second/`.
The dancer's heading leftover is -13 to +7 deg by take, mostly within 8.

### 2026-12-21 — Missing floor support: contact evidence is never checked against load

- File: LR take 3 (first 20000 frames), HS take6 (first 15000), RP popping_1 (first 12000), JW take6, all `_aligned`; ACCAD run-jump, cartwheel, crawl, lie; HUMAN4D sitting on floor. Node defaults, body contacts on.
- Question: why does necessary floor contact sometimes not register?
- Reference: support needed = 1 + vertical CoM acceleration / g, zero-phase 120 ms quadratic fit. Not independent of trans: a root-height error can fool it too.
- Observation: supported frames (needed > 0.7) carrying under half body weight: JW6 14.1%, popping_1 13.7%, run-jump 26.9%, cartwheel 9.1%, LR3 1.2%, HS6 1.0%, crawl/lie 0. In these frames the best foot's median height is within 2 cm of the inferred floor on the four Shadow takes; the height stream votes FOR contact. Kinematic and structural streams vote it away.
- Example: JW6 5461-5495, both feet and the CoM rise together (feet about 0.1 m/s), support about 0.9 g, total contact mass falls to about 0.1 of body weight.
- Judgement: INCORRECT.
- Root causes: (1) each limb is judged alone in world space, so root-height error reads as both feet lifting; (2) freefall test uses ONE frame of unfiltered double-differenced CoM (`_raw_com_acc`) and pushes every group -2/frame; a freefall frame precedes 53-71% of deficit frames within 100 ms on LR3/JW6/popping_1 (4-28% of supported frames generally); (3) log-odds saturate at -6 and take many frames to recover; (4) `IntensityPressureModel` lets the total fall with confidence, and caps it at body weight, so landings and push-offs are never represented.
- Slow root-height error alone is handled: +-10 cm over 8 s or a 5 cm/s ramp added to optical takes moved 1-8% of body weight.
- Prototype (offline, NOT in the processor): total = body mass x support needed (causal 60 ms fit; contact evidence can fill in lag); shares from non-negative least squares on balance about the ZMP, weighted by contact evidence and closeness to the body's lowest skin point. Deficit (first 9000 frames): JW6 14.1 to 1.6%, popping_1 15.4 to 1.8%, run-jump 26.9 to 3.2%, cartwheel 9.1 to 1.5%. Centre-of-pressure error equal or lower on all 9 takes.
- Costs: load during real flight rises (JW6 0.16 to 0.45, popping_1 0.07 to 0.41 of body weight; without the fill-in 0.35 / 0.32); load sits on faster-moving joints (JW6 0.36 to 0.51 m/s, run-jump 0.70 to 1.26).
- Also seen, not measured: `enable_apparent_gravity` adds smoothed root acceleration to gravity while the CoM dynamic torque already contains it (double count).
- Action: added as `contact_method='support_balance'` (`contact_support.py`), default unchanged. David confirms floor is the only support in all takes. A/B with `logodds_evaluator/contact_ab.py <file>`, which lists frames where the two methods differ.
- Fifth cause found while building: the contact smoothing clamp (5 x body mass per second) stretches any landing over 200 ms or more; support_balance bypasses it.
- A/B, whole pipeline, A = logodds_valved, B = support_balance. Support lost: JW6 14.1 to 2.1%, popping_1 (0-7000) 15.7 to 3.4%, LR3 (4000-11000) 3.3 to 0.6%, HS6 (9000-15000) 1.9 to 0.2%, run-jump 27.1 to 3.2%, cartwheel 9.1 to 2.2%.
- Regressions: leg torque frame-to-frame change about 2x on Shadow takes (JW6 1.9 to 4.9 Nm); load in flight JW6 0.16 to 0.32, popping_1 0.04 to 0.30; part of the load goes to a swinging foot (loaded-joint speed JW6 0.35 to 0.42 m/s, e.g. JW6 6569-6587, popping_1 5753-5775).
- Vive jiggle (David: tracker stands off the body on a belt and jiggles on hard contact). Planted feet show no more 3-15 Hz wobble in the first 0.2 s than later on the four Shadow takes, but the test only sees clean plants of 0.25 s or more, so it misses hard landings. Synthetic ringing at touchdown (1 cm, 5 and 8 Hz, 0.15 s decay) on two optical takes: support_balance leg flicker 7.7 to at most 8.6 Nm (run-jump) and 3.1 to at most 3.7 Nm (cartwheel); logodds_valved within 0.1 Nm. Measuring CoM acceleration relative to the planted foot is NOT cleaner (wobble equal or larger on 3 of 4 Shadow takes).
- `impact_caution` (node option, 0-1, default 0.5; support_balance only): after a hard contact, while contact stays confident, support leans on a 160 ms fit; released by upward CoM speed so take-offs are not delayed. No belt calibration (David: ringing varies with belt tightness). At 1.0, ringing of 4/7/11 Hz with 0.1/0.25 s decay: load error in the first 0.5 s falls 21-45%. Cost: hard loads (>1.5 needed), popping_1 first 2500 frames given 1.45 at 0, 1.38 at 0.5, 1.26 at 1.0 against 1.78 needed. Whole takes at 0.5: lost JW6 1.7%, popping_1 2.1%, LR3 0.5%, HS6 0.1%; leg flicker 4.6 / 4.7 / 3.7 / 3.1 Nm. Most of the remaining flicker is not tracker ringing.
- David's tuning problems: swinging-foot contact, premature/late contact and lift-off, excess weight on an outstretched foot, rapid steps not lifting or not contacting. Benchmark: `logodds_evaluator/contact_bench.py` (22 optical takes, 11 tuned on, 11 held back). First support_balance version was WORSE than logodds_valved on swing load, light-foot load and lift-off delay. Sharing rebuilt: 3D speed relative to the stillest candidate (0.20 m/s, power 4), share smoothing 50 to 15 ms, looser balance (0.15 m).
- Held-back, degraded, old vs new: swing load .028 / .008; light-foot excess .161 / .098; touchdown more than 50 ms late 53 / 26%, early 15 / 9%; lift-off late 36 / 26%, early 8 / 2%; quick steps missed 26 / 9% of 34; quick lifts not released 14 / 7% of 84. Foot-load change per frame, clean: true .078, old .043, new .078, so leg flicker below that is over-smoothing.
- David: past work tried too hard to reach 100% body weight. support_balance did that too (every newton physics asked for was given to some joint). New `support_carry_speed` (node: carry_speed, default 1.0 m/s, 0 = off): a joint moving that fast in the room carries half its share, the rest stays UNASSIGNED. Held-back degraded takes: flight load .43 to .23, lift-off more than 50 ms late 26 to 13%, lost support 9.2 to 10.0%. Suit takes, off / 1.0 / 0.7: flight JW6 .49/.28/.17, popping_1 .70/.46/.32, LR3 .68/.36/.24; support lost JW6 2.7/5.9/12.1%, popping_1 2.6/4.3/8.6%, LR3 1.0/1.2/2.6%. 0.7 looked best on the optical benchmark but dropped 8% of a real crawl. Cost at 1.0: run-jump lost support 5 to 20% (old method 29%). Doubting joints by contact evidence instead was worse (later touchdown).
- Root smoothing (smooth_trans_window_ms) is a plain causal mean, ~20 ms late, while the pose is not smoothed at all. New `smooth_trans_mode='line_fit'` (default 'average', unchanged): line through the window read at the newest frame. 120 ms line vs 50 ms mean, held-back: root error 7.3 to 4.6 mm, flight load .23 to .14, contact timing about the same. Suit takes: flight lower (popping_1 .59 to .41 at carry speed 1.5), leg flicker about 5-10% higher. One-euro was close; EMA little better than the mean; 50-80 ms line or 80-120 ms curve fits too jittery.
- CONSTRAINT (David): primary use is live, so causal filters only. Checked: support_balance + line_fit output is bit-identical before a point when all later frames are changed. Hindsight filters are used only in the scoring reference.
- MAIN CAUSE OF LATE CONTACT in support_balance (2026-12-22): the horizontal balance estimate is late. It comes from CoM acceleration, a causal 120 ms curve fit on top of the 50 ms root mean, and runs ~75 ms behind (range 58-83), so just after touchdown it still says the body is over the old foot. Method: 304 true touchdowns on 22 clean optical takes, one ingredient at a time replaced by the hindsight truth.
  - Steps (233) more than 50 ms late: as is 40%; true balance 15%; no smoothing 22%; both 3%. Feeding the true balance 60-80 ms LATE brings back 39-41%, so it is delay, not noise. All ingredients true gives 0 ms median, so the reference is fair.
  - Landings from flight (71): balance matters less than the total load (60 ms fit, ~50 ms late) plus smoothing: 27% late; no smoothing 11%; true total and no smoothing 1%.
  - Not the cause: floor height (no change), foot-stillness test (40 to 38%), carry_speed doubt. Contact evidence is slow (typically 75 ms after a step) but, being only a weight, costs little here.
  - Live remedies, held-back degraded takes: share/load smoothing 15 to 8 ms: late steps 28 to 21%, foot-load change per frame +18%. Shorter balance window (70 ms) alone: no gain (28 to 29%), noisier. Adaptive window: little gain. Defaults NOT changed.
  - Tried and dropped: when a foot has just gone still at the floor, trust the (stale) balance less for ~80 ms. Helps slightly on clean takes, but on held-back skating copies late contact 26 to 28% and light-foot excess .120 to .131 (worse skating: .171 to .193).
- SKATING (David: planted feet move a lot in suit data). Speed of the stiller foot while the body is supported, median: suit JW6 .23, popping_1 .21, LR3 .19, HS6 .14 m/s; optical .08; the earlier "degraded" copies only .12, i.e. TOO EASY, so earlier degraded figures are optimistic. `contact_bench.py` now makes copies at .18.
  - Existing stillness limit (0.20 m/s) rechecked at suit-level skating: still earns its place. Held-back, limit on vs stillness ignored: swing load .005 / .014, light-foot excess .120 / .172, support lost 10.6 / 16.0%. At the worst skating level the light-foot gain is gone (.171 / .173) and 0.4 is slightly better. Widening the limit with the supporting foot's own speed: no consistent gain, removed.
  - Suit, both feet staying put (within 8 cm for .5 s): support_balance moves weight between the feet 3.2 body-shares/s against .7 for logodds_valved. NOT from skating (3.3 with stillness ignored); it is the balance estimate. A 180 ms balance window gives 2.1 and leg flicker 5.6 to 4.8 Nm, at the price of more delay. So the balance estimate is behind both the late contact and much of the flicker.
- OTHER CONTACT SIGNALS (2026-12-22; David: joints up the chain should answer to impact, a couple of frames late is fine). No pipeline change.
  - Suit, jolt (change of segment rotation speed) at foot landings vs ordinary movement, separation score (.5 = chance, 1 = perfect) within 20 ms: shank .84, thigh .83, pelvis .70, lower spine .69, chest .61, head .57, arms ~.5. So the response is there, fast, and fades up the body.
  - BUT the control fails: landings vs mid-air foot stops (foot 12+ cm above the other) matched for how sharply the foot stopped, 35 suit takes, 1058 landings, 173 mid-air stops: shank .56, thigh .52, pelvis .49, spine .49. Adding direction and the next 110 ms, tested on unseen performers: every rotation group .44-.59; foot speed in the room best at .65. The jolt says "the foot stopped", not "it hit the floor". Limits: few mid-air stops, labels from relative foot height.
  - Learned causal classifier (98 optical takes, 37 people/sessions; tested on unseen people). On the 11 held-back takes at suit-level skating, landings within 20 ms: everything 75%, all rotations 46%, support_balance 38%, logodds_valved 21% (labels come from foot height and speed, which favours the first). It does NOT carry over to the suit: 186 landings, within 20 ms 38% vs support_balance 35%; raised foot (12+ cm) called contact 19% vs 8%. Do not ship an optically trained contact model.
  - RETRACTED: the "control fails" conclusion above. Its labels (foot level with the other = landing, 12+ cm above = mid-air) are too crude: on optical takes, where contact is known, only 55% of "level" stops are really landings (raised = mid-air 94%). That labelling alone pulls a .87-.89 signal down to .59-.71.
  - DIRECTION AND RATIOS UP THE CHAIN (David's point: floor pushback and self-braking must look different). Change of angular velocity of each segment across the foot stop (mean of 10-30 ms after minus 30-60 ms before), in the pelvis's heading frame, scaled to unit length so only direction and ratio count. Floor stop vs mid-air stop, matched for stop hardness, tested on unseen people. Optical 1704/1219 events: foot+shank+thigh+pelvis .89 (90% range .84-.93), strength only .79; suit-like and worst skating .87. Suit (S1-7, S10; 3231/302 events, crude labels): .66 trained on suit, .68 (.64-.72) trained on optical; strength only .54/.57. So it transfers, and .68 is about what crude labels would leave of a real .87.
  - Suit pattern, side-to-side axis: landing shank +1.9, thigh -1.2 rad/s (knee gives under load); mid-air +0.6, +0.1. Same signs on optical. Foot turn differs (optical -4.4, suit +0.3), perhaps heel-first walking vs dance.
  - Untrained physics model (15 linked rigid segments, floor push vs ankle/knee/hip torques, compared by likelihood): optical .71-.81 depending on settings, suit .55-.64. Right idea, too crude; the trained pattern is better.
  - Limits: optical labels are defined by foot height and speed, so foot speed scores .97-.99 there by construction and the chain pattern adds nothing to it on optical. Whether it adds on the suit needs true suit contact times. It only judges foot STOPS (about 30 ms after), not lift-off or soft placement.
  - WHAT SKATING FOLLOWS (S1-7, S10; supporting foot = the stiller, low foot while the body needs support; 80 optical takes for comparison).
    - Pelvis turning (David's impression): median sliding goes up steadily with turn rate in every performer (under 30 vs over 200 deg/s: S1 .08/.36, S3 .13/.55, S7 .03/.39, S10 .13/.46 m/s; optical .02/.11). But most of that is the leg rotation and travel that come with turning. At equal shank rotation, tilt rate and travel, over 120 vs under 40 deg/s is x1.04-1.45 (optical x1.19).
    - Fixed errors (wrong bone lengths, hip width, tracker mounting offset, timing) give an exact sliding velocity, linear in the error. Fitted on other takes of the performer, share of sliding energy removed: bone lengths alone -1 to 8%, + hip width 5-12%, everything 6-19%. Fitted per take, tested on its other half, with segment heading errors: 15-32%. Refitted live on the last 30 s: 17-33% (optical 12%). Control: 3 and 4 cm faults put into optical takes were found (2.7, 3.6 cm) and 97% of their sliding removed, so the method works and fixed errors are a minor part. Fitted lengths are not believable (up to -12 cm): do NOT use them to correct betas.
    - With both feet down, sliding common to both feet is 49-56% (50% = unrelated) except S7 72% (half drummer files, unreliable): it is not mainly the tracker moving the whole body, but each leg separately. 32-76% of it is slower than ~3 Hz.
  - SKATING vs SWINGING foot at the same room speed (.2-1 m/s): no single sign (vertical share .56, foot rotation .51, distance travelled .55-.57, straightness .61). Travel relative to the other foot .75, but partly by construction (skating foot was defined as the stiller one). The useful fact is relational: compare the two feet.
  - CORRECTION on skating vs swinging (David: a mid-swing foot passes low under the body and is not hard to tell). Right: the comparison above matched speeds, which removes the main cue, and used feet raised 8+ cm. Real mid-swing passes (hindsight: foot travels 30+ cm in .4 s, 3x the other, passing under the pelvis; S1-7, S10, 126 passes): speed 1.6/3.0 m/s (10th pct/median) against a supporting foot over 1 m/s only 1.3% of the time; plain room speed separates them .997. Height does NOT: the passing foot reads LOWER than the supporting one in 25% of passes. Weight on it over .1 body: logodds_valved 12% (20% when within 3 cm of the other foot's height), support_balance 2% (3%); over .3: 4% / 1%.
    - S19 (tap) has no SMPL conversion or betas; a scratch copy with an average body gave 13 passes, no weight by either method. Not evidence about brushes.
  - SIDE-TO-SIDE SIGNAL (David's question: slow walking, foot passing near the CoM). At the moment of passing, share of frames where the sign gives the carrying leg; 128 KIT slow walks (424 passes) clean / with suit-like errors, Gaia suit walking tests (62 passes, see the heading correction below), suit dance S1-7, S10 (3871 passes):
    - CoM sideways between the feet (pose only, no tracker): 100 / 91 / 98 / 71%. About 5 cm toward the carrying foot.
    - Sideways leg angles (pose only): 100 / 87 / 100 / 76%. Pelvis drop RATE (pose only): 97 / 97 / 94 / 57%, but ~100 ms late. Pelvis drop angle itself: no use.
    - Balance point from CoM acceleration, 120 ms fit, as support_balance uses: 100 / 74 / 73 / 61%. Sideways push alone on the suit walk 34-48%. WRONG, corrected 2026-12-23: the Gaia walks have the tracker's directions 65-69 deg off the suit's. Turned to match: push 78 / 73 / 67% (120 / 200 / 300 ms fits), balance point 94 / 94 / 90%, CoM + speed 94% (101 passes). So the tracker is NOT too noisy for it in plain walking. Dance is unchanged by its own small turns (push 54-56%, balance point 61-67%).
    - It leads: CoM already points to the leg left standing 50 ms before lift-off in 98% (76% with suit-like errors); 95-97% for CoM + its speed.
    - Weak when the feet are close or crossed sideways (dance: under 5 cm 27%, 5-15 cm 55%, 15-30 cm 73%, over 30 cm 85%), so weight it by the gap. With the free foot under 0.3 m/s every signal incl. foot speed scored ~50%: the reference labels are wrong there, so slow feet are still unproven.
    - Suit labels come from hindsight foot travel, so foot speed's ~100% is by construction.
  - ADDING THE SIDEWAYS EVIDENCE UP OVER A SWING (David: small but consistent over many frames). Causal sum from swing start; share of swings with the right leg, one frame alone -> after 100 / 200 / 400 ms:
    - Push from tracker acceleration: optical with RANDOM root jitter 61 -> 94 / 95 / 93% (635 swings), so the principle works. Suit walk 56 -> 43 / 46 / 42% (only 37 swings; WRONG, same 65-69 deg heading fault; corrected 69 -> 33 / 45 / 81%, 104 swings, average push +.38 / +.24 m/s2 for left / right leg, so it only helps late in the swing); suit dance 56 -> 55 / 57 / 60% (4492). On the suit the average push has the right sign (dance +.11 m/s2, both legs positive in 7 of 8 performers) but the average over a whole swing itself varies by 1.0 m/s2 (walk .28, optical .18). That is error or real movement lasting the whole swing, which summing cannot remove. Measuring the push from the standing foot instead of the tracker (59% dance) does not rescue it, so it is not only the tracker.
    - CoM position between the feet: suit walk 97 -> 92 / 97 / 100%, suit dance 73 -> 66 / 71 / 79%, optical with errors 87 -> 83 / 86 / 88%. Its error is nearly constant within a swing (about 1 independent frame in 40), so summing adds a little, mostly late in the swing.
  - TURNING DOWN the acceleration part of the balance point (x1 / .5 / 0). Suit (JW6, RP1, LR3, HS6): shuffling between planted feet 3.2 / 1.9 / .8 per s, leg flicker 5.6 / 4.6 / 3.6 Nm, median root torque 74 / 62 / 58 Nm, support lost unchanged. Held-back skating copies: light-foot excess .120 / .137 / .169, late contact 26 / 25 / 25%, quick steps missed 12% throughout; clean tune takes missed 5 / 19 / 26%. So it should fade by situation, not be removed. Not in the pipeline yet.
  - ONE MODEL INSTEAD OF RULES (David: stop patching; physics rather than thresholds; the eye rarely finds contact ambiguous). Offline prototype only (scratch story.py, story2.py, story4.py; NOT in the pipeline). Causal filter over four states (neither, left, right, both). Each state predicts foot motion, height difference between feet, vertical CoM acceleration (falling or held up) and balance about the support point; the clues are weighted by error sizes measured from data.
    - 11 held-back optical takes with suit-like skating, model / support_balance / old: landings within 20 ms 56 / 38 / 21%, over 50 ms late 5 / 15 / 38%, early over 50 ms 14 / 10 / 13%, swing called contact 6.9 / 4.9 / 6.6%, stance missed 3.6 / 5.4 / 6.5%.
    - SUIT (JW6, RP1, LR3, HS6; no true labels, so height-based stand-ins): WORSE. Foot 12 cm up called contact 37 / 8 / 10%, blips under 60 ms 1.6 / 1.2 / .26 per s, supported with no foot down 3.5 / .8 / 4.4%. Mid-swing passes called planted 3% (carrying over .1 body: 2 / 12%). Caution: the model gives chance of contact, the other two give load over .1 body, so not quite like for like.
    - Standing-foot error measured on suit takes is larger than in the optical copies: .19 vs .11 m/s, lasting 69 vs 36 ms. Using it makes the model worse (12 cm up 57%, mid-swing planted 23%).
    - Letting it calibrate itself on unlabelled suit takes RUNS AWAY to "both feet always down" (90% of the time). It needs labels.
    - Tracking a slowly wandering height offset between the feet: no change.
    - Almost all the skill is foot motion (.957 alone, .958 whole model); force + balance alone .776. This does not show the physics is weak: the prototype scores each clue separately, and treats balance as symmetric, discarding the inside/outside sign that worked in slow walking. Missing: one shared body state (CoM, tracker error, a fixed point on the floor per planted foot, floor forces that can only push) that every clue must agree with.
  - LABELS BY EYE: contact_labels/label_contacts.py (viewer.html, clips.npz). 100 suit moments + 6 unannounced repeats, S1-7, S10 and Gaia walking; 34 are random, the rest landings, lift-offs, mid-swing passes, method disagreements, slow feet, turning, possible flight. Split by performer: S2, S5, S6, S10 = TEST, never tune on them. Marks go to contact_labels.json. The viewer does not reveal why a moment was chosen. Score the 34 random ones separately: the others were picked to be hard. States: carrying, touching (resting, staying light), off, can't tell, and since David's note that the moment is sometimes right at touch-down or lift-off, LANDING (weight about to arrive) and LIFTING (weight gone or going). In landing/lifting do not score the load at all, only that contact starts or ends about there: weight comes and goes gradually. The first ~20 clips were marked before those two existed, so read "touching" in them loosely unless revisited. From 2026-12-23 a state starts at the playhead and holds to the next change or the end of the strip. When SCORING: if a foot's strip has only one state and it starts exactly at the centre (index 50), it was a quick answer: trust the centre frame only, not the rest. Blank = not marked. Where a strip has several changes, their positions are the timing reference.
  - FAULTY TAKE: Subject10_take2_house_style_1_issue (David, by eye: something is loose; moments 6 and 7). My name filter missed "issue". The whole take is out: its 8 clips were replaced from S10 takes 1, 4, 5 and other test performers, and marks on them are kept in the file but belong to no clip. It was in the mid-swing pass counts, the first shared-body pass check and earlier S10 chain/skating figures, NOT in the suit error measurement (S1, S3, S4, S7). Jolt does not flag it (only slightly rougher than take 3), nor does sideways/twist knee motion, which also passes take 6, named loose_leg_sensor. So: no automatic detector; trust the eye. UNRESOLVED: S10 take 3 ("good take") holds the left knee ~45 deg sideways and twisted for most of the take; left out until David looks.
  - SHARED-BODY MODEL, first version (contact_labels/prototype/shared.py, v3.py, load.py; offline, NOT in the pipeline). Causal filter with one hidden body (CoM place/speed/acceleration, tracker error, true foot places, leg errors, floor height) and five stories (none, L, R, both, held up by something else). Planted foot = fixed spot; Newton drives the CoM; height counts once, at landing. About .06 ms a frame (compiled).
    - KEY MEASUREMENT: the error of a planted suit foot GLIDES, it does not jitter: 1.9 / 13.5 / 38 mm after 10 / 80 / 300 ms, i.e. a speed error of about .19 m/s lasting about .1 s (.36-.41 m/s with a fast shank, shorter-lived). A free foot changes speed by about .28 m/s per 10 ms. Assuming jitter made an unlabelled best-fit run to nonsense (foot-height spread 65 m) and miss 43-64% of stance.
    - With all errors measured, compared as load > .1 body, shared / support_balance / old. SUIT (JW6, RP1, LR3, HS6; height-based stand-ins): landings within 20 ms 54 / 35 / 20%, over 50 ms early 10 / 26 / 24%, over 50 ms late 15 / 20 / 34%; foot 12 cm up called contact 21.7 / 8.4 / 10%, blips 4.9 / 1.2 / .26 per s, supported with no foot down 5.5 / .8 / 4.4%, load in flight .33 / .51 / .46. Mid-swing passes over .1 body 11 / 2 / 12%.
    - Held-back optical, suit-like: lift-offs within 20 ms 56 / 39 / 27%; landings within 20 ms 29 / 38 / 21%; swing called contact 11.3 / 4.9 / 6.6%.
    - Remaining errors are SLOW feet: off the floor but called down 95% under .3 m/s, 68% at .3-.7, 31% at .7-1.5, 4% at 1.5-3, 1% above (tune takes; optical labels under .3 m/s are themselves doubtful).
    - Newton in the stories steadies the load (change 7.8 vs 31 per s without it) but does not yet improve which foot is chosen. Next: height as continuing evidence, load as part of the story (touching vs carrying as separate stories), CoM position between the feet as direct evidence.
  - Not testable yet: RAW ACCELEROMETERS. All of the above uses segment rotations, which do not contain the sensors' linear acceleration, where an impact would show directly. (Whether Shadow's fusion also smooths the rotations is NOT measured; suit jolts at landing were sharper than optical ones, foot x3.6 vs x2.2, so there is no sign of heavy smoothing. Check: gyro vs rotation change in a shadow_sensors recording.) `shadow_sensors` (motion_cap_nodes.py) streams every sensor's accel + gyro in the same message as the pose, but no saved .npz contains them. Use 'direct out' so frames aren't dropped. At 100 Hz a short impact spike may be partly missed.
- CORRECTION: late touchdown is NOT mostly the root average. With no root smoothing at all, touchdown error only falls 57 to 51 ms (held back).
- Flight figures in this block use a hindsight yardstick from the line-fit root, so they are not comparable with earlier entries.
- Open: load in flight (JW6 .34, popping_1 .32 against .16, .04); balance error on some two-foot stances (e.g. HS6 14389-14416, JW6 3109-3120); touchdown still about 30 ms late (root average alone is ~25 ms).

### 2026-11-05 — Video-corrected Subject 6 arms: raw vs swing-only vs vc through the pipeline

**File/range:** Subject6 takes 7, 11, 12, whole takes less the first 3 s, `make_options` defaults, 100 Hz. Versions from `~/Projects/GVHMR/outputs/s6_work/` (`sw/`, `vc/`); results and scripts `torque/`, `tools/shadow_compare/video_fix/torque_*.py`.
**Question:** does the elbow turn improve torque? It rolls the upper arm about its bone with the forearm held in the world, so no joint moves.
**Findings:**
- Net elbow torque is hinge-only (local y): the passive model removes x and z. So hinge share has to be measured against what the passive model discarded.
- Median per-frame hinge share, raw to vc: L .37/.24/.31 to .47/.46/.42, R .22/.31/.35 to .32/.42/.47. Six usable optical AMASS controls: L .37-.72, R .23-.76. Partly built in, since the turn is sized from the bend direction.
- Median hinge torque up 6-32%, discarded load down 5-19%. Shoulder net torque median within about 4%; the turn barely touches it because the shoulder's parent frame does not move.
- Exception: take 11's heaviest elbow frames. Left share in the 90-99 pct load bin .32 to .008. Load 18-70 Nm, mostly on the floor where the video box is lost (83% of left heavy frames). Dynamic part zero, large component along the bone. Sustained elbow load of that size looks doubtful; cause not investigated.
- Preferred roll of the load about the upper arm (capped load, principal axis) shifts by the applied turn, so the measure works, but optical controls read -4 to -48 at bent >= 45, median about -28. It cannot size the turn.
- Take 7 has a 200-300 Nm elbow jump at 341.4 s (end of take) in all versions: not caused by the correction.
**Follow-up, elbow axis (upright frames, hands off floor; then poses only on the longest AMASS takes, 753 files read, 522 left and 395 right arms with enough bent frames, ACCAD/BMLmovi/CMU/DanceDB):**
- The elbow's rotation axis (principal axis of its rotation vector, bent >= 45) sits at a roll of about -12 to -18 deg from the pipeline's local y in all four datasets and both arms (10-90 pct across takes about -25 to 0); twist share of the rotation only .03-.11. So the hinge axis `{'axis': 1}` is off by about 14 deg in the same direction everywhere.
- The rest of the -28 is geometry: on upright frames the load's axis follows the bend axis with the arm hanging and moves with arm height and bend, as a pure forearm-weight moment predicts (pipeline gravity vs hand-computed moment within 3-8 deg).
- Calibration of the turn on optical, all read on SMPL-H (the neutral body shifts the left reading by about 8 deg, so read on one body only): reading L dataset medians -3.8 to +9.8, R +1.6 to +15.9. S6 raw L +28, R +28; vc L +8, R +1. Axis roll S6 raw L -34, R -25; vc L -24.5, R -12; optical about -11 to -18. Raw is outside optical on both measures, independent of the video. vc is within about 10-13 deg, with the two measures disagreeing about which arm is left over.
- Body model share (S6): swapping rest bones moves direction error vs video by at most about 3 deg of 14-15. SMPL-H upper arms sit about 5 deg behind Shadow's straight-out bone, which matches the mirror-symmetric up-axis offset (+5.9). Take-to-take spread cannot be the model.
- Converter bind offsets, all files with a raw match checked (`video_fix/bind_survey.py`, `s6_work/torque/axis/bind_survey.txt`). The converter decides it, not the date: `_aligned` files carry them. WITH: Subject 4, Subject 10, Subject 2 take 3 `_aligned` variants in `pre/shadow_beta`. WITHOUT: Subject 1, 2 (main files), 3, 5 (base), 6, 7 (a takes). Subject 5's current `_yaw` files have no collar offset plus other unexplained changes (wrists -19 deg). Raw only, no SMPL file: Subjects 9, 11-22, Gaia; `convert_active20.py` uses the unaligned converter, so Subject 11's outputs have none. The live node always applies them. - Provenance (David, 2026-11-05): the bind offsets were designed by Claude, not from David's measurements. The code comments saying "measured by matching T-pose renderings via pose_adjust" should not be read as an independent measurement.
- Offsets tested against video on S2, S6, S7a, S11 (`video_fix/bind_test.py`, `s6_work/torque/axis/bind_test.txt`), none to full, median over takes. L forearm: S2 12.9 to 15.9, S6 15.3 to 25.0, S7 16.9 to 25.1, S11 15.3 to 19.8. R forearm: S2 14.9 to 15.0, S6 15.0 to 17.4, S7 23.2 to 26.0, S11 16.8 to 14.8. Upper arms move 1.7 deg or less. In S6 the forearm offset is mostly same-way (+8.4 up axis) not mirror-symmetric (-2.2), and the bind offset is mirror-symmetric, so it doubles the left error.
- Elbow past the pipeline's extension stop, % frames L/R: without offsets S1 3.5/11.6, S2 16.5/2.0, S3 14.2/18.5, S6 2.9/6.2, S7a 6.7/2.7, S11 8.5/7.9; with offsets S4 0.0/1.1, S10 0.3/0.0. Optical ACCAD, BMLmovi, CMU 0/0 (may be the fit's pose prior), DanceDB 15.4/13.3. So the stop favours the offsets and the video opposes them.
- vc raises right-elbow stop hits (S2 2.0 to 14.1, S6 6.2 to 11.8, S7a 2.7 to 9.8; left S2 16.5 to 10.0, S6 2.9 to 5.7, S7a 6.7 to 3.1). I first blamed the turn; WRONG. Right-turn test (`video_fix/rt_build.py`, `rt_compare.py`, `s6_work/rt_test/`): taking 13 deg off the right turn RAISES stop hits (S2 14.1 to 18.7, S6 9.1 to 10.1, S7a 9.6 to 11.8). The swings cause them, because the upper-arm swing holds the forearm in the world and so changes the elbow. S6 takes with the R upper arm swung, raw / swing only / swing + turn: 6.1 / 26.6 / 20.9; not swung 2.2 / 1.7 / 0.8. S2: 2.0 / 25.3 / 14.1. Worst case S2 take 2 at 46.5% in vc. The turn lowers hits. Open: what those frames do to hinge torque.
- Right-turn torque, upright with hands off floor, median hinge share vc to rt13: S2 .378 to .276, S6 .353 to .298, S7a .144 to .145. Reduction not supported; keep the vc turn.
- Three versions, S2 (3 takes) and S6 (10, no take 6), `video_fix/v3_build.py`, `v3_run.py`, `v3_compare.py`, `s6_work/v3_test/compare.txt`. turn = raw + turn, no swings. rigid = vc's upper-arm swings with the elbow left alone (forearm moves too), + same turn. Upright, hands off floor, hinge share L/R: S2 vc .41/.38, turn .35/.32, rigid .39/.48; S6 vc .48/.35, turn .46/.33, rigid .54/.36. Stop hits L/R: S2 vc 10.0/14.1, rigid 10.0/1.8; S6 vc 5.4/9.0, rigid 1.9/5.8. Upper-arm direction as vc. Forearm vs video L/R: S6 vc 12.0/13.6, rigid 15.6/15.3, raw 15.3/15.0. Deep inside: S6 L vc 0.9, rigid 3.2 (rigid not gated on penetration yet). Past the stop, the stop absorbs hinge torque: S2 R vc 0.20 to 1.09 Nm with the stop relaxed 10 deg, and 32% of those frames near zero to 4.5%. Relaxing was done in the test process only; no processor change.
- Gated rigid files built (`video_fix/build_rigid.py`; `s2_work/rigid/`, `s6_work/rigid/`; check `s6_work/rigid_check/`). The gate rejects every left upper-arm swing in S6 and all swings in takes 1, 3, 7, 10, 11, 12; S2 keeps R upper in all takes, L upper in take 3. Turn read from raw lands close to the video on the left (median about 2 deg under) and stays about 10 deg under on the right. On the neutral body the reading can be badly off with few frames (S6 take 10 left reads -17.9, on SMPL-H +3.8): read on SMPL-H.
- Unresolved: S7 left upper arm reads 21.5 here (masks and video alignment from the C7 files) against 14.7 in GVHMR_VIDEO_REFEREE.md. Differences between versions in one run stand; don't compare S7 absolutes across the two.
**Action:** none in code. Open: rotate the elbow hinge axis by about -14 deg about x (a 14 deg error puts about 24% of a hinge torque onto the wrong axis; hinge magnitude itself changes only about 3%). Scripts `elbow_axis.py`, `turn_control.py`; results `s6_work/torque/axis/`.

### 2026-05-19 — Upper-limb over-filtering on popping_1 (frames 500-1000)
- File: `/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/smpl_mocap_files/RP/popping_1_aligned_smpl_poses_aligned_yaw_aligned.npz`
- Frames: 500–1000 (5.0 s at 100 fps) — popping dance, has jerky wrist/lower-arm motion
- Question: are real jerky lower-arm/wrist movements being filtered out, or
  only noise? User notes wrist/elbow effort visualization looks smooth even
  in cartwheels because max_torque is high enough that effort isn't clipped.
- Diagnostic: new `upper_limb_filtering` test in `muscle_activation_tester.py`.
  Runs two passes — canonical vs (smooth_input_window=0, acc_smooth_window=0,
  adaptive_effort_smooth=False). Reports RMS, frame-to-frame jitter, fraction
  of frames in alpha_min regime, and top-K most divergent frames per joint.
- Observation:
  | joint     | raw_rms | filt_rms | ret% | jit_ret% | <lo% | alpha_est |
  |-----------|---------|----------|------|----------|------|-----------|
  | L_shldr   |   16.35 |     6.38 |  39% |       9% |  46% |     0.124 |
  | R_shldr   |   19.82 |     7.19 |  36% |       8% |  47% |     0.135 |
  | L_elbow   |    5.37 |     2.07 |  39% |       3% |  94% |     0.055 |
  | R_elbow   |    5.37 |     1.36 |  25% |       4% |  92% |     0.055 |
  | L_wrist   |    1.15 |     0.27 |  24% |       3% | 100% |     0.050 |
  | R_wrist   |    0.45 |     0.19 |  42% |       3% | 100% |     0.050 |
  Single-frame examples (real movement, not noise): R_wrist frame 674 raw=1.32
  Nm filt=0.19 Nm at kinematic angular displacement 12.4°/frame (~1240°/s
  raw motion). R_shoulder frame 617 raw=97 Nm filt=6.9 Nm at 4.6°/frame.
- Judgement: INCORRECT — the pipeline is over-filtering real lower-arm motion.
- Root cause: `adaptive_effort_smooth` uses a torque-magnitude threshold
  (`adaptive_effort_lo=10 Nm`) that's above the wrist's maximum possible
  torque on every axis (`wrist max_torque = [8, 15, 10]`, min axis = 8 Nm).
  So wrists are mathematically incapable of escaping the alpha_min=0.05
  heavy-smoothing regime, regardless of how fast the motion actually is.
  Elbows have the same issue on the twist/abduction axes (max [10, 40, 8])
  and on the flexion axis only escape during big swings. The filter design
  was built around proximal joints where torque magnitudes are large.
- Action: APPLIED fix #1. Switched `adaptive_effort_smooth` threshold from
  torque magnitude (Nm) to effort magnitude (||τ/τ_max||). Field semantics
  changed (`adaptive_effort_lo` / `_hi` now in effort units), defaults
  retuned from 10.0/40.0 Nm to 0.1/0.5 effort. Re-ran diagnostic on same
  range, results:
  | joint     | ret%       | jit%        | <lo%        | alpha_est       |
  |-----------|------------|-------------|-------------|-----------------|
  | L_shldr   | 39→**47**  |  9→**13**   |  46→**20**  |  0.12→**0.22**  |
  | R_shldr   | 36→**46**  |  8→**13**   |  47→**17**  |  0.14→**0.25**  |
  | L_elbow   | 39→**52**  |  3→**6**    |  94→**62**  |  0.06→**0.10**  |
  | R_elbow   | 25→**42**  |  4→**9**    |  92→**65**  |  0.06→**0.09**  |
  | L_wrist   | 24→**30**  |  3→**5**    | 100→**72**  |  0.05→**0.09**  |
  | R_wrist   | 42→42      |  3→3        | 100→**96**  |  0.05→0.05      |
  L_shoulder/R_shoulder/elbows now see real per-frame alpha variation on
  popping accents (top-divergence frames hit alpha_max). L_wrist's most
  energetic frames now alpha=0.4-0.8 instead of permanently locked at 0.05.
  R_wrist barely moved because its peak raw torque (2.26 Nm) sits just
  above the lo=0.1 floor — correct behavior, that wrist genuinely isn't
  doing much in this range.
- Files touched: `dpg_system/smpl_processor.py` (lines 337-341 defaults +
  comments, lines 7625-7641 docstring, lines 7700-7706 magnitude → effort),
  `dpg_system/logodds_evaluator/muscle_activation_tester.py` (added
  `test_upper_limb_filtering`, updated to track effort fraction).

### 2026-05-19 — R_knee fast back-and-forth on take 3 frames 5492-5532
- File: `/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/smpl_mocap_files/LR/take 3_smpl_poses_aligned.npz`
- Frames: 5492–5532 (~0.67 s at 60 fps) — quick rhythmic knee flexion/extension
- Question: user reports the right lower leg's quick back-and-forth at
  the knee doesn't appear in the muscle visualization. Is the effort
  fix from earlier enough? If not, what's the dominant filter here?
- Diagnostic: `test_lower_limb_filtering` (new wrapper around shared
  `_joint_filtering_diagnostic` helper, defaults to `smooth_input_window=3`
  for this 60-fps file). Plus an inline ablation script that varies one
  filter at a time.
- Observation:
  - Cascade (R_knee, all values starting from raw rms=20.90 djit=12.0):
    | filter added                       |  rms   | djit | comment                      |
    |------------------------------------|--------|------|------------------------------|
    | + smooth_input_window=3            | 14.58  | 5.35 | -30% rms, -55% djit          |
    | + acc_smooth_window=7              | 12.53  | 3.53 | -14% rms, -34% djit          |
    | + adaptive_effort EMA (canonical)  | 12.23  | 0.51 | -2% rms,  -86% djit ← killer |
  - Even with `adaptive_effort_alpha_max=1.0` the canonical config gave
    djit=0.49 — alpha_max doesn't help because effort is too low
    (eff_max=0.20) to escape the threshold.
  - 12–14 Hz oscillation visible in kin° column (peaks at 5510, 5520-22,
    5525-26, 5531).
- Judgement: INCORRECT — fast low-effort oscillations get squashed by
  the EMA because alpha responds only to magnitude. AMBIGUOUS for
  `acc_smooth_window`: marginal benefit relative to EMA — user observed
  it "does not seem to do useful work in the current overall filtering
  regime."
- Root cause: EMA's alpha is magnitude-only. A 12 Hz oscillation at 50 Nm
  peak / 250 Nm max never crosses the effort threshold; alpha stays near
  alpha_min; oscillation is wiped. Magnitude alone is the wrong signal —
  *rate of change* also needs to count.
- Action: APPLIED. Designed and implemented signal-change-aware alpha.
  New fields on SMPLProcessingOptions: `adaptive_effort_change_window`
  (K=5), `adaptive_effort_change_lo` (0.02 |Δeff|/frame),
  `adaptive_effort_change_hi` (0.10). In the EMA block, compute
  `deff_now = ||en_cur - prev_en||` per joint, push into a (K, J) ring,
  take median, map to `chg_blend`. Final blend = `max(eff_blend,
  chg_blend)`. Spike-resistant: a single-frame spike contributes 2
  large deltas (in + out) out of K=5; the median picks the 3rd value
  which is small, so a single glitch doesn't open the gate.
- Validation post-fix:
  - R_knee: filt_rms 12.23 → 7.10 (lower because EMA on a direction-
    reversing vector produces smaller magnitudes near zero crossings —
    physically correct), filt_djit **0.51 → 1.45 (+184%)**. Oscillation
    now coming through as visible jitter in the magnitude.
  - popping_1 upper limb (sanity, frames 500-1000): every joint
    improved on jit_retained. L_wrist 5%→12%, R_wrist 3%→9%, L_elbow
    6%→15%, R_elbow 9%→18%. Effort-only fix still in effect, change
    branch adds on top.
- Files touched: `dpg_system/smpl_processor.py` (added 3 fields lines
  342-348, modified EMA block ~lines 7707-7757),
  `dpg_system/logodds_evaluator/muscle_activation_tester.py` (refactored
  upper/lower limb tests around shared `_joint_filtering_diagnostic`,
  added `test_lower_limb_filtering` with `smooth_input_window=3`).
- Pending: user spot-check in live viz. If knee oscillation now reads
  as pulsing activation, design is good. If user wanted *sustained*
  activation through the oscillation, that's a separate design (apply
  EMA to magnitude not vector).

### 2026-05-19 — Pec L/R asymmetry from per-axis effort skew + shoulder slot bug
- File: any with shoulder motion (user-observed in symmetric-movement footage)
- Question: pec activation asymmetric between L and R for "apparently
  symmetric" movements. Is the activation formula too sensitive to
  small direction differences in torque?
- Diagnostic(s): code reading. Walked the chain from `smpl_torque`
  `combined_effort` output → heatmap `torques` input → flex_axis dot
  product. Inspected per-joint max_torque table and v4 muscle atlas
  flex_axes.
- Observation: two compounding issues.
  1. **Per-axis effort vector skew**: `efforts_net = τ / max_torque`
     (per-axis division). Whichever axis has the smallest max_torque
     gets the largest contribution to the effort vector → the vector
     direction is tilted toward that axis. The flex_axis dot product
     then projects onto this skewed direction instead of the raw τ
     direction.
  2. **Shoulder slot mis-ordering**: comment says "Arms: X=Twist,
     Y=Flex/Ext, Z=Abd/Add" and elbow/wrist values match it, but
     shoulder is `[70, 30, 60]` — twist torque (~30) is in the X slot
     would mean X=70, but biomechanically shoulder twist is ~30 and
     flex is ~70. Values appear to be in `[Flex, Twist, Abd]` order
     rather than the `[X=Twist, Y=Flex, Z=Abd]` order they're stored in.
  3. **L/R pecs have opposite-sign Y in v4 flex_axes**:
     L_Pec=[+1, -0.3, -0.5], R_Pec=[+1, +0.3, +0.5]. So the Y axis is
     precisely the axis where the two pecs respond to torque with
     OPPOSITE signs. The shoulder Y slot (currently 30, the smallest)
     is also the most-amplified axis in `efforts_net`. So any Y-axis
     noise → over-amplified → projected onto opposite-sign L/R pec
     flex_axes → large L/R asymmetry.
- Judgement: INCORRECT — `efforts_net` direction is not what should be
  projected onto flex_axes. The flex_axis lives in the same space as
  joint-local torques, not per-axis-skewed efforts.
- Action: APPLIED two fixes.
  1. New helper `SMPLProcessor._effort_with_raw_direction(τ, denom)`:
     magnitude = `||τ / max_torque||` (unchanged capacity-relative
     semantic), direction = `τ / ||τ||` (raw). Both `efforts_net`
     computation sites updated to use it.
  2. Shoulder max_torque corrected: `[70, 30, 60]` → `[30, 70, 60]`.
- Side effects:
  - `efforts_net` magnitude semantic unchanged → adaptive_effort_smooth
    behavior unchanged (uses ||en_cur|| and ||Δen_cur||).
  - `combined_effort` output direction is now meaningful w.r.t. raw
    torque direction. Heatmap dot product against flex_axes is now
    geometrically correct.
  - Smoothing diagnostics re-run on popping_1 upper limb and take 3
    lower limb: numbers essentially unchanged (≤0.02 shift in any
    cell). Confirms the change is direction-only, not magnitude.
- Files touched: `dpg_system/smpl_processor.py` (lines 3479, 3540 for
  shoulder slot fix; lines 6583-6594 + 7634 + new helper at ~6593 for
  effort vector reconstruction).
- Pending: user spot-check pec L/R symmetry in live viz on symmetric
  movement. If still asymmetric, investigate (a) torque vectors
  themselves differing between L/R shoulders, (b) v4 flex_axis values
  themselves being wrong.

### 2026-05-19 — v4 atlas flex_axis comprehensive audit + empirical polarity rule
- File: dpg_system/smpl_muscle_editor/generate_muscle_atlas_v4.py
- Question: are the v4 atlas flex_axes biomechanically correct for all
  upper-body muscles?
- Diagnostic: full muscle-by-muscle audit (76 muscles), then user ran a
  hand-rotation visualizer to empirically determine joint-local axis
  polarities for shoulder / elbow / wrist.
- Empirical findings (user's hand-rotation test, 2026-05-19):
  1. **L/R polarity rule** for shoulder/elbow/wrist: X axis (twist) has
     SAME polarity between L and R; Y and Z axes have OPPOSITE polarity.
     So mirror between L and R muscles is: X same, Y/Z negated.
  2. **Wrist axis convention differs from shoulder/elbow.** The
     smpl_processor.py:3457 comment says "Arms: X=Twist, Y=Flex/Ext,
     Z=Abd/Add" but for the wrist specifically, Y=Abd/Add (radial/ulnar
     deviation) and Z=Flex/Ext (wrist flexion/extension). This is
     because the wrist's local frame inherits from the forearm-twisted
     elbow frame, ending up rotated 90° around X.
  3. Elbow is correct (hinge joint, only Y axis active).
  4. Right shoulder muscles had correct signs after first round of
     fixes; left shoulder muscles needed Y and Z negated (mirror).
- Action: APPLIED. Two-pass fix:
  - Pass 1 (incorrect): hypothesized smpl_processor comment applied
    uniformly to wrist → swapped Y↔Z for wrist muscles. Wrong per
    empirical test.
  - Pass 2 (final): for L shoulder muscles (Pec, Lat, DeltAnt,
    DeltPost) negate X and Y, keep Z. For wrist muscles, restore v4
    originals (flex on Z, deviation on Y). Elbow muscles unchanged.
- Verification: after re-running generator, R shoulder values match
  user-validated R muscle behavior; L now properly mirrors R per
  polarity rule (X same, Y/Z opposite). Wrist matches user's
  empirical finding (flex/ext on Z, deviation on Y).
- Files touched:
  - `dpg_system/smpl_muscle_editor/generate_muscle_atlas_v4.py`
    (16 flex_axis literals across pec/lat/deltoid and wrist muscles)
  - `dpg_system/smpl_muscle_editor/muscle_atlas_v4_meta.npy`
    (regenerated)
  - `dpg_system/smpl_muscle_editor/muscle_atlas_v4.npy` (regenerated,
    contents unchanged — atlas matrix doesn't depend on flex_axes)
- Documentation TODO: update smpl_processor.py:3457 comment to clarify
  that the wrist's local axis convention differs from shoulder/elbow
  (wrist: Y=Abd/Add, Z=Flex/Ext).

### 2026-07-06 — Popping over-filtering + coherence-gated prototype (Subject10)
- File: `/Users/drokeby/Projects/BMO_Lab/GRANTS/NFRF_2023/Anonomized_shadow/Subject10_Popping/Subject10_take1_beta_smpl_poses_aligned.npz`
  (Shadow, 100 fps, 14688 frames, male)
- Frames: sustained popping 900–1700 (9–17 s); sharpest single accent
  ~4113 (~6500°/s). Popping-dense windows found via an arm angular-jerk
  scan (frames 900–1700, 1600–1700, 2600–2700, 4100–4200).
- Question: is the canonical filter stack smoothing out the real
  intensity of the dancer's popping? If so, can we recover it WITHOUT
  re-admitting the noise (soft-tissue ringing, magnetometer jitter,
  single-frame spikes, 2,2,1 cadence steps) we deliberately filter?
- Diagnostics: `upper_limb_filtering` (raw vs canonical); a cadence /
  duplicate-frame check; a coherence + forward-commitment feature scan;
  new `coherence_gated` test (canonical vs gated EMA `alpha_max`).
- Observations:
  1. **Cadence ruled out.** 1 near-duplicate frame in 14688; low-delta
     autocorrelation decays smoothly with no periodic spikes. This file
     is genuine (or already-reconstructed) 100 Hz — the sharp hits are
     real coordinated whole-body ballistic ramps (e.g. body delta around
     f4113: 35→57→73→91→67→58 deg/frame), NOT cadence artifacts.
  2. **Canonical over-filters popping.** `upper_limb_filtering`
     (900–1700): shoulders retain ~50% rms, ~18–21% of frame-to-frame
     jitter; single accents crushed (R_shoulder f1137 raw 106 Nm →
     0.33 Nm, α already pinned at its 0.5 cap).
  3. **Discriminator findings.** Cross-chain **coherence** separates
     cleanly (pop frames 1.6–2.7 vs quiet baseline 0.30). Forward
     **commitment / net-displacement was REJECTED** — high everywhere
     (baseline 0.88), low at the sharpest recoil pops (f4112=0.05), and
     collides with the reversal-at-speed glitch signature. Kept features:
     coherence (spatial) + ballistic-envelope smoothness (temporal).
  4. **Prototype attribution — the key result.** The `coherence_gated`
     EMA reconstruction is **bit-exact** to the processor (sanity
     `max|Δ| = 0.00e+00`). But decomposing the attenuation (L_shoulder,
     900–1700): raw 15.19 → **front-end (input+acc smoothing) 8.30
     (−45%)** → **EMA canonical 7.67 (−4% of raw)**. The adaptive-effort
     `alpha_max` cap the gate modulates accounts for only ~1/11th of the
     popping attenuation; the **front-end windows dominate**. Gating the
     EMA therefore yields only marginal recovery (rms 92→95%, jit 82→89%
     on shoulders), even though the gate fires correctly on 37–52% of
     popping frames and gives real boosts where coherence is high
     (R_shoulder f963 10.69→16.98, f1146 11.30→15.63, f1611 21.18→24.08).
- Judgement: AMBIGUOUS→partial. The gate MECHANISM is validated (safe,
  selective, sanity-exact) but INCORRECTLY TARGETED. Root cause of the
  popping loss is the front-end smoothing windows (`smooth_input_window=5`
  = 50 ms, `acc_smooth_window=7` = 70 ms), sized around this project's
  60 fps files and applied to a 100 fps file where a pop is 1–2 frames
  (10–20 ms) — wider than the accent itself.
- Action: (1) PROTOTYPE COMMITTED to the tester (`test_coherence_gated`
  + `_arm_kinematic_gate`, registered in `TESTS`). (2) SHIPPED the EMA
  gate into the live processor as an opt-in `coherence_gate_*` option set
  (default OFF — regression-verified byte-identical when disabled). The
  live gate is causal: cumulative per-joint mean for normalisation and a
  trailing envelope window (vs the prototype's whole-file mean + symmetric
  window). Gate-on reproduces the predicted modest recovery (R_shoulder
  filt_rms 9.04→9.43, jitter 1.55→1.76 = +13% of fast accents surviving,
  frames 900–1700). Only limb joints are gated; trunk/head stay canonical.
- STILL OPEN (the high-value work): the EMA is only ~1/11th of the
  attenuation. Apply the same coherence+envelope gate to the FRONT-END
  windows (`smooth_input_window`, `acc_smooth_window`) and/or fps-scale
  them (5→3 at 100 fps). That is where the bulk of popping intensity is
  recoverable.
- Files touched:
  `dpg_system/logodds_evaluator/muscle_activation_tester.py`
  (added `_arm_kinematic_gate`, `test_coherence_gated_filtering`,
  `_ARM_NEIGH` + soft-valve constants; registered `coherence_gated`);
  `dpg_system/smpl_processor.py` (7 `coherence_gate_*` option fields,
  `_COH_NEIGH` + `_coherence_envelope_gate` method, gate applied to
  `amax_j` in the adaptive-effort EMA block).

## Open follow-ups from this investigation

- `acc_smooth_window` is a global SG window applied uniformly to all
  joints (currently 7 at the live node). User wants this to be per-joint
  with a single global scalar that multiplies the per-joint windows
  (analogous to `adaptive_effort_alpha_max` being a global scalar on
  per-joint alpha_max). This wasn't addressed in this session.

## Validated behaviors

Things we've checked and confirmed work correctly. Each entry is a
guard against re-investigating the same case.

_(none yet)_

## Known issues / open investigations

Pending work — things we noticed but haven't resolved.

- **Soft-tissue vibration ringing on impacts** (2026-05-19):
  high-frequency vibration of sensors mounted on muscle mass during
  floor contacts or sudden decelerations (e.g. popping moves) shows up
  in the torque/effort signal as 100-150 ms of 15-25 Hz oscillation.
  Locally indistinguishable from real fast voluntary movement by a
  memoryless filter — the change-aware alpha (correctly) lets it
  through alongside legitimate motion. User flagged this as
  potentially-acceptable noise. Three angles for a future fix:
    1. **Contact-event-gated smoothing**: use existing floor-contact
       detection to apply a 100-150 ms post-impact attenuation window
       on the impacted side's chain. Exploits causality (ringing
       always follows impact). Most promising — uses information the
       current filter ignores.
    2. **Physiological ceiling**: voluntary muscle activation can't
       exceed ~10-12 Hz; current alpha_max=0.8 at 60 fps is already
       near that cap. Raising it lets in more vibration, not less.
    3. **Median filter after EMA**: 3- or 5-tap median to attenuate
       isolated one-cycle transients without smearing sustained
       signal. Doesn't help with multi-cycle decay.

- **Retire `acc_smooth_window`?** (2026-05-19, updated): originally
  planned as a per-joint refactor with a global scalar. Subsequent probe
  on `take 3` R_knee (frames 5492-5532, 12-14 Hz oscillation at 60 fps)
  showed that with the EMA active, `acc_smooth_window=7` provides only a
  ~9% rms / ~22% djit marginal benefit — the EMA flattens what the SG
  was going to flatten anyway. User observation: "acc_smooth_window does
  not seem to do useful work in the current overall filtering regime."
  Decision: don't refactor; consider defaulting to 0 and removing as a
  tuning knob. Validate the "no useful work" claim on a more diverse set
  of cases before deleting.

- **Signal-change-aware alpha for adaptive_effort EMA** (2026-05-19):
  The effort-based threshold fix handled the wrist/elbow case (motion
  scales with effort), but didn't fix the R_knee case where a 12-14 Hz
  oscillation happens at low effort (eff_max=0.20). Even with
  `adaptive_effort_alpha_max=1.0` the EMA stays near alpha_min for that
  oscillation because effort never crosses the threshold. Proposed:
  `alpha = max(effort_blend, change_blend)` where `change_blend`
  measures frame-to-frame torque-vector delta — catches fast oscillation
  regardless of magnitude. Discuss with user before implementing.

## Pipeline change log

### 2026-05-19 — `adaptive_effort_smooth` threshold: Nm → effort
- Files: `dpg_system/smpl_processor.py`
- What: `adaptive_effort_lo` / `_hi` switched from torque-magnitude
  thresholds (Nm) to effort-magnitude thresholds (||τ/τ_max||). Defaults
  retuned from 10.0/40.0 Nm to 0.1/0.5 effort. The blend uses
  `||efforts_net||` instead of `||torques_vec||`.
- Why: the Nm threshold was above the wrist's maximum possible torque
  on every axis, locking wrist/hand permanently in alpha_min=0.05
  heavy-smoothing regime regardless of motion speed. Effort is naturally
  joint-scaled. See investigation entry 2026-05-19 (upper-limb).
- Motivated by: 2026-05-19 upper-limb over-filtering investigation.

### 2026-05-19 — efforts_net direction now raw τ direction (not per-axis skewed)
- Files: `dpg_system/smpl_processor.py`
- What: new helper `_effort_with_raw_direction` rebuilds `efforts_net`
  as `(||τ/max_torque||) * (τ/||τ||)`. Magnitude unchanged (still
  capacity-relative), direction = raw torque direction.
- Why: the prior `efforts_net = τ/max_torque` (per-axis) skewed the
  effort vector toward whichever axis had the smallest max_torque. For
  the heatmap's flex_axis dot product this skew amplified L/R muscle
  asymmetry (most visible on pecs whose v4 flex_axes have
  opposite-sign Y while shoulder Y has the smallest max_torque). The
  flex_axes live in raw-torque-direction space; dotting them against
  a per-axis-skewed vector was geometrically wrong.
- Motivated by: 2026-05-19 pec L/R asymmetry investigation.

### 2026-05-19 — Shoulder max_torque slot order fix
- Files: `dpg_system/smpl_processor.py`
- What: shoulder `max_torque` `[70, 30, 60]` → `[30, 70, 60]`.
- Why: the axis convention comment is `[X=Twist, Y=Flex/Ext, Z=Abd]`
  and elbow/wrist values match it, but shoulder values were in the
  order `[Flex, Twist, Abd]` instead. Biomechanically shoulder twist
  is ~30 Nm and flex is ~40-80 Nm. Fix matches comment and the rest
  of the arm chain.
- Motivated by: 2026-05-19 pec L/R asymmetry investigation.

### 2026-05-19 — `adaptive_effort_smooth` adds signal-change-aware alpha
- Files: `dpg_system/smpl_processor.py`
- What: alpha is now `alpha_min + max(eff_blend, chg_blend) *
  (per_joint_alpha_max - alpha_min)`, where `chg_blend` is the median
  of |Δeff| over a K-frame sliding window mapped through
  `adaptive_effort_change_lo` / `_hi` thresholds. New fields on
  `SMPLProcessingOptions`: `adaptive_effort_change_window` (default 5),
  `adaptive_effort_change_lo` (0.02 |Δeff|/frame),
  `adaptive_effort_change_hi` (0.10). Shared per-joint alpha_max cap.
  No widget exposes the new fields — existing patches unaffected.
- Why: the effort-only blend doesn't catch fast oscillations that
  happen at low effort (e.g. R_knee 12 Hz back-and-forth at eff~0.2).
  Median (not mean) is the spike-rejection mechanism — a single-frame
  glitch contributes 2 large |Δeff| values out of K=5, so the median
  picks the 3rd (small) value and the gate doesn't open. Sustained
  oscillation overwhelms the median and triggers.
- Motivated by: 2026-05-19 R_knee oscillation investigation
  (take 3 frames 5492-5532).

### 2026-07-06 — coherence gate lifts adaptive-effort alpha_max (opt-in)
- Files: `dpg_system/smpl_processor.py`
- What: new opt-in `coherence_gate_*` option set (7 fields, all default
  OFF/no-op) + `_coherence_envelope_gate` method + `_COH_NEIGH` limb
  neighbourhood map. When enabled, the adaptive-effort EMA lifts the
  per-joint `alpha_max` cap toward 1.0 by `gate*(1-alpha_max)`, where
  `gate = coherence_vote * envelope_vote * strength` in [0,1]. Coherence
  = min normalised angular speed across the joint's kinematic neighbours
  (spatial); envelope = trailing windowed-mean/peak angular speed
  (temporal). Only limb joints (arms validated, legs analogous) are
  gated; all others stay canonical. Causal: cumulative per-joint mean for
  normalisation, trailing envelope window.
- Why: the per-joint `alpha_max` cap (0.5 on shoulders) crushes genuine
  popping accents (Subject10 R_shoulder f1137 106→0.33 Nm). A global cap
  raise would re-admit soft-tissue ringing, magnetometer jitter, spikes
  and cadence steps; the gate opens only for coordinated, ballistic
  motion those noise sources don't produce. Modest effect (the EMA is
  ~1/11th of the total popping attenuation — front-end windows dominate)
  but establishes the validated gating machinery for the front-end work.
- Verification: gate-off byte-identical to prior output (regression); the
  in-tester EMA reconstruction (`coherence_gated`) is bit-exact to the
  processor; gate-on reproduces the predicted recovery.
- Motivated by: 2026-07-06 popping over-filtering investigation.

### 2026-07-06 — adaptive front-end filter (switchable opt-in)
- Files: `dpg_system/smpl_processor.py`,
  `dpg_system/logodds_evaluator/muscle_activation_tester.py`
- What: new opt-in `adaptive_frontend` (+ `adaptive_frontend_cutoff_lo`
  /`_hi`/`_beta`, all default OFF/no-op). When enabled, replaces the fixed
  `smooth_input_window` moving-average with a per-joint One Euro Filter on
  the pose whose per-DOF cutoff is `cutoff_lo + gate·(cutoff_hi-cutoff_lo)`
  — driven by the coherence gate, `beta=0` so speed does NOT open it. One
  recursive state, streaming-only, main path; trans keeps the fixed MA.
  The two failed intermediate light-window crossfades (input + accel) were
  reverted. Tester: `frontend_compare` test + `ADAPTIVE_FRONTEND_CFG`.
- Why: the front-end windows destroy real popping accents (f1137 crushed
  27× and phase-lagged 4 frames) but are needed to suppress 1-frame
  optical glitches on marker files. A single adaptive filter recovers the
  accent (gate high → high cutoff) while staying glitch-safe (gate=0 on a
  lone-joint spike → low cutoff → suppressed), with no dual-pipeline /
  state-continuity problem. Speed-driven adaptivity (native OEF) can't do
  this — a glitch is also fast; the coherence gate is the discriminator.
- Verification (Subject10, config `adaptive_frontend + coherence_gate +
  smooth_input=0 + acc_smooth=3`): default-off byte-identical (regression);
  f1137 0.3→19.1 Nm with the peak at the correct frame; 50° injected
  optical glitch fully suppressed (excess −0.05 vs legacy −0.34); quiet
  region +4%; region-wide limb peaks +2-3.3×, jitter +3-3.5×.
- Open: tune `cutoff_lo/_hi` + `acc_smooth_window`; regression-test across
  AMASS noise types (see "Where we left off"). L_shoulder peak can slightly
  overshoot raw at gate transitions — watch during tuning.
- Motivated by: 2026-07-06 front-end gating investigation.

Code changes made as a direct result of investigations. Date, file,
what changed, why, and which investigation entry motivated it.

_(none yet)_

## Conventions when extending the tester

- Match the live node: use `make_options(fps)` and only override what
  the test specifically needs. Don't drift from the node defaults.
- Stream frame-by-frame via `process_frame`; never use batch shortcuts
  that bypass the per-frame state we want to inspect.
- When exposing a new processor internal, prefer reading it off the
  processor between calls (e.g. `getattr(pr, '_some_attr', None)`)
  rather than modifying the processor to return more.
- One-shot probes are fine, but if a check is worth re-running, put it
  in `TESTS`.

## References

- Diagnostic template: `dpg_system/logodds_evaluator/muscle_activation_tester.py`
- Pipeline source: `dpg_system/smpl_processor.py`,
  `dpg_system/dynamic_frame_evaluator.py`
- Default test files (from tester):
  - `dpg_system/Subject_81_F_19_poses.npz` (clean walking gait reference)
  - `HS_take6_smpl_poses_b.npz` (alt)
- Candidate stress-test file: `take 3_smpl_poses.npz` (see
  `smpl_contact_test_data` memory)
- Related: noise estimation work in `dpg_system/noise_estimation/`
  (`VALIDATION_NOTES.md`) — those flags drive *which* sections deserve
  investigation here.
