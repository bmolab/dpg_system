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
- ~~Belt is untested on real data: no archive take has it.~~ **WRONG (David, 2026-12-30):** Subject 10 onwards wear the tracker on the back; S1-7 on the right thigh. Every S10 figure from shared_body before 2026-12-30 used the thigh setting. S10 has tracker position only; tracker orientation starts with S11.
- Fine balance: in S10 house some moments are so even between two stories that a rounding error tips them (first pass; offline too). A 1 micrometre jitter changed a foot's load by over .2 on .8% of frames there, none elsewhere. Suspect: a reading far from
  every story pulls less the further off it is, so a lost story can stay lost. Not changed; worth a look.
- A cut of metres between takes spikes the torques about 3400 Nm in every method, old ones included: use reset_state.

### 2026-12-28 — shared_body: whose vertical acceleration sets the total load? (tested only, live code unchanged)

Question (David): does the new method still use required support? Yes: total load = mass x (g + vertical acceleration). But shared_body still takes that from the 60 ms curve fit, and then pulls it back towards full weight when contact is confident.
Tested: the model's own vertical acceleration instead, without that pull. Everything else the same; the replay equals the live run exactly (159 of 159). Scripts prototype/vert15.py, score15.py, pertake15.py, ay15.py; data work/vert15*.
References: clean optical takes with hindsight, method run on suit-like copies; marked suit moments, body above the one carrying foot, pose only (no tracker).

- Total load error, suit-like optical, live -> model: tune .242 -> .185, held back .368 -> .300 body weights. Better in 22 of 22 takes.
- Standing on average too heavy by .07-.10 of body weight live, 0 with the model. Suit marks (one foot, quiet): +.09 / +.06 -> +.01 / 0.
- Eased (needs .3-.8, foot down): error .448 -> .239, held back .613 -> .334; better in 18 of 18 takes. Suit marks .32 -> .22, .36 -> .25. Still too heavy: these spells last ~0.1 s and the load arrives ~50 ms late.
- The pull alone is NOT the main fault: removing it but keeping the fit gives more flicker and more lost support.
- Seven suit stretches: leg flicker 4.09 -> 3.68 Nm (lower in all seven); supported but under half 2.2 -> 2.4%, under .8 4.3 -> 6.7%.
- WORSE: hard pushes under-read more, on average -.40 -> -.56 / -.57 (typical size of the error unchanged; better in 8 of 19 takes). Load left in flight, held back, .19 -> .32, nearly all one take (skipping .22 -> .61 error): a foot is wrongly believed down there and the curve fit was hiding it.
- Reason for the weak pushes: a supported body is assumed to accelerate up or down by about 3 m/s2 (`ay`). At 6 / 10: pushes -.46 / -.40, contact against the marks unchanged, flight not helped, load flicker .059 -> .097 / .133 (live .083). A trade, not a cure.
- Counting "nothing holds" once instead of twice (acceleration and shares): no real difference.

### 2026-12-28 — Archive takes: which capture errors cost most, and is there vibration to remove?

Question (David): can noise sources be identified in the recorded sessions, which are worst, which are handled, can the sessions be corrected?
**One error at a time** (prototype/source16.py, score16.py; 14 optical takes of 15 s, DanceDB + SFU, sizes from the error ledger; compared with the same method on the clean take, scored after 6 s). Leg torque off, share of the average leg torque, logodds_valved / shared_body:
leg glide (skating) 30 / 26%; fixed leg misalignment 28 / 21% (3 deg ASSUMED, never measured); pelvis tilt 33 / 14%; tracker shake 12 / 10%; tracker place on thigh 18 / 5%; heading 5 / 2%; slow height 1 / 1%; all measured ones together 49 / 34%.
- Limits: shared_body starts from a 3 deg forward tilt guess and the added tilt was 3.5 deg, which flatters it; tilt was added to the whole body, a pelvis sensor alone would tilt only the pelvis. The errors have the form the model assumes.
- **Total load is a different story: delay, not noise.** Error against the truth (130 ms centred fit), clean / all errors: logodds_valved .244 / .265, shared_body .195 / .199 body weights. A centred (hindsight) fit on the SAME faulty tracker: .07-.08 at 130-210 ms.
**Vibration in the suit takes** (vib16.py, ring16.py; both feet planted, movement the feet share = tracker or pelvis, contact from the ledger):
- No steady shaking tone. Sharpest: 40 per s in S1 and S2 (x2.6-4.8 its surroundings, 20 per s in S5), probably left over from the 60 to 100 per s conversion; not confirmed (whole takes show only x1.4-2). The 50 ms root mean cancels exactly 20 and 40 per s.
- After a hard landing the shared false acceleration is about 6 times the calm level in the first 50 ms, back near normal after 200-300 ms. It rebounds once (60 ms, so ~8 per s) and dies: S4 -.55, S1 -.48, S10 -.42, S7 -.38 of its size; hardly returns (+.1 to +.2). Calm stretches also show -.28, so part of that is the smoothing itself. No fixed tone to filter out.
- After the 50 ms mean it is worth 11-22% of body weight just after landings, 2-11% when calm (worst calm S4 11, S10 9, S1 8).

### 2026-12-28 — Improving recorded takes offline WITHOUT damaging the dynamics (David's condition)

Tests, on 14 optical takes (15 s) and suit-like copies: a clean take must hardly change; accents keep size and time; real sliding survives; leg torques get closer to the truth. Nothing applied to any real take. Scripts prototype/legs17.py, try17.py, oracle17.py, hind17.py, hind17b.py; data work/err16.
- **Leg angles corrected from planted feet: FAILED, dropped.** (whole-take fit, small drifting correction per hip, knee, ankle.) Feet steadier (.176 -> .092 m/s) but leg angles worse (2.80 -> 3.27 deg), clean takes changed by 1.1 deg, real sliding cut to 17-27%. Eight settings, same result.
  Told the true movement of every planted foot, the best of three settings only gives 3.44 -> 3.09 deg: many joint errors put the foot in the same place. A steadier foot is NOT proof of a better leg. Do not retry from feet alone.
- **Hindsight on root and loads, limbs untouched: works.** Heading, tilt, thigh place from the take's end estimate; tracker smoothed by a centred 210 ms curve; loads from centred acceleration, no pull to full weight. Faulty copies, live shared_body -> offline: leg torque off 18.7 -> 14.9 of 37 Nm;
  total load off 17.2 -> 5.5% of body weight, each foot 12.2 -> 6.5%; torque accents lost (under half size within 50 ms) 23 -> 13%, false ones 194 -> 193, timing 20 ms late -> 0; pushes over 1.4 body weight .87 -> .94 of true.
  - 130 ms instead of 210: fewer lost (8%) but false accents 481. Too jumpy.
  - Without the constants: 17.0 Nm, so they earn 2 Nm. But one take of 14 got a tilt of the wrong sign, and clean takes change by 5.5 Nm (median .8 deg tilt learned where there is none). 15 s is little to learn from; whole takes untested.
- Limit: the "truth" is the clean take through the same offline processing (130 ms), so it favours offline over live. What remains (15 Nm) is mostly leg angle error.

### 2026-12-28 — Scratch copies of suit takes for David to judge (S6 take 9, S5 take 6, S10 takes 1 and 4)

Files and page: contact_labels/work/copies18 (git-ignored); `python before_after.py` there, port 8771. Scripts prototype/copies18.py, calm18.py, pick18.py, check18.py, smooth18.py. Originals only read; limb angles bit-identical; root turn/tilt, thigh offset and light tracker smoothing changed.
- **Constants from each half of the take, neutral start:** S5 t6 heading +10 / +18 deg, tilt +2.1 / +2.0, side +2.4 / +2.3; S6 t9 heading -2.7 / -.9, tilt +3.9 / +2.2, side -1.5 / +1.4 (disagree); S10 t1 and t4 near 0. Used: mean, scaled down by disagreement. Thigh offsets mostly disagree between halves.
- Effect on the body: S5 t6 planted sliding .227 -> .177 m/s. S6, S10 unchanged. Right-leg lifts: no gain (standing foot 1 cm lower in S6 and S5).
- **CORRECTION: 210 ms smoothing of the tracker is too much.** It keeps only 71% of the strongest true root accelerations on clean optical takes (130 ms 84%, 90 ms 95%); the earlier test hid this because its truth was itself smoothed over 130 ms. Copies now use 90 (S6, S10 t1), 130 (S5), 50 ms (S10 t4).
- **TRAP: S10 take 4 house has NO tracker data** (`_trans_method`): root rebuilt from video and feet travel, so planted feet agree with it by construction. Never use it to judge tracker noise or smoothing. S10 takes 1 and 5: Vive, already low-passed at 8 Hz both ways.
- Loads, two versions: quick (130 ms fit) and calmer (210 ms). Leg flicker live / quick / calmer: S6 2.45 / 3.04 / 2.34, S5 5.77 / 6.78 / 5.54, S10 t1 4.83 / 6.60 / 4.88, S10 t4 7.51 / 9.83 / 8.34. On optical copies the quick fit made 2.5 times as many false accents, so the extra may be noise: David's eye decides.
- Average load over a take must be 1.00: live 1.03 / 1.05 / 1.06 / 1.01 (S6, S5, S10 t1, t4), offline .99 / .96 / .99 / .92. The shortfall in S10 t4: over half is moments when no foot is believed down though the body needs support.

### 2026-12-28 — David's verdict on the copies, and which suit takes have a real heading error

- **David, by eye: Subject 5 looks better turned; the CALMER loads (210 ms centred fit) look truer than the quick ones.** Calmer is now the offline choice. Checks on it: leg flicker near live (S10 t4 +11%), new accents not in live 0-1%, 20-30 ms earlier than live.
- **Heading test that does not rely on the shared_body estimate** (prototype/turn18.py, turnall18.py): sweep the turn, find where planted feet slide least, fit on one foot and score on the other, and likewise by halves of the take. S5 t6: sliding .313 -> .262 m/s on the other foot.
- S5 t6's error drifts (about +9, +20, +6 deg over 114 s), but a drifting turn gains only 1-2% more than a fixed one: keep it fixed.
- **All 58 takes (middle 240 s of longer ones).** Feet and halves agree and sliding drops on the held-out part, in 24: Subject 1 all 11 (+6 to +16), Subject 5 takes 1, 2, 3, 6 (+8 to +16), Subject 6 takes 1, 2, 4, 5, 6, 11, 12 (-6 to -14), Subject 7 jathiswaram and padam (-8). Gains .7 to 17%, largest S5 t6, S5 t3, S1 t7, S5 t2. No dependable turn in Subjects 2, 3, 4, 10, nor S5 t4, t5, t7, S6 t8, t9, t10. Per-take table: work/turnall18.pkl.
- This tests the turn only, not tilt or thigh offset.
- **CORRECTION, S6 t9 "planted height varies 10 cm":** mostly the opening floor work, where raised feet with the pelvis at 25 cm were believed planted (sole up to 80 cm). One-foot plants vary 2.8 cm. Room place, time and pose explain almost none of it. The real fault there is false foot contact while on the floor.

### 2026-12-28 — What the heading correction is worth: a little torque, NO contact improvement

prototype/worth18.py (runs), worth18s.py (scores). A turn about the vertical leaves gravity's joint torques alone; it changes foot sliding and the direction of the sideways acceleration relative to the body.
- **Known error on 14 optical takes, 8 / 16 deg.** Leg torque off: older method (logodds_valved) 8 / 15%, live shared_body 3 / 5% (it already finds most of the heading itself), offline pass with no heading correction 9 / 17%. Contact differs .2-2% of the time. Average leg torque and total load unchanged: the error redistributes torque, mostly at the hip.
- **David's marks, 39 moments in takes that need the turn, before -> after:** contact timing 79 -> 79 ms older, 45 -> 45 live, 36 -> 38 offline; raised foot given load 16.6 -> 17.0, 8.5 -> 8.6, 6.8 -> 7.1%. No gain. On these takes the turn changes leg torque by 9% (older), 5% (live), 11% (offline); whether that is nearer the truth there rests on the optical test, suit takes have no true torque.
- The method matters far more for contact than the turn: older -> live halves both errors. Offline -> better timing and fewer loaded raised feet than live, BUT a carrying foot gets no load more often (1.8 -> 2.7%; Subject 1 4 -> 7%). Same fault as the S10 house shortfall. Look at this before applying the offline pass widely.

### 2026-12-28 — Identifying and correcting physically impossible landings (offline, awaiting David's eye)

David's direction: the most valuable change is removing the sudden displacement-and-return of the foot on landing, since it upsets other pipelines too; identify the severe, clearly impossible cases rather than subtract something simple.
Scripts prototype/jump19*.py, predict19.py, ident20.py, settle20.py, test20.py, apply20.py. Page: contact_labels/work/jolts20, `python jolts.py`, port 8772.
- **Jolts are different every time:** a per-performer template, even with arrival speed and leg pose, removes 9% at most on takes left out. Across the floor mostly shin and thigh sensors, up-down mostly the tracked root.
- **Tried first, dropped:** a correction on every landing (least total sliding path). Either moved clean feet 1.7 cm, or was too weak.
- **Identifier:** in the 350 ms after touch-down, and only if the foot then settles: slides away and straight back while low (limit 2.3 cm), sinks below its own settled height (2.8 cm), pops up and drops (6 cm, weak evidence: real hops do it). Limits = what 99% of 1,075 settled landings in 197 optical dance clips stay under (pop-up 99.7%). Before the pop-up limit was loosened: 430 of 2,075 settled suit landings beyond them, against 3% optical.
- **Correction:** identified landings only, strength rising smoothly with how far beyond the limits. Foot path with least total sliding, height to where it settles; shared between thigh, shin, foot and root by least effort, fading out in .4 s. The other planted foot is held.
- **Known jolts on 14 optical takes:** no jolts, 1 of 168 landings touched; severe jolts, 19 identified, all nearer the truth, foot error 3.4 -> 1.6 cm, false pelvis acceleration 6.9 -> 5.9, leg 13.4 -> 9.0. Leg angle error does NOT improve (.93 -> 1.13 deg): which sensor was jolted is not known. Finds only 18% of landings off by over 2 cm: severe ones only, by design.
- **58 suit takes (first 180 s of each): 404 of 4,094 landings identified, 47 still beyond the limits after.** S4 123 of 613, S7 78 of 519, S5 66 of 807, S6 42 of 731, S10 36 of 180, S3 30 of 486, S1 22 of 646, S2 7 of 112. Typical leg change 1-3 deg, but up to 14.5: too much for a sensor jolt, those may be a wrong contact instead. S6 t5 at 101.6 s has no floor load at all, probably floor work wrongly flagged.
- Small changes up to .7 deg / .8 cm leak outside the identified landings.

- **David's eye on the first page:** both S6 examples were floor work (feet up to 1 m in the air, contact estimate wrongly says planted), and a clear LEFT stomp in S7 take2 just after 77.9 s was missed (12 cm in 50 ms; held only 250 ms, touch-down before the contact estimate). Second identifier (ident21.py): touch-down from the foot itself, holds from 150 ms, foot must be at floor level, limits rising with arrival speed. Flags 2% of real optical landings; S4 41%, S7 34%, S10 28%, S5 24% of settled ones (fixed limits). The correction on top of it (settle21, test21, apply21) is written, NOT yet run or checked.

### 2026-12-28 — Subject 4: whole body rises when the right (tracker) leg lifts

David: it is wrong, and it makes checking by eye hard; this subject has very thick thighs. Scripts rise22*, thigh22, both23, free24, lift22. Page: contact_labels/work/lifts22, `python lifts.py`, port 8773.
- In all 11 takes the standing LEFT foot rises with the lifted right leg: middle 3 cm, up to 6.7 cm by take. Subject 4's body model has the thickest thigh (12.0 cm bone to skin at the front, others 8.8 to 10.5).
- **TRAP: fitting the tracker's place from left-foot stances alone** cuts the rise (3.2 -> .7 cm) but spoils right-foot stances (planted height spread 1.23 -> 2.27 cm). Fit from BOTH feet.
- With both feet: the place is nearly right while the right leg carries; it is different when the leg is FREE. Model "free x lift": extra displacement in the thigh frame, scaled by how free the leg is, plus a part growing with forward lift; shared by the subject's other takes, 1.5 cm freedom per take.
- Held-out halves, 124 lifts: rise 2.9 -> .4 cm, typical size 3.0 -> 1.3; right stances 1.00 -> 1.04, left 1.97 -> 1.76 cm. Whole copies: strong pelvis accelerations 31.5 -> 30.1, right spread 1.23 -> 1.19. Single lifts still miss by a few cm either way.
- The free-leg shift across the thigh has the same sign and size (5-9 cm) in S1, S3, S5, S6, S10 too, so part of it may be the pelvis sensor under-reading the hip drop, not flesh. Not separated.
- Rise in others, held-out before -> after: S1 1.8 -> -.2, S3 3.2 -> .2, S6 1.6 -> .1; S5, S7, S10 hardly rise. S1 left stances and S5 get slightly less steady: not for them as is.
- Both feet planted, left and right heights differ by 2.65 cm in S4: a leg or pelvis angle error, the tracker cannot fix it.

### 2026-12-28 — Subject 4: big jolts, found from movement alone and undone on the sensor that moved

David: really large jolt displacements in some of these takes. He was right, and ident21 missed the largest (up to 35 cm): they make the landing look unsettled, break the contact estimate, or fall mid-stance. Scripts spike26 (finder), settle26 (two passes), base26/base26b/probe26 (limits), test26 (known jolts), jolts27 (run). Page: contact_labels/work/jolts27, `python jolts4.py`, port 8774.
- **Finder, no contact estimate:** a foot near floor level is thrown and comes back within .4 s. Limit on how fast the round trip is: 14 m/s2 while the foot stays within about 4 cm of the floor, rising to 45 if it lifts. Real optical feet .16 a minute when low, S4 7.8, S10 8.1, S7 2.5.
- TRAP: the optical reference has marker glitches (over 1,000 m/s2); 23 of 197 clips left out.
- **Correction follows the sensor that went out and back** (tracker, thigh, shin, foot), sharpness scaled with the jolt. If the other planted foot jumps along, the root moves.
- Known single-sensor jolts, 12-25 cm, foot off: tracker 19.0 -> 1.6 cm, thigh 17.8 -> 2.6, shin 17.8 -> 3.7; found 91 / 88 / 75%. Leg angles now improve too (thigh 13.2 -> 8.9 deg, shin 25.9 -> 15.3). 5-12 cm jolts mostly still missed (11-44% found).
- **S4, 11 takes, 16 min, on the rise-corrected copies:** big jolts 128 -> 8, jolted landings 84 -> 11, highest accelerations (99.9%) pelvis 59 -> 48, ankles 82 -> 75 and 96 -> 75. Outside the touched 28% at most .5 deg, .1 cm.
- To judge by eye: several of the largest (t13 58.3 and 61.8 s, t3 63.2, t1 87.2) take 240-330 ms and need 25-43 deg of leg change: may be REAL quick steps. t7 66.8 s: knee peak rises 245 -> 477 Nm, a bad correction.

- **David's verdict on 20 moments (work/verdicts28.json): this version is WRONG for most.** Nearly everything blamed on shin or thigh was a real quick step or a heel/toe swivel. Dropped: any leg angle change, the middle of the foot as the contact point, anchoring feet that are off the floor.

### 2026-12-28 — The real jolts: the RIGHT foot lands and throws the tracker (root only)

David: jolts come from sudden contact of the right foot deflecting the Vive tracker on its strap and soft tissue. Confirmed. Scripts verd28, trk29 (finder and correction), chk29, fix29. Page: contact_labels/work/jolts29, `python tracker.py`, port 8775.
- **Sign:** the right foot lands while the left foot stands, and the standing foot is thrown exactly as the root is (legs still against the body). Foot judged by the sole point that stays stillest, so swivels do not count.
- Verdicts: all 6 right-foot jolts and the later one in 20 found, 9 missed (left-foot landing), no false ones.
- With the other foot standing: S4 right landings 48% throw the tracker, left 1%; real optical 0 of 814 right, 1 of 855 left. Others, right landings: S7 10%, S1 9%, S6 5%, S3 and S5 4%, S2 and S10 0; left 0-1%.
- **Correction:** the standing foot's displacement taken off the root over about .4 s. Leg angles never touched. S4: 126 -> 4, standing foot thrown 3.9 -> 1.3 cm, 9% of the time touched, pelvis acceleration 99.9% 58.8 -> 52.7. Landing right foot, NOT used by the correction: 9.7 -> 8.0 cm off its settled spot, the same as landings without a jolt (7.9).
- Known tracker jolts on optical: only 27-56% found; found ones 5.0 -> 2.1, 8.4 -> 3.3, 15.0 -> 6.1 cm, better in 77-88%; false body acceleration NOT reduced there (16.6 -> 17.3 m/s2).
- Not covered: right landings with no standing left foot (hops), and left-foot jolts such as 9.

- **David's verdict on this page (jolts29):** vertical fixed; most right landings still shake HORIZONTALLY (4, 5, 7, 8, 10-13; 6 less; 15 big), "thigh or calf sensor shake?". 9, 14 clean. 3: body rise before the band made worse. 19: the right leg lifts the body, not a jolt.

### 2026-12-28 — Horizontal shake left in the landed foot: thigh and shin sensors

Scripts shake30, calf31 (evidence), trk32 + calf32 (correction), s4_32, fix32, net33. Page: contact_labels/work/jolts32, `python shake.py`, port 8776.
- **Evidence:** foot low, turning less than 12 deg by its own direction, landing faster than 1 m/s: real optical feet go sideways and back .4 cm (99% within 1.5), S4 right after a tracker jolt 3.9 (81% over 3 cm), split about evenly between thigh and shin.
- **Separation from real steps and swivels:** these turn the foot 38-98 deg in most cases; shakes 2-16 deg.
- **Correction:** from real contact (the fall stops) to the last frame at rest, needs the other foot standing still. Thigh and shin turned; body, foot angle and the straight line contact-to-rest (real sliding) kept. TRAPS: starting 30 ms after touch-down hides the shake; a window running into the next step smears the step back over the stance.
- Known shakes on optical: found ones foot 6.3 -> 2.3 cm, better in all 15, but only 41% of those over 3.5 cm found, and **hip and knee angles do not get truer (3.2 -> 3.4 deg)**: it fixes the foot's place, not which sensor shook. Clean takes: 4 of 193 landings touched, up to 4.3 cm.
- S4: 157 -> 20 shakes, 10.7% of the time touched, right ankle acceleration 99.9% 92.9 -> 88.0, loads and knee torques nearly unchanged. On the page the improvement is modest (typically 1-3 cm); 11 (old 15) and 9 (old 12) hardly change.
- **What is left is drift:** the foot ends 3-4 cm from where it hit (90%: 5.5-10.5), real feet .6-.8 (90%: 2-3). Kept as possible real sliding: David to decide.
- Old 3: the jolt correction ran into the next right leg lift, held the body 8 cm down and let go. It now ends before the foot leaves. The body rise itself (18 cm in both) is untouched; its fall looks close to free fall, so a small hop is not ruled out by physics.

- **David's verdict on jolts32 (work/verdicts32.json):** 1 is a real hop, sideways movement included. 2-4 good, 8-11 minor. NOT jolts: 7 (forward slide), 12 (swivels), 13 (swing), 14 and maybe 19 (sensor turns as leg muscles take weight), 5 and 6 maybe natural. **The issue he means is the STOMP; other foot instability is a different source: do not mix them.**

### 2026-12-28 — Stomps only: how hard the landing kicks the tracker

Scripts stomp34, slip35, opt36, fix36, page36. Page: contact_labels/work/jolts36, `python stomps.py`, port 8777.
- **What makes a stomp:** peak acceleration of the tracked body at landing. David's clear stomps 122-234 m/s2; the ones he called not jolts or natural 18-82 (exception: the muscle-loading one, 129). Coming-down speed and the foot's own stop do not separate them. Real optical bodies in hard landings (over 1.6 m/s) reach 77 at most. Both corrections (trk32, calf32) now scale with the kick, half strength at 100.
- S4, 16 min: 84 landings kick over 100 (65 right). Corrected 53: standing foot off its place 11.5 -> 7.8 cm, landing foot 10.5 -> 7.3; pelvis acceleration 99.9% 58.8 -> 48.4; 4.8% of the time touched. On the page, peak floor load of corrected ones typically 3-4 -> 1.4-2.4 body weights.
- **Fault found and fixed:** the correction held the body to the standing foot's old spot, then let go: the planted right foot jumped up to 18.6 cm at .4 s (6 of 54 over 3 cm). Now the landed foot is a second anchor, trusted more and more from 60 ms after touch until it lifts (trk32 `landed`; old version kept as trk32_noanchor, check snap37). Worst added jump 3.7 cm, 3 over 3 cm. Known jolts of 10-20 cm, found ones: 15.0 -> 4.2 cm (was 6.1), better in 98% (was 78%); still only 55% found.
- Remaining bad: take3 57.5 s, the two feet disagree about where the body belongs and the landing foot gets worse (18.6 -> 25.1 cm); take7 69.4 s no gain at the knee (462 -> 475 Nm).
- **31 hard kicks NOT corrected** (still 9.5 cm): 21 because the other foot is not standing, so nothing tells where the body should be.
- Kicks over 100 elsewhere, right/left landings: S5 6/3%, S3 2/1%, S1, S6, S7 1% or less, S2 and S10 none; S4 17/11%.
- Left foot slipping forward in 6 of jolts32: 7 cm in the original, 12 after the body-rise correction (lifts22). Over all right-leg movements that correction lowers the left foot's sideways travel (6.0 -> 5.3 cm; better 48%, worse 27%) and up-down 6.0 -> 3.3: kept.
- TRAP: ProcessPoolExecutor workers here start fresh (spawn): module settings changed under `__main__` do not reach them.
- During this work another session changed smpl_processor.py (exact_mass option, off by default; contact keeps the old masses).

- **David's verdict on jolts36 (work/verdicts36.json):** vertical jolts corrected well (3, 6, 8, 16; 5 improved). Left over: slow drift of the planted foot after contact, mostly forward (1, 2, 4, 7, 9, 14; 10 and 11 backward), small down bounces (13, 15), body down as the right leg straightens and up as it bends (18), right leg lifts lift the body (20). 14 and 17 are not stomps. Not worth using the stomping foot as the only anchor.

### 2026-12-28 — What is left after stomps: two different slow errors

Scripts drift38, settle39.
- **Height, from the legs.** Both feet planted and not turning: the left-to-right foot vector cannot change and the tracker plays no part. Its false up-down change follows weight on the leg and knee bend. Removed on unseen takes: S4 39% (48% with leg lean), S5 65, S7 55, S2 40, S1 22, S3 19, S6 17, S10 12. Size is small there: .84 cm sd in S4.
- **Forward, not from the legs in S4:** the same fit removes at most 7% forward, and time since the start nothing. Muscle load is not the main cause (S7 is the exception, 33%, from leg lean).
- **Forward drift belongs to hard right landings in S4:** .12-.6 s after touch the planted foot goes forward 2.3 cm (kick 30-80) and 1.6 (over 80) against .2 for soft ones; other subjects about 0. With both feet planted the OTHER foot goes forward too, by more (3.8 and 4.2 cm; follow each other r .89 and .49, only 11 and 13 cases). So the whole body slides: tracker, or the right thigh angle its offset hangs on.
- Not built yet: (1) height correction per leg from weight and knee bend, fitted per person; (2) after a stomp, hold the body to whichever feet are planted until they lift, then let go slowly.

### 2026-12-28 — Drift against muscles engaging and releasing (David's idea): real in Subject 4, partial

Scripts musc40 (signed joint torques per muscle group, whole takes), musc41 (fit, wrong-moment control), echo42 (made-up drift), which43 (which muscles, other subjects), after44 (after right landings). Corrects "muscle load is not the main cause" above: weight and knee bend were poor stand-ins for muscle effort.
- **Both feet planted, legs only (S4):** muscles remove 47% of the false up-down change on unseen takes, 63% with weight and posture; wrong-moment muscles -5%. Forward part there is mostly echo (made-up 21, real 22, all inputs): do not claim it.
- **Left foot planted, against the floor (S4):** muscles remove 18-27% forward and 28-31% up; posture and weight alone 7-10% forward. Muscles from the wrong moment about -2%.
- **Not an echo of torque computed from the faulty motion:** made-up body drift, 3-7% forward, about 0 up.
- Strongest: RIGHT calf (planted left foot forward 9.7 cm per 100 Nm, same sign in all 11 takes), then right hip extension and inward pull (4-4.5). These rise together as weight goes onto the right leg, so which muscle is the cause is not settled. Drift comes about 80-150 ms before the torque; part of that is the torque's own smoothing delay, not measured.
- Engaging against releasing: no clear difference (single-muscle slopes mix with weight transfer).
- **After right landings (.12-.6 s):** kick over 30, drift of the standing LEFT foot follows the prediction, r .62 (n 36, chance under .001), size 6.8 -> 5.6 cm. Drift of the landed RIGHT foot does not: r .09 (n 95).
- Others: S5 mainly sideways (left foot 49-54%, only 77 stretches), S7 forward nothing, up 13-20%. Person-specific.
- TRAP: a muscle group that is almost never active blows the fit up (scores of -400000%); some both-feet-planted lags at -80 to -200 ms are unusable for the same kind of reason.
- Would settle the cause: a short recording standing still, tensing and releasing one muscle group at a time.

### 2026-12-28 — The stomp correction on Subject 5, unchanged: harmless, but it misses nearly everything

David: Subject 4 is uniquely muscular and the style uniquely muscular, stompy and punchy, so Subject 4 must not be the only test case. Scripts look45, look46, look47, fix45, page45; copies in work/jolts45; page 8778. Base is the ORIGINAL takes (the leg-lift height correction does not suit Subject 5). Nothing retuned.
- 1,155 landings in 7 takes, 55 kick the tracker over 100 m/s2, 32 of them in take 4 (fast footwork, about 38-55 s). **Corrected by the usual count: 3** (one jolt, one leg shake, one wrong). Four take 4 landings change by more than 2 cm (at most 6.6).
- Harmless: takes 1 and 3 untouched, others touched under 1% of the time, take 4 3.4%. Pelvis acceleration take 4 (99.9%) 61 -> 56. Turning the heading first (takes 1, 2, 3, 6) finds no more.
- **Why it misses:** the evidence is a standing foot thrown together with the body. In only 3 of the 55 is the other foot standing (Subject 4: 75% of hard landings); in 35 the other foot lands within 120 ms.
- The throws look real: quick part of the tracker movement 4.0 cm in take 4 and 3.8 elsewhere, against 5.0 in Subject 4 stomps. Not proven: with neither foot standing there is nothing independent to check against.
- The 60 -> 100 per s rebuild does not inflate the kick (5-frame against 9-frame ratio 2.43, Subject 4 2.54).
- **Tracker jumps, a different error:** body and feet move together in one frame while the joints do not: take 5 9.5 s (48 cm), take 7 27.1 s (9), 174.1 s (22), 216.3 s (6), take 4 66.1 s (6). They pass as hard kicks. The one at take 7 216.3 s stays 6 cm away, yet was corrected as a stomp: WRONG. A jump that does not come back must be excluded.
- Unclear: take 1 44.7 s and take 5 43.9 s, body at 6 m/s or more over several frames with fast joints too.
- Take 7 has the pelvis under 60 cm 80% of the time: only 20 landings, little use here.

### 2026-12-28 — Tracker jumps in all suit takes (search only, nothing changed)

Scripts jump48 (search), why49 (jumps against stomps, feet around a jump), see49, list50, chk50. List: contact_labels/work/tracker_jumps.csv (take, start, end, number of jumps, largest step, sort). A jump = the body position steps over 3 cm in one frame beyond the movement around it, stands out at least 2.5x, and stays.
- **57 converted takes, 166 min: 77 jumps in 50 episodes, 21 takes; 18 episodes over 10 cm.** Subject 6 worst (35 jumps, up to 630 cm), Subject 3 22, Subject 5 7, Subject 4 5, Subject 7 4, Subject 2 3, Subject 1 1. False alarms on optical movement: 2 in 197 takes (50 min). S10 take 4 left out (no tracker data). Three of the S4 ones (take 4 20.9, take 8 50.4, take 13 62.0 s) stand out only 3-3.5x: may be stomps.
- **Tracking lost, body flung away and back:** S6 take 8 336.1-341.4 s (over 4 m under the floor), S6 take 1 24.7-25.0, S3 take 3 87.0-87.6 to near the end. S5 take 7 174.0-174.4 is a cluster of the same kind but smaller.
- Runs exactly 130 ms apart (S3 take 2 216.4-217.1, S3 take 3 38, S3 take 4 127.6, S6 take 10 64.6-65.1): 11 of the short gaps are 13 frames. Looks like corrections arriving at a fixed rate while sight is poor; not confirmed.
- **What a jump is:** in the 6 cases over 4 cm where the legs hardly move, the foot is still before, still after, and in a new place: a clean shift. So closing the gap is right there. With legs moving under 15 cm, 13 of 33 also slide the opposite way in the 390 ms before, 6 the same way: some drift first, a minority. Over all 77 it is 29 against 27, i.e. chance: do NOT label jumps "stuck then catches up" from this.
- 43 of 77 have over 3 cm of up-down: closing them changes the floor height, so the floor must decide which side is right.
- Later subjects, raw files (162 takes; pose not converted, feet not checked): 251 episodes. Capoeira (S14) 26 over 10 cm, wheelchair (S16) 20, up to 329 cm; others few. Raw trans repeats 0-32% of samples; bridged before the search.
- Same recording under two names (same length, same first 2000 positions): S13 take 13 = take 12, S13 take 4 stilts = take 3, S16 take 3 = take 2, S18 mime_1 baton = Mime.
- `*_stomp.npz` files (October, S1 and S3-S7) leave the jumps: shrunk by over 30% in 1 of 43 episodes. They were called the right base here at first; tested and NOT so, see the next entry.

### 2026-12-28 — October `_stomp` smoothing against the present stomp correction (David: do not assume the base, check)

Scripts cmp51 (known jolts on optical, Subject 4) and ref52 (natural shake: same person's left stomps, optical stomps). The October method is re-run on the same input as ours; its stomp count for S7 (571 right, 532 left) equals the October notes. "Ours" = body part of fix36.
- **Known jolts with a kick over 100, on optical takes (241):** body off 14.2 cm; October 13.8, ours 10.8. Error in peak load 3.17 body weights; October 2.93, ours 2.07. October finds only 25% of these landings.
- **Real optical landings, no jolt:** ours changes none. October acts on 28%; on the 35 harder ones (kick over 40) it moves the body .8 cm (90%: 1.4) and lowers peak load by .30 body weights on average.
- **Subject 4 right stomps over 100 (65):** standing foot off 12.2 cm; October 11.5, ours 8.5. Peak load 4.33; October 3.12, ours 2.27, both (ours first) 1.64, which is under real optical stomps of that speed (1.84): too soft.
- **Subject 4 right stomps 40-100 (104):** ours does almost nothing (peak load 2.85 -> 2.60), October 2.01. So October does treat something ours leaves.
- **That something is real:** fast shake after right stomps against left ones: S7 2.7x, S4 2.4, S3 and S6 1.7, S1 and S5 1.5, S2 and S10 1.0-1.1, optical 1.0. But October takes it to .3-.4 of the natural level: oversmoothed. On optical stomps it keeps 82% of the load above body weight.
- Peak load after October against the left side: much closer in S7 (2.15 -> 1.51, left 1.54), S4 and S3; no closer in S1, S5, S6 (falls below the left).
- **Decision for the experiments: base = the files BEFORE `_stomp`.** October smoothing not used as base; a gentler treatment of the medium shake, down to the left-side level, is open. Subject 7's `_vc` files already contain the October smoothing: take their poses but the body position from the unsmoothed file.

### 2026-12-28 — Tracker jumps corrected on scratch copies (awaiting David's eye)

Scripts jfix53 (method), jtest53 (known jumps), fix53 (copies), page53 (page 8779). Copies: contact_labels/work/jumps53/*_jump.npz, whole takes in the original format; only `trans` changed; extra keys `_jump_fixed_frames`, `_tracking_lost`, `_jump_offset_cm_zup`. Base: files before `_stomp`; Subject 7 = `_vc` poses with the unsmoothed body position.
- **Method:** remove the false step so the body goes on at its speed; keep the sideways offset (longest stretch between jumps keeps its place in the room); height: floor level before and after (lowest point of the whole skin, any posture), the part the floor does not confirm is spread over up to 1.5 s before the jump, never more than the jump itself; sideways drift before a jump undone only if planted feet clearly show it (never triggered in the suit takes).
- **Known jumps on optical takes (163 each):** a shift that stays: body acceleration error 28.3 -> .1 m/s2, false sideways speed .327 -> .001 m/s. Drifts away and snaps back: 28.4 -> 1.3, speed .326 -> .102, but the floor ends 2.0 cm off (90%: 5.8). Runs 130 ms apart: 15.7 -> .2, 77% found. One wrong jump in 163 clean takes, 3.6 cm.
- **Suit takes:** 38 moments (66 steps) in 16 takes. Away from them the path is identical (under .00001 cm a frame). S7 padam 81.6 s, standing still: peak floor load 2.7 -> 1.0 body weights, torque 82 -> 26 Nm. S5 take 5 9.5 s 902 -> 396 Nm, S6 take 10 60 s 717 -> 146.
- Stricter than the search (50 episodes): a step must stand out 3.5x, 6x beside a foot landing. Left out: the three doubtful S4 ones and other weak ones, S3 take 2 200.7, S6 take 12 411.8.
- **Still rough after (body acceleration over 150 m/s2):** S3 take 4 53.5-54.6 (333, unchanged), S5 take 7 174.2 (320), S6 take 10 60-62 (536), S6 take 2 53.2 (182), S3 take 2 216-217 (161). Several fast wrong frames, not clean steps: tracking was poor, not only shifted.
- **Marked lost, not corrected:** S6 take 8 335.9-341.4 (take 7 holds the same data), S6 take 1 24.55-25.08, S3 take 3 86.85-87.65 (marks reach .3 s further each side).
- TRAP: feet are no floor reference in floor work (in the air; "floor" 10-25 cm too high). Use the lowest point of the skin.

### 2026-12-28 — Tracker jumps, David's verdicts and second version (awaiting David's eye)

Verdicts on page 8779 (contact_labels/work/verdicts53.json): fixed or good #1, 5, 8, 13, 14, 16; mostly #2, 4, 10, 15; a glide or stall beside the jump #2, 3, 4, 10, 12; body rises with the right leg before the jump #6; **#7 floats before the jump, caused by my height easing**; #9 no gain; #11 body sinks far into the floor when the legs go up. #17-28 not judged.
- **Second version** (touch55, fix55, page55; work/jumps55, page 8780, same numbers, three versions): steps closed as before; near the jump (soft, fading over about 1.2 s before and 1.8 s after) the skin touching the floor is asked to stay still and at floor level, only where it and the tracker disagree for more than a tenth of a second, and only when the body can be on the floor. Replaces the height easing.
- **TRAP, found before showing it:** without a limit this INVENTS glides. A person lying or sitting who slides a leg out has a moving contact and still hips; holding the foot still pushed the body 96 cm (S2 take 3 244.9), 57 (S6 take 1 185.1), 59 (S3 take 3 38.1) while the tracker was right. "Slip against the contact" looks better there because the method makes it so: never use it alone as a score.
- **The limit:** the tracker error cannot exceed the jumps it ends or begins with. Sideways correction = parts (0..1) of the jumps; height within their up parts, 2 cm spare.
- **Known faults on 14 optical takes (28 each), last page -> second:** clean shift: false speed .000 -> .001 m/s. Stuck then catches up: .148 -> .066 m/s, carried away 15 -> 4 cm (worst tenth 51 -> 35), height off 1.9 -> 1.3 cm. Shift, then glides another way: NO gain sideways (.089 -> .089).
- **Suit takes:** #2 share of time slipping .51 -> .12, #1 .46 -> .09, #3 .08 -> .03 and torque 396 -> 282 Nm, #7 highest skin 26 -> 14 cm (original 11), #6 11 -> 4, #10 6 -> 3. Unchanged: #9, #12 (glide there is not explained by a 7 cm jump), #11 sinking, #2 second shake (529 m/s2), #7 (319). Slightly worse: #7 torque 348 -> 420 Nm, #11 256 -> 369 (original 814, 570).
- TRAP: page 8779 drew the floor from the feet, too high in floor work: #9 8 cm, #24 8, #16 6, #5 and #13 5, #7 1.5, #11 2.5. Page 8780 uses the usual level of the lowest skin. The floating in #7 and sinking in #11 are real (38 cm above, 42 below).
- Verdicts #17-25 (seen on 8779): #18, 23, 25 fixed or smooth, #21 little rise after, #22 bit rough, #24 corrected but sinks, #19 stall before. **#17, #20 "no jump in original": the page's grey band was in the wrong place** (takes end just after; #19 too; fixed on 8780). Both jumps are real: body and both feet shift 5.8 and 6.0 cm in one frame, joints nearly still.
- Second version there: #21 after the jump level within 1 cm, but 5 cm rise in the .6 s before it; #22 adds a 2 cm lift at the jump (worse); #24 sinking unchanged (8 cm, original 12), not caused by the jump; #19 the stall 3 s before now moves on (.2 -> .7 cm a frame).
- #6 and #11 look like the thigh tracker's place on the leg (the body moves with the raised leg), not jumps: a separate, take-long error. Not tested yet.

### 2026-12-28 — Tracker jumps, third version: some jumps are a stuck tracker catching up (awaiting David's eye)

Verdicts on the second version (work/verdicts55.json): better #2 (pivot stable), 3 (still a hiccup), 6, 10, 7 a bit (still floats); fixed #17, 20, 22; #19 a short glide just before; #21 some drifting up. Second version preferred or equal everywhere compared.
- **#3 is a frozen tracker:** for .3 s it moves .1-.3 cm a frame while the foot rolls on at 1.5; the missing 45 cm match the 48 cm jump. Closing such a jump is wrong: its distance belongs in the frozen stretch, and the tracker's place afterwards is right.
- **Third version** (`stuck` in touch55; copies work/jumps57, page57, port 8781; run fix55 with OUT=jumps57 OLD=jumps55 REACH=2): weighs "frozen, then caught up" against "shifted" from speed before and after, the floor contact, and how still the tracker is; the jump's distance goes back where speed is missing, in proportion to that certainty. The 2 cm spare height is gone (it caused slow lifts).
- **TRAP:** without "a frozen tracker hardly moves", thrashing in #2 was taken for freezing and the stable pivot was lost (slipping 12 -> 37% of the time).
- **Known faults (28 each), second -> third:** stuck then catches up: carried away 4.3 -> .4 cm (worst tenth 35 -> 5), false speed .066 -> .049 m/s, height off 1.3 -> .7 cm. Clean shift unchanged. Shift then glides: no gain.
- **Suit takes:** stuck in 3 of 38 moments: #3 (1.0), #6 (1.0), #10 (.73). Torque at the jump, original / second / third: #3 902/282/266, #6 447/183/220 (body acceleration 148 -> 92), #10 336/303/271. Added lift before the jump: #21 2.0 -> .1 cm, #22 2.7 -> .7, #24 2.0 -> 0, #19 1.9 -> 1.5 (little changed). Worse: #12 75 -> 203 Nm (original 165). #7 unchanged, still floats.

### 2026-12-28 — Tracker glides, fourth version: whole-figure slides (awaiting David's eye)

Verdicts on the third version (work/verdicts57.json): fine or good #3, 5, 6, 8, 13, 14, 16, 17, 18, 20, 22, 25, #24 as good as it gets; glides left #2, 4, 7, 9, 10, 12, 15, 19, 21, 23; #1 root still while the legs move; #11 sinks. **David: "linear glides that are not jumps but read as wrong ... no body parts are contributing to make them happen."**
- **That is a test.** If the hips really dart, some part stays behind and moves the other way relative to the hips. If nothing does, the whole figure was slid. Slides last 2-5 frames, each frame below the 3 cm jump limit, so the jump search missed them (burst62).
- **How often, over 2.5 cm:** suit takes 9.0 an hour (25 in 166 min), clean optical 1.2 an hour (1 in 50 min, judged by feet only, so an upper figure). Known slides found: 51% at 2.5-4 cm, 79% at 4-8, 96% over 8; size right to .2 cm.
- Newly found: S6 take 2 10.67 s (20 cm), S6 take 12 411.79 (14 cm, left out before as weak), S3 take 4 54.2, S5 take 7 59.6, 101.3, 102.1, S5 take 4 1.45. Doubtful (a part partly stays): S1 take 10 126.3, S5 take 5 18.0.
- **Another fingerprint, not used yet:** the tracker sometimes coasts: its step changes by .001 cm a frame where .03-.1 is usual. Before S6 take 2 53.2 (.6 s) and S6 take 11 588.2 (3 s or more): it was not measuring.
- **Fourth version** (work/jumps63, page64, port 8782; fix55 with OUT=jumps63 OLD=jumps57 REACH=2; now all 57 takes, 29 changed, 76 moments): slides closed like jumps, softly by size and by how surely nothing stayed behind; height changes put where the body itself moves; a body already off the floor is never lifted.
- **Results, third -> fourth:** leftover jolt #4 181 -> 9 m/s2, #2 529 -> 143, #10 76 -> 14; torque at the jump #12 203 -> 81 Nm; #7 lowest skin just before the jump 6-7 -> 1-2 cm above the floor (its 18 cm peak is in the raw take); peak floor load #26 2.9 -> 1.2, #30 2.6 -> 1.1 body weights. Worse: #28 load 1.7 -> 2.2. Known-fault test unchanged.
- **Not mended:** #21 (raw creep of 3 cm in .3 s while the pose is still), #15 (cluster of 1-2 cm steps), #19 (1 cm step), #1, #23 (cause not found), #9 partly.

### 2026-12-29 — The tracker's own path; fifth version: steps against the local noise (awaiting David's eye)

Verdicts on the fourth version (work/verdicts63.json): fixed #4, 9 (all three), 10, 12 (first), 26, 28 (quick one), 29, 30; better #31, 32; #7 no change; left: #1 root still while the legs walk, #12 slower glide just after, #19 slight translation with no reason, #27 and #28 unstable stretches just before. David: #21's signature is "an implausibly linear section of tracker position"; #23 may be Vive base stations switching (nothing in the files can show this); #11 not much to do.
- **Body position was computed through the right thigh's angle** (lever66): in 10 of 10 takes tried (7 subjects) the smoothest point is 12-18 cm down the right thigh and 3-7 cm to the outside, where a strapped tracker sits; roughness there .74-.91 of the hips', .52-.80 when the thigh shakes; left thigh and shin give nothing. So the tracker's own path can be rebuilt (`tracker` in shape67). This is the lever the files USED, not proof that it is the true place on the leg.
- **Linear sections are real, seen in that path:** #12 +.30 to +.37 s constant .15 cm a frame, then 5 times faster at once; #1 +.64 to +1.34 s about .1 cm a frame while the feet say .6-1.0, then .7 within a frame or two, no jump. #21: the straight part is the .28 s BEFORE the jump (hips .01-.02 cm a frame, changes .003-.01); the 3 cm rise after it is not straight: it slows, .12 to .04 cm a frame, unevenly. A strict detector found none in 14 optical takes but missed #1 and #12: not used.
- **#27, #28:** the shaking is in the tracker itself (2-14 cm steps out and back), at the moment the thigh sensor also turns 5-10 degrees a frame; only one frame of #28 comes from the thigh angle alone (hips 8.3, tracker 2.3).
- **Fifth version** (small68-70, `tiny` in touch55, work/jumps70, page71, port 8783; OUT=jumps70 OLD=jumps63 REACH=2): no fixed size limit. One-frame steps in the tracker's path, 15x the noise around, clean neighbours, whole figure along: suit .5-4 cm 30 an hour, optical hips 0 in 50 min (14 optical takes with thigh: 0 under 4 cm, 3 of about 6 cm, probably real faults there). TRAP: noise alone gives many false alarms; the whole-figure test is needed.
- **Results, fourth -> fifth:** #19 all its steps closed, peak load 1.3 -> 1.0; #7 a missed 11 cm step before the main one closed, but torque at the jump 445 -> 491 Nm, load 2.5 -> 2.8; #27 torque 204 -> 158; #35 load 3.1 -> 2.5. Worse: #37 141 -> 195 Nm, #9 357 -> 387. #1, #12 unchanged. 34 takes, 160 moments. #34 and #35 (S4) were earlier taken for stomps.

### 2026-12-29 — Verdicts on the fifth version; stream breaks (missing frames); stomps snap back in one frame

Verdicts (work/verdicts70.json): #19 fixed, #36 tracker fault, fixed; #33 tracker fault, softened, still a bit funny; #34, #35 stomps; #37 "a very short stream break" = one or more MISSING FRAMES, the opposite of a stall; #38 usual floor instability; #7, #9 no visible difference (torque numbers slightly worse).
- **Stream breaks are real** (gap73, gap74): many segments leap in the same frame, along the way they were turning, and carry on. #37 has three, 14.39, 14.45, 14.51 s (12-14 of 20 segments). Size, as frames' worth of movement, by sensors / by tracker path: S1 take8 99.51 3.7/3.6, 99.52 4.3/4.2, 99.58 4.4/3.3; S7 sarukkal 26.57 2.7/2.8, 26.66 5.2/5.0; S5 take7 100.83 3.6/3.4; S2 take1 434.86 2.8/2.5; #37 6.3/5.4, 3.4/4.4, 7.6/6.2 (rougher). Missing frames = that less one. S7 sarukkal 27.82 disagrees (3.9/.5); S7 padam 136.7-137.2 has five too still to size. S5 take7 174.09 (near #7): sensors 9, tracker 5 in another direction: break AND tracker fault mixed. S1 take6 45.04: sensors turn against their earlier direction, not this kind.
- TRAP: a first test (gap72) needing 6 steadily moving segments found nothing at #37: blind in slow movement.
- **The fifth version wrongly closed #37's step at 14.51** (true travel, only time missing): torque 141 -> 195 Nm. Right repair = put the missing frames back; that lengthens the take. Not done.
- **Stomps #34, #35** (stomp75): the tracker is pushed off over about .1-.15 s, then snaps BACK 8-10 cm in one frame. The step is the recovery; the fault is the stretch before it. Closing the step is the wrong repair; belongs to the stomp correction. Shake before the step, times usual: #34 26, #6 26, #35 8, known faults 0-8: does not separate #35 from #33 (8).
- **#33** is an excursion: off 3.4 cm at 274.41, drifts 2.5 cm more, back 6.6 cm at 274.47. The fifth version closed most of the return but about a fifth of the departure, so the body is left about 5 cm aside just afterwards. The two ends must be treated as a pair.

### 2026-12-29 — Change of direction: leave out faulty stretches, repair only what is certain

David: we risk overfitting to special cases; better to not use sections with tracker trouble or stream breaks (as with AMASS), and fix only clean tracker errors where the repair is effectively perfect. The sixth version is dropped; the fifth-version copies (jumps70) are an investigation, not final takes.
- **Test (clean76, cost78; settings chosen once, not tuned):** one frame; neighbours tell that frame to .3 cm; no other step within .5 s; sensors do not leap; some foot point stays within 1.5 cm for .3 s before, for .3 s after, and through the closed jump. Repair: the one frame moves as its neighbours say.
- **Known faults on 197 optical takes (50 min):** repair error of accepted one-frame jumps .02 cm middle, .09 worst tenth, .50 worst. Accepts 23% of them (strict: dancers' feet move; those refused would mostly have been fine too, .03/.17). Faults it must refuse, over 3 cm: stuck then catches up 12 of 2592 accepted, wanders off and snaps back 1 of 2183, slides of 2-4 frames 0 of 1302. Under about 2 cm it is NOT safe: 35 pieces of real optical movement of 1-2 cm pass.
- **Suit takes:** 18 of 160 moments pass, but only 2 are over 3 cm: S7 padam 81.62 (6.7 cm, #14) and S2 take3 960.15 (3.8 cm). The other 16 are .2-1.2 cm, where the test cannot be trusted.
- **Cost of leaving out** all but the 18, plus marked tracking losses and missing-frame breaks: .5 s either side 1.6%, 1 s 3.0% (297 s of 166 min; S3 5.2, S6 4.8, S7 3.3, S5 3.1, S4 1.6, S1 1.0, S2 .9), 2 s 5.6%. With 1 s, stretches longer than 10 s hold 94.6%. Leaving out the other 16 too adds up to about half a minute. Only covers faults found so far; slow drifts are not in it.
- **The AMASS break detector on the original suit takes (amass77):** flags 20 of 21 of our moments over 6 cm, 15 of 29 of 3-6, 3 of 33 of 1-3, 0 of 77 under 1; 2 of 11 missing-frame breaks. 156 flags elsewhere, many inside the marked loss in S6 take8; the rest not looked at.

### 2026-12-29 — Three classes (David): breaks never, sudden shifts yes, linear drift with careful calculation

David: stream breaks cannot be perfectly reconstructed; sudden shifts are easy to repair perfectly; linear drift arguably can be, but the ramp takes more careful calculation. Tested by adding known faults to unflagged stretches of the suit takes (ramp79-81; ramp81 is the valid one).
- **Shifts:** repair is not the difficulty, recognition is: one-frame jumps refused by the strict test of the entry above were still repaired to .03 cm middle, .17 worst tenth.
- **Ramp that ends in a snap back: repairable.** The snap gives the total, so only the start frame is unknown (change of step there = snap / length, and feet). Drifts over 15 cm: start clear in 84%, error left .03 cm middle, .20 worst tenth, 91% within .3 cm. 5-15 cm: clear 54%, .03 middle but 3.8 worst tenth (79% within .3). 2-5 cm: clear 38%, 69% within .3. So a clear start is needed and is still not proof for small drifts.
- **Ramp that just stops, no snap: NOT repairable this way** (error 3-13 cm middle; the two corners are too small to pair).
- **Line filled in instead of the movement: never repairable**, the movement is not in the data. It LOOKS like a ramp with a snap: the ramp repair accepts 64% of the large ones and leaves 17 cm. So straightness must be judged first: change of step in the tracker's path against equally long stretches of the same take with as much leg movement.
- **Real glides, that ratio (share of ordinary stretches that are straighter):** filled in: #1 .43 (.6%) and .33 (0%), #12 first .11 (0%), #19 before .29 (0%). Unclear: #21 .49 (6%). Movement still there: #10 .95, #29 1.02, #3 1.27, #12 after .92. Shaken, neither: #33, #9 over 6, #6 2.8, #23 2.5. The stretches were picked by eye beforehand. Not yet tested whether #3, #10, #29 really fit a ramp.
- TRAPS: ramp79/80 have errors (removal one frame early; snap measured half a frame of drift too large). "Movement kept" by comparing with the standing foot does not work: ordinary stretches score only .2.

### 2026-12-29 — Fresh copies, clean-stretch lists and repair page

Work: sort82 (the rule), build83, page85; output work/clean_takes (57 `*_clean.json`, overview.csv, 2 `*_repaired.npz`) and work/repairs85 (page, port 8784). Built from the original takes; the five earlier versions are not used. Originals and AMASS scripts untouched.
- **What tells a shift from a drift is the standing foot:** counted back from the snap, it has slid as far as the tracker drifted, whatever shape the drift had. Shift = slide under .2 of the snap over .6 s (along and across); ramp = slide that is a straight line within .15 and a corner of the right size.
- **Known faults, 3706 in all; margins set on 32 takes, checked on the other 25:** repairs accepted there 94, worst error left .1 cm; first half 121, worst .4 cm. Accepted wrongly: 0 of 1082 in the second half and 0 of 1346 in the first (filled-in lines, pushed off and snapped back, slides, slow drifts); 0 on 50 min of real optical movement. Price: only 23-24% of shifts and 10% of ramps are accepted. A first rule using corner evidence without the feet was wrong 1 time in 3: do not go back to it.
- **Applied:** 2 certain repairs, both shifts: S2 take3 960.15 (3.8 cm; floor load 2.1 -> 1.1), S7 padam 81.62 (6.7 cm; torque 82 -> 27 Nm, load 2.7 -> 1.0). No ramp is certain.
- **Undecided over 3 cm: 9**, on the page as proposals A (shift) and B (drift), NOT in the copies. S5 take5 9.5 (47 cm) looks like a .33 s drift (foot slid .90 of the snap).
- **Kept 95.8%** of 166 min with 1 s cut either side: S10 100, S1 99.0, S2 98.7, S5 96.6, S7 95.7, S3 94.8, S6 94.4, S4 90.3. S4's gaps are mostly AMASS-detector flags, checked: 3-8 cm out of step with neighbouring frames = tracker shaken, not fast movement. 100 gaps' reasons are steps under 2 cm.
- Subject 7: poses from the `_vc` files, positions from the files before `_stomp` (differ up to 1.4 cm); each list names both.
- Not covered: slow drifts without a snap, straight stretches without a jump after them, the rest of the AMASS noise rating (not run).

### 2026-12-29 — David's verdicts on the repair page; 11 repairs applied

Verdicts (work/verdicts85.json): A (shift) better #2, #8; B (drift) much better #3, better #5; equivalent #1, 4 (A keeps the figure from descending into the floor), 6, 7, 9, 10, 11.
- **Why A and B differ outside the critical area (David's question; diff86):** same up to the start of B's drift; then B bends the path until the snap (up to 1.49 s, #1, #2, #4); after the snap they differ for the whole rest of the clip by the size of the snap, height included (up to 9.5 cm, #4), because A carries the later part over to the earlier one and B leaves it where the file has it. FLAW of the page: B was always drawn, even where the drift did not fit (misfit .76 in #1, .95 in #2, 1.06 in #8, 1.62 in #10).
- **Independent hint, height of the lower foot 2 s before / after:** A fits better in #1 (10.5/11.0 against 8.6), #2 (-.2/-.6 against 2.7), #4 (-7.5/2.3 against 11.8), #6, #10, #11; B in #3 (4.3/2.7 against 7.0), #9 (3.8/3.2 against 6.1). #8 same; #5, #7 feet in the air, no help. Agrees with every preference David stated that it can judge. Not yet part of the rule.
- **Applied:** 4, 6, 7, 8, 10, 11 as shifts, 3, 5, 9 as drifts (#9 a tie, by foot height; #7 a tie without evidence). 11 repairs in 7 copies; each list says decided_by rule or eye. Kept 95.9%.

### 2026-12-29 — Are tracker shifts switches between a few fixed coordinate frames (base stations)?

David's suspicion: the shift depends on which base stations the tracker sees, so there is a definite number of coordinate sets; do not add a ramp to accommodate, take the most consistent section without a jump as THE reference and bring the others to it. Tested on original takes (frames87, 88, 89; read only).
- **A fixed set of offsets is not visible.** Repeats of the same jump or its reverse beat chance in S3, S4, S6 only because of quick out-and-back pairs; without matches inside 3 s: chance gives as good a match in 24, 6, 18% (S7 74%). Levels of a flat standing foot do not fall into clear separate groups.
- **The level does not follow place or facing** (predicted from similar standings 20 s or more away: place -.03, facing -.07, both -.04, middle of 15 takes). It follows time (.64, same foot; .38 from the OTHER foot, .75 in S6 take1), so part is an offset of the whole body, and leg posture (.35), which is not the tracker's frame.
- **The level wanders without jumps:** 2-5 cm over tens of seconds in long S2 and S6 takes; steady to about .3 cm in S1 take4 and S5 take3.
- **At the jump itself only 6 cases can be judged:** S7 padam 81.62 behaves as a switch of frame (snap 3.3 up, level changed 2.7 and stayed). Four or five of the others are S4 snaps where the level does not follow: short pushes that return.
- Limits: files hold no base-station record; dancers' own arms and body block the view, so place and facing are only a rough stand-in; sideways offsets cannot be tested this way. The idea is not refuted, only not visible.
- **Consequence:** two different events. Switch of frame: stays, no ramp, bring to the reference (David's rule). Temporary drift that snaps back: before and after are the same frame already, the drift is removed (#3: foot slid .90 of the snap; #5). #9 was given a 1.18 s ramp only on a tie: under David's rule it should be a shift. In the copies the reference is now the longest section within each clean stretch, not one for the whole take.

### 2026-12-29 — Rule: outside the repair point the movement is exactly the original

David: ideally A and B are identical except at the repair point. Built into build83 as a check that stops the build; confirmed on the saved files (check90).
- #9 (S5 take7 207.12) is now a shift. Drifts stay only for #3 (.33 s) and #5 (.16 s), where the standing foot slid. All 7 copies: 60 frames move differently from the original (1 a shift, 34 for #3, 17 for #5).
- What cannot be made identical: a shift says the two sides are in different frames, a drift says they are in the same one, so the sections before and after stand one snap apart. That is a fixed offset of a whole section; movement is the same either way, but height counts for floor contact.
- Whole stretches are NOT moved to one height across gaps: level differs from the take's own by .5 cm middle, 2.0 worst tenth, less than the spread inside a stretch (1.5 / 3.9); only 11 of 116 stretches with enough standings are off by more than their own spread (largest S5 take7 +9.4, S6 take1 -5.9, S6 take11 +3.7, S2 take3 -3.7). Level, spread and number of standings are written in each list instead.

### 2026-12-29 — Do the systems insert ramps? Jumps lined up and averaged (leg tracker against back tracker)

David asked what supports "drift = same frame before and after", and what the solver / tracker software do when the reference shifts.
- **Withdrawn:** "same frame" for #3 and #5 was an assumption. In both the dancer steps during the event (feet move 107 and 17 cm against each other), so no foot stands from before to after (frame91).
- **Back tracker (stack92; S11-22, 96 usable takes, 223 min): no ramp.** 151 clear jumps over 2.5 cm: 142 take one frame, 8 two, 1 three. Movement along the jump beyond the background, share of the jump: .05 s before -.00 +- .02, .05 s after -.03 +- .02, .25 s before +.03 +- .07, after -.00 +- .06.
- **Leg tracker (stack93, 94; S1-7): the jump itself is not smoothed either** (47 of 68 in one frame), **but some jumps undo a slide.** Of 20 jumps of 6 cm and over, the standing foot slid against the coming jump by over half its size in 11 (4 of 5 in S4), under .2 in 5, and WITH it in 0. A ramp put in to blend towards a new frame would go with the jump. So: something goes astray, then is corrected at once. The slide is .56-.99 of the jump in the six non-S4 cases below 1 and over 1 in #5, so the return need not be complete: part can still be a change of frame. Small jumps with a right-foot landing (S4, S7) show the same: stomp deflection.
- Cause of the slide not known: strap deflection, inertial dead reckoning while the view is blocked, or the Shadow solver. That it is absent on the back speaks for something particular to the leg or to the Shadow path.
- **Documents:** Shadow 4.0 manuals (Motion Tutorial, Getting Started, SDK, Scripting) say nothing on Vive, blending or tracking loss. motionshadow.com/steamvr-setup: skeleton "Shadow Hybrid", tracker mentioned on the "right hip". No Valve document found. A forum user reports step-like jumps on occlusion, about 1 cm off afterwards (search summary, page itself blocked).
- **Consequence:** B forces the drift to equal the whole snap, which is not shown for #3 (.8) or #5. Neither is a certain repair.

### 2026-12-29 — Only one-frame reference changes are repaired; noise rating run on the suit takes; live side read

- **Rule (David):** recorded files are touched only for a true change of reference between two frames. The two drift repairs (S5 take5 9.50, S5 take7 27.09) are now gaps. `build83.py` rerun: 9 repairs, all one frame, 6 copies, 95.9% of 166 min kept; poses identical, movement differs in 9 frames in all (check90). The S5 take5 copy (mine) is deleted.
- **Next step (David):** use the noise estimate code to record which stretches are usable and which are not for training.
- **Noise rating run (noise95, lens version, no torque pass, default dials), 57 takes, on the 6 repaired copies and otherwise the originals:** `work/clean_takes/noise/*_noise.json`, one line per cut in `noise_cuts.csv` (test, body part, at a foot strike or not, already in a tracker gap or not). Kept: tracker lists 95.9%, noise rating 92.5%, both 88.9% (pieces under 1 s dropped). Both, by subject: S2 98.9, S5 96.4, S10 94.8, S6 91.0, S3 85.7, S4 83.6, S1 79.0, S7 76.4. No final usable list made yet: two things need David's eye.
  - **S7 (and S4) legs:** 267 of 297 one-frame leg cuts in S7 fall at a foot strike (such moments are 12% of the time); S4 34 of 39. All subjects: 1046 of 2778 cuts are leg cuts at a strike. Real stamps, or the foot sensor ringing at impact: not decided. Cutting them would take the stamping out of the training data.
  - **S1 hands:** 424 "too fast" and 283 "impossible turn" cuts, nearly all at the wrists, mostly takes 1, 5 and 6. Middle step 24 degrees in one frame, carried on over the frames either side, bends of 150-200 degrees. The speed runs over several frames, so not single-frame faults; whipped hands or a slipped hand sensor: not decided. (The rating's own joint label says elbow; measured on the poses it is the wrist.)
- **Live side, read only, nothing changed (`vive_tracker_nodes.py`, `vive_openvr.py`, OpenVR 2.18 definitions):**
  - `vive_base_stations` reports which stations are connected and where SteamVR thinks each one is. OpenVR has no property for which stations a given tracker sees, so a tracker losing sight of one station does not show there.
  - The node's drift is a 5 s average (250 samples at 50/s), so a sudden move of a station's reported place shows late; the station count change is only printed; stations with no pose keep their last place.
  - `vive_tracker` checks only "pose valid". OpenVR also gives a tracking status (OK / out of range / rotation only / calibrating) and the tracker's own velocity; both are thrown away. Events saying the coordinate space changed are read and thrown away in `poll_vr_events`.
  - The two nodes sample at separate moments (250/s and 50/s); one OpenVR call returns all devices at the same instant.
  - Idea, untested: a change of reference is a step in place that the tracker's own velocity does not account for, decided on the frame itself, no look-ahead. If the stations' reported places step in the same frame, the shift can be computed from them. Needs a recording: tracker still, stations covered one at a time and uncovered, then the same while moving. That would also settle whether there is a definite number of coordinate sets, and ramps.

### 2026-12-30 — Subject 19 (tap), and Subject 10 with the right tracker setting

Ten SMPL takes from David (Subject19/smpl, convert_shadow_takes.py), 19 min; tracker on the back, low-passed at 8 Hz, room turn already applied. Whole pipeline, node defaults: prototype/tap100 (runs), tap101 (checks), tap103, tap104 (taps); data and page work/tap100, `python page.py`, port 8785. No marks exist for S19: consistency checks, not a score. Stretches near tracker gaps and jumps left out.
- **Tracker setting (S10 had been run as thigh, wrongly):** belt or thigh makes almost no difference. S10 against David's marks (takes 1, 5), belt / thigh / support_balance: carrying foot unloaded 5.7 / 5.8 / 14.3%; foot off the floor loaded 7.6 / 9.2 / 7.1%; touching foot given over half 15 / 15 / 7%.
- **S19, shared_body / support_balance / logodds_valved:** standing body given under half its weight 3.6 / 6.1 / 22.3%, under .8 7.2 / 13.8 / 35.2%; main foot raised over 5 cm 2.5 / 1.6 / 3.3%; leg flicker 4.7 / 5.8 / 2.9 Nm; load kept while falling .34 / .22 / .30. Support gaps are short: middle 20 ms, 90% under 40, none over 150.
- **Taps (SUPERSEDED by the sound test in the next entry: shared_body is the BEST of the three on taps, and the 80 ms rule is not the cause).** 154 taps beside a foot that stays within 2 cm: given some load 89 / 42%, over half 27 / 7% (shared_body / support_balance). The model's story there is "both feet hold" (over .5 in 94%), so balance shares the weight out. Of 96 with the foot 2+ cm up shortly before and after: separate contact 38 / 56, run together with the neighbour 51 / 11, not seen 7 / 29. So shared_body holds on through the lift; support_balance misses more taps outright. Suspect the 80 ms stay-down rule and "both" being cheap; NOT tested.
  The other ~1800 tap-like contacts have the other foot moving too: tap or quick weight change cannot be told apart from movement.
- **In the air:** 275 falls with feet clearly up, .33 of body weight kept (support_balance .20).
- **Tracker without the 8 Hz smoothing (nearer to live):** support under half 4.5 instead of 3.6%, otherwise the same.
- **Slow errors:** heading within about 6 deg, tilt under 3. Height follows the floor drifting: S19_1 up to 31 cm, acapella_5 -9 cm, acapella_8 +9 cm. S19_1 is not usable for contact.
- Small mismatch: the files store AMASS trans (pelvis minus the rest pelvis joint); the pipeline puts the pelvis AT trans, so S19 stands 2.3 cm low there. shared_body's height correction can take it up; the other methods use their own floor.
- Truth for taps would be SOUND: an a cappella recording gives the strike times.

### 2026-12-30 — Contact against the SOUND of the taps (Subject 19): shared_body clearly best

David's session video /Users/drokeby/P1000781.MOV (72 min, read only; original PCM sound). Only the sound was copied: work/tap100/session.wav. Scripts prototype/snd105 to snd109; take positions work/tap100/place.pkl.
- **All ten takes placed by matching foot stops to tap sounds:** likeness .39-.51, next best place .05-.10; no clock drift beyond about 10 ms in any take. Starts: 1 08:13.54, 2 15:42.58, lost_chill 25:10.17, lost_chill_2 31:54.51, a3 36:19.82, a4 41:40.85, a5 46:48.49, a6 54:19.66, a7 60:55.51, a8 69:21.13.
- **1451 clear strikes** (one foot clearly, arriving from 2+ cm up; S19_1 and tracker faults left out). shared_body / support_balance / logodds_valved: new contact within 60 ms 73 / 51 / 34%; already down 16 / 9 / 20%; missed 11 / 40 / 46%; contact starts 12 / 24 / 29 ms after the strike. Same sounds moved in time (chance): 23 / 24 / 20%. Unsmoothed tracker: same as smoothed.
- **Quick taps (611, foot up again within .18 s): new contact 76 / 40 / 29%, missed 13 / 52 / 52%.** Steps and stamps (598): 72 / 62 / 38%.
- Either foot, every clear sound: 60 / 52 / 39%, chance 41 / 46 / 36% (many are heel drops of a foot already down). Same order.
- Contact starts with no sound at all, down to faint ones: 20 / 34 / 36%. Soft placements are silent, so not all are errors.
- **My earlier reading was wrong:** judged from 96 taps picked by movement alone, support_balance seemed to separate taps better. The sound says the opposite.
- **The 80 ms stay-down rule is NOT the cause of the remaining misses:** 40 ms or off changes nothing (77.3% each, model's belief over .5). Weaker leg evidence (x.7) 80.0%. Not adopted: must be checked against David's marks on other performers first.
- Limits: timing is relative to the foot stop in the suit data (sound delay and suit delay cannot be split), sound says nothing about weight, and which foot comes from the movement.

- **Synced video page (port 8785):** work/tap100/page.py, make_page.py; clips from prototype/vid110.py (18 moments of 6 s, 55 MB, git-ignored), camera side and feet place from vid111.py (camera direction solved from the feet's path, 118-127 degrees in all clips). Moments 13-18 were chosen from the sound: a random pick within the most extreme fifth of each kind, so NOT typical. The body is driven by the video frame actually shown (0 ms apart while playing, within one video frame when paused). Weight on taps is still open: awaiting David's eye.

### 2026-12-30 — David: rapid taps are missed by contact but clear in the ankles. Confirmed.

After watching page 8785 David saw that contact cannot follow very rapid tapping, while small, clear ankle movements and foot orientation do. Tested on 9 S19 takes, all 3306 sharp sounds, by time to the nearest other sound (prototype/tap112 to tap114). Found = a mark on either foot within 30 ms; chance = same sounds moved.
- Under 90 ms apart / all sounds: shared_body new contacts 33 / 40% (chance 22 / 21), support_balance 31 / 30 (25 / 23), logodds_valved 23 / 18 (19 / 18).
- **Same number of marks (3162) from ankle movement:** one plain signal (downward speed of ball or heel from the foot turning, suddenly taken away) 45 / 52%; learned combination, past plus 20 ms, each take scored by a fit on the other eight, 58 / 62% (chance 24 / 22), and 67% of its marks have a clear sound, 82% at least a faint one, against 44 / 56% for shared_body. The combination also uses foot height over the lowest of the last 3 s and the leg stopping. With 5000 marks: 73 / 79%, chance 37 / 33, 56% with a clear sound.
- Rocking between heel and ball without lifting is NOT the explanation: the foot rises over 1.5 cm between nearly all taps (floor drift makes this rough).
- **Force, rough estimate only** (assumed foot + shoe .006-.012 kg m2, stop within 20 ms): stopping the foot's own turning takes about 11-22 N in the middle case, 27-55 N at the 90% level: a few % of body weight. (TOO LOW as a tap force: it leaves out the shank coming down with the foot; see the next entry.) shared_body's load on the tapping foot rises by 24-39% in the middle case, 83-92% at the 90% level. Some of these are real steps.
- Meaning: contact answers who carries the body; a tap is a different event, light and brief. Suggested, NOT built: a separate tap signal from the ankle beside shared_body, with light force, so it does not trigger weight transfer.
- Limits: one dancer, tap shoes. The ankle also stops in mid-air (muscles); false taps on other dancers are untested.

### 2026-12-30 — Muscle effort of fast light movement: lost in the torque calculation, not in contact

David: a missed light tap hardly matters for body carriage; what matters is the effort at ankle and knee and the floor's resistance to harder taps. Do not over-index on tap; the taps are a test case. Scripts prototype/eff115 to eff119; live code only read out, not changed.
- **Gesture alone** (floor force removed at the torque sum, frames within .2 s of a tap with the foot in the air, slow part taken out, S19 a4, a6, a7), against a full calculation of foot + shank: true fast effort ankle 1.1 Nm typical (2 at the 95% level), knee 27 Nm (52).
  - LIVE OUTPUT carries **2% of it at the ankle, 35% at the knee**, 30-40 ms late.
  - With the last smoothing off (`adaptive_effort_smooth`): 22% and 75%, 20 ms late.
  - One-point simplification alone (no filters): 16% and 77%.
  - Full calculation from past frames only: 115% and 140% (likeness .86 and .79; too large = noise, it needs some filtering).
- **Cause 1:** `adaptive_effort_smooth` in process_frame averages over about 200 ms when a joint works under 10% of its strength (ankle 100 Nm, knee 250). Its rule for letting fast changes through does not open here. Not exposed on the smpl_torque node.
- **Cause 2:** `_compute_com_dynamic_torque` is r x m a of everything below the joint as ONE point; the segments' own resistance to turning is missing. Applies to every limb.
- "torques_grav_vec" is weight PLUS floor force (vertical only); nothing is counted twice.
- **Floor resistance to taps** (force needed to stop foot and shank, if the floor does all the stopping; so an upper estimate), softest / middle / loudest third of 679 light taps: 65 / 125 / 213 N = 9 / 17 / 29% of weight (90% level 48 / 56 / 62%); shifts ankle effort by 5 / 8 / 16 Nm, knee by 10 / 15 / 25. It follows loudness (rank likeness .29); the load shared_body gives (26 / 31 / 35%) hardly does (.06), support_balance's (7 / 10 / 6%) not at all (-.09).
- Not visible in any torque from movement: both sides of the ankle tightening against each other to stiffen it.
- Suggested, NOT built: add the segments' own turning; rework the last smoothing from a noise model; let the leg's sudden stop size a short floor force separate from weight sharing. First test on ordinary dance takes and quiet standing (noise).

- **How much resistance to turning the live movement torque contains** (David asked about the shoulder with a bent elbow; prototype/arm120.py, live function, filters opened, one joint turned; segments' own spread is a rod-like estimate): shoulder, elbow bent 90: twist of the upper arm **30%**, swing forward 68%, raise 83%; straight arm raise 71%; hip, knee bent 90: twist of the thigh **21%**, lifting the knee 64%; straight leg swing 66%. So turning is NOT ignored: the part from the centre of weight circling the joint is there, the spread around that centre is missing. Weight (gravity) torques are complete. Remedy: sum the segments one by one and add each one's own turning; no tuning involved.

### 2026-12-30 — Test copy of the torque calculation (built, not live)

contact_labels/prototype/torque_test.py: `TestProcessor` on top of SMPLProcessor; switches `limbs` (point / segments) and `smooth` (live / noise / off). At live settings the torques are identical (difference 0). Viewer: work/torque_page/page.py, port 8786. Scripts tq121 to tq135, air131, air132, src133, src134, eff136, page137.
1. **Segments:** six small weights per segment carry its weight, centre and resistance to turning; 99-102% of the full resistance in the bent-elbow / bent-knee cases (live 21-83%).
2. **Steady body (sensor wobble):** the plain segment calculation gave IMPOSSIBLE lower-back torques (99% level 382 Nm, peaks over 800). A synthetic known-truth test missed it, because it took the suit's trunk movement as true. Found with physics: in the air the whole body's turning effort must be 0, it was about 97 Nm (230 at the 90% level). Source: the CHEST segment shaking at 10-20 Hz (99% turning acceleration 200-380 rad/s2), multiplied by arms and head; NOT mainly the tracker. Remedy: each segment is followed only as fast as a third of its joint's strength could move what it carries against a sensor slip of 0.6 degrees (one number, two averaging steps, lead .4): foot over 100 Hz, knee 28, chest 13, lower back 10, pelvis 9.
3. **Noise smoother:** follows the torque as far as it moves more than the measured quiet jitter of that joint; replaces adaptive_effort_smooth.
- Tap gesture (floor removed): ankle 2 -> 68% of the effort, knee 32 -> 96%.
- 8 performers, quick effort kept, live -> test (reference still contains wobble, so 100% is not the goal): knee 52 -> 70, hip 23 -> 49, lower back 10 -> 59, chest 11 -> 58, shoulder 42 -> 62, elbow 13 -> 18. Lower back 99% level 81 -> 165 Nm, highest 115 -> 296.
- **Worse than live:** one-frame 6 degree glitch 41 -> 59 Nm; holding still, lower back jitter .23 -> .90 Nm, hip .13 -> .59; cost 3.3 -> 3.8 ms a frame.
- Air test rests on few frames (58-290), mostly Subject 19. Settings were chosen on these same performers. Large lower-back peaks remain in S3 and S5, where the tracker jolts.
- Side finding: the floor force of shared_body arrives 30-40 ms after the body's own up-down acceleration; movement torque about 20 ms.

- **David on moment 1 (Subject 1, Waacking): two sets of very high chest peaks are wrong; the movement is alike throughout.** The chest sensor sits between the pecs and is the least reliable of all; it jiggles, and pops when pecs pulse (Subject 4). Confirmed (chest138, chest139): at .75 and 3.31 s only the chest turns quickly (2-4 times its usual), about 6 degrees in 2-3 frames and back within 50 ms; pelvis, head and arms unchanged. The neighbouring joints inherit it (waist .36 / .61, neck .52, collars .7).
  - Change in the test copy: the chest sensor has its own slip, 5 degrees (others .6), shared out to its neighbours. Moment 1, chest: 106 and 144 -> 49 and 58 Nm (rest of the stretch 49 at its 95% level; live 22 and 23). Lower back: 180 and 227 -> 67 and 71 (rest 66). 8 performers, lower-back 99% level 165 -> 126 Nm, highest 296 -> 201 (live 81, 115). Glitch 59 -> 55 Nm.
  - Limits: a REAL quick chest pop (Popping, Krumping) is damped too; torque alone cannot tell it from a sensor pop. Subject 4 not run. Subject 5's high lower back (99% about 330) does not come from the chest. Version before this change: torque_test_v3.py, on the page as "first version".

- **David: no spring model (too specific per body). Use the other spine sensors: two on the shoulder blades, one at the back of the waist, one on the head; the chest rarely moves briskly without them showing it.** Confirmed (spine141, 142): the blades (SMPL collars 13, 14) are independent sensors and stay calm during both pops. Chest turning explained by the others: .5-3 Hz 66-96%; 3-8 Hz 0-23%; 8-20 Hz none, Subject 10 (Popping) included. My sharing of the chest's slip with the collars was wrong. One relation serves everybody (fitted leaving each performer out): .80 x mean of the blades + .10 x waist + 0 x head.
  - `RibCage` in torque_test.py: the ribcage's turning from frame to frame comes from those sensors, weighed by how far the two blades agree (80 ms; 40-200 ms alike); the chest sensor only says where it settles (2 Hz). Waist pieces and neck are corrected in proportion; collars untouched. Replaces the 5 degree chest slip.
  - Moment 1: chest 47 and 57 Nm, lower back 63 and 61 (first version 106 / 144 and 180 / 227; rest of the stretch 48 and 63).
  - Added pops of 6 degrees: false chest torque 68 (first) / 25 (5 degrees) / 15 Nm (ribcage), lower back 131 / 50 / 29. Added real brisk turns of 10 degrees, blades following .8 (assumed): 50 / 31 / 36 Nm, 87% of the turn comes through.
  - Undecided: in-the-air error is the same (60-63 Nm). Lower-back 99% level is higher than with 5 degrees in tap (142 against 104) and Vogue (257 against 226): real or shaking waist and blade sensors, not known.
  - Not covered: the raw chest sensor still shapes the body shown, weight torques and floor contact.
  - Full comparison repeated (tq135): legs, hips and shoulders as with 5 degrees; lower-back 99% level 139 Nm (5 degrees 126, first 165, live 81), highest 176 (201, 296, 115); one-frame glitch 59 Nm (55, 59, live 41); 3.8 ms per frame. Switches at live still give exactly the live torques (same147, 4 performers).

- **David on moment 2 (Subject 2, contemporary): considerable, roughly periodic chest torque, which seems wrong.** Confirmed: a 5-13 Hz ripple, a beat every 110-130 ms; chest 15.8 Nm against 3.8 live, lower back 33.5 against 7.3 (per148-159).
  - Largest single source (over half the ripple's power in moment 2; most of it in Subject 5): the hips' SIDEWAYS travel shakes by about 1.5 mm. With the tracker on the right thigh, the hips are worked out through the thigh sensor's angle, so its wobble moves the whole body. Evidence: the steadiest point of the body at that pitch is on the right thigh, about 15 cm below the hip, in S1, S2, S5, S6, S7 (45-78% of the hips' shake; S3 swamped by jumps), on no other part, and not on the thigh for S10 / S19 (tracker on the back). With the LEFT foot planted, that foot shakes along with the hips (share 1.02, S1, 6 s; .92, S2, 1 s only); with the right foot planted, not (-.15 to -.05).
  - `SteadyTravel` (thigh takes only): sideways travel followed up to 7 Hz, where a slip-sized shift (.6 degrees x 16 cm) would need a sideways push of a third of body weight. A real 15 cm sidestep in .2 / .35 s keeps 79 / 89% of its effort, 20 ms late. Up and down untouched.
  - The trunk sensors do not agree at that pitch (blades with each other: .90 below 2 Hz, .09 at 8-13 Hz in Subject 2; .03-.27 in all), so trunk slip raised from .6 to 1.5 degrees; 3 degrees gained little more and let through 80% of a brisk 10 degree turn instead of 85%.
  - Result, moment 2: ripple chest 15.8 -> 11.5, lower back 33.5 -> 21.0 Nm; 95% level chest 54 -> 47, lower back 101 -> 84; highest single chest peak 70 -> 75. 8 performers, lower-back 99% level 139 -> 115, highest 176 -> 142. Not solved: about 70% of the chest ripple is left, spread about evenly over travel, trunk and arm sensors.
  - Switches at live: still identical (4 performers). Glitch 55 Nm, 3.9 ms per frame. Earlier versions: torque_test_v5.py is the one before this change.

- **David: there are very real limits to how quickly and erratically the trunk can move; in moment 1 trunk torque should mostly follow the effort of moving the arms, whose clear period is lost under the fast oscillation.** Confirmed (arm160-164): the arms repeat every .6 s; of the test copy's chest torque over 60% was faster than 3 Hz and over a third faster than 6.5 Hz. Treating sensors one at a time cannot enforce this: small errors from all of them add up in the trunk.
  - `TrunkMuscle` in torque_test.py: effort of lower back, spine, chest, neck passes two 40 ms stages (about 4 Hz; muscle force building up and dying away), continuous, same for everybody. Last step, on the whole torque of those joints. Hips, legs, arms untouched.
  - Moment 1, live / before / now: chest ripple (5-13 Hz) 3.0 / 14.6 / 4.2 Nm; repeat from swing to swing, chest .42 / .61 / .76, lower back .14 / .54 / .65 (arms themselves .83); highest chest 23 / 63 / 30, lower back 40 / 82 / 43. Moment 2: chest ripple 3.8 / 11.5 / 3.5, lower back 7.3 / 21.0 / 6.4.
  - 8 performers against look-ahead effort below 5 Hz: chest likeness .71 -> .85, lower back .63 -> .79. Quiet standing jitter lower back .62 -> .28 (live .23).
  - Cost: about 40 ms more delay (90-95 ms behind the look-ahead effort; before 50). Real trunk effort kept at its highest point: movement lasting .5 s 87%, .3 s 69%, .2 s 49%, .1 s 28%. Loosening the trunk sensor slip to .6 again wins back only 5 ms. Against the unsmoothed effort the trunk keeps less than live (6-7% against 10-11%), which counts the sensor shake as effort.
  - Hip ripple is unchanged (moment 2: 32.6 Nm, live 14.0). torque_test_v6.py is the version before this.

- **David: the trunk muscle limit is in general an improvement, but moment 7 (Popping) may be oversmoothed; would a Kalman filter be better?** Tested (kal165) with a known brisk 10 degree trunk turn, blades, waist and head following, added every second. Trunk effort from one Kalman filter per weight (position, speed, acceleration) replaces the slip limit, travel limit, curve fit and trunk muscle limit on the trunk joints.
  - Middle of 8 performers, chest ripple / share of the turn's highest effort kept / its delay: chain with muscle limit 3.7 Nm / 32% / 80 ms; fixed Kalman 4 Hz 4.1 / 45% / 90 ms; two Kalmans, 4 and 10 Hz, mixed 5.8 / 50% / 60 ms. The chain loosened to the same ripple (6 Hz, 5.7) keeps 39% at 70 ms.
  - `TrunkKalman` (switch `kalman`): the quick one is believed as far as the two keep disagreeing in ONE direction (60 ms), the calm one where the disagreement trembles. Continuous. The 60 ms was the best of five settings tried on these same takes.
  - Page, muscle limit -> Kalman: moment 7 chest 99% level 39 -> 52 Nm (34 live, 59 before the limit), ripple 3.3 -> 5.0 (live 4.9); moment 1 ripple 4.2 -> 5.1, repeat .76 -> .75; moment 2 ripple 3.5 -> 5.7 (live 3.8). Holding still: as calm. Other joints identical; switches at live identical.
  - Open: the hips; speed not measured on its own; moment 7's extra chest effort not verified as real.

- **David: "Kalman looks very good. Do the hips."** Hip ripple split (hip167): with the load steady it is nearly all in the legs' movement part (weight+floor 5-9 Nm); the floor part is busy only when the load changes. So the Kalman pair replaces only the legs' movement part at the hips (switch `kalman_hips`); weight and floor push stay as they were.
  - Speeds (hip168), middle of 8 performers, ripple / 20 degree leg swing in .12 s, share of highest effort kept, delay / foot strikes, movement part, share of the look-ahead peak: chain 25.2 / 98%, 30 ms / 119%; 4+10 Hz (trunk's) 7.8 / 59%, 60 ms / 42%; 6+12 Hz 15.8 / 73%, 50 ms / 63%. Chosen: 6+12, by hand on these takes. Foot strikes: 50 in all, 21 of them Subject 5.
  - Page, Kalman trunk -> with hips (left hip ripple, live): moment 2 32.6 -> 25.4 (14.0); moment 7 33.2 -> 22.1 (12.0), highest 395 -> 190; moment 8 36.4 -> 29.6 (14.3); moment 1 8.3 -> 7.8 (5.0; mostly floor); moment 12 (S5) 81 -> 60 (36). A few right-hip peaks rise (moment 2 254 -> 289, moment 3 316 -> 334).
  - All other joints identical; switches at live identical (4 performers). Time per frame, alone: live 2.4, with everything 3.8 ms (99% 4.5).

- **David: hips look better, and with less lag than today's torques; knees and other joints are noisy too.** Split per joint (all171), test copy: arms' ripple is all movement; knee 15.6 of 17.7 Nm and nearly all of the ankle is weight + floor push.
  - Arms (collar, shoulder, elbow, wrist) and the knees' movement part: the same Kalman pair at 6 and 14 Hz, 40 ms (switch `kalman_limbs`; sweep arms172). Known gestures of .12 s keep 77-91% of their highest effort, 40-50 ms late (chain: 94-121%, 30 ms).
  - Floor push (floor173): ankle ripple comes from its PLACE, the heel/ball split, jumping at 5-13 Hz. `SteadyPlace` (switch `place`, .06 s, load-weighted memory, so a new landing starts afresh; the push on each foot unchanged): weight+floor ripple ankle 9.9 -> 5.6, knee 15.6 -> 14.3, hip 17.7 -> 17.3 Nm (place175). place174 is INVALID (wrong axes).
  - Page, moments 1-16, middle, node today / before / now: ankle 8.3 / 9.5 / 6.0; collar 4.6 / 7.0 / 4.7; shoulder 4.8 / 6.4 / 4.3; elbow 1.0 / 1.3 / .9; knee 12.8 / 18.0 / 17.1. Trunk, head and total load unchanged; switches at live identical. Time per frame 2.5 -> 4.5 ms (99% 5.3).
  - OPEN, knees: what is left is the strength and sharing of the push, in S2, S3, S5, S7. 79-92% of the body's up-down shake there is the hips' up-down travel (push177); a point at the thigh tracker is NOT steadier, so this is not the thigh sensor's slip. Tracker shake or real bouncing: undecided.
  - Label: "Live torques" on the page meant the current smpl_torque node; renamed "Current smpl_torque".

- **David: when the knee effort jumps the body looks smooth; work on the up-down travel. (He will later want the new code optimised.)** Confirmed false (up178): with a foot loaded and still, the foot seems to bob with the hips; share of the hips' 5-13 Hz up-down shake seen in the foot .68-1.16 in 13 of 16 feet (S1 right .45, S5 right 1.69), chance near 0; for the tracker on the back too. The leg's own reading of height is no steadier than the tracker's, so it cannot simply replace it.
  - The push strength came from a 60 ms curve fit to the body centre's height, then filled in where contact is confident; that filling makes it average 103-109% of body weight. Plain filtering gains nothing (push179): what it takes from the ripple it takes from real bounces or adds as delay. The two-speed pair does not work on a single up-down signal.
  - `SteadyPush` (switch `push`): the standing foot is a witness. Its bob is partly taken off the body's height, and a quick change (8 Hz against 4 Hz) is believed as far as tracker and standing leg both show it (100 ms, cubed, continuous); with no foot down the tracker is believed. No filling: average 95-100% of weight. Sharing between feet as before.
  - push183, middle of 8: false ripple of the push 3.7 kg (node 6.4 with filling, 11.8 without); a real 3 cm bounce of .24 s on a standing foot keeps 84% (node 80%), 50 ms late (30); in the air 4 kg (node 11). Settings chosen by hand on these takes.
  - Page, moments 1-16, middle, node today / before / now: knee 12.8 / 17.1 / 15.8 Nm; moments 4, 6, 10 (S5, S7, S2) 36.1 -> 29.2, 24.3 -> 19.5, 23.8 -> 19.1; moments 2, 3 only 15.5 -> 15.1, 18.6 -> 17.8. Ankle 8.3 / 6.0 / 5.5. Hip 13.2 / 24.1 / 23.8: hardly changed.
  - What is left in the knee (knee182, one ingredient slowed at a time): standing 10.6 Nm (strength slow 8.2, sharing 9.4, place 9.7, all three 5.7); stepping 14.0 (sharing slow 10.3), where weight passing from foot to foot is partly real.
  - Trunk torques change where hands or hip carry weight (S3 floor work): expected. Switches at live identical. About 4.6 ms per frame (node 2.5).

- **David: work on how weight is shared between the feet.** One ingredient held slow at a time (share184), middle of 8 performers, 5-13 Hz:
  - Both feet down: the split wobbles 5.7% of weight; nearly all from the sideways acceleration that places the balance point (slow: 1.4%, knee 8.4 -> 6.3 Nm). Body centre and foot heights: no effect.
  - Weight changing feet: 8.5%, from the belief about who carries (slow: 3.7%, knee 14.9 -> 10.5).
  - Tried causally (share185). Plain 40 ms smoothing of the belief: knee 10.6, but weight on a raised, moving foot 6.1 -> 8.7 kg. Steadying it only while the feet stay on their place gains much less (12.9): most of the quick changes are real steps, so they are left sharp.
  - `SteadyShare` (switch `share`): sideways acceleration averaged over 80 ms; the belief used for sharing steadied over 150 ms for feet that stay in place, moving with the foot as soon as one moves or rises. Contact belief and contact strength unchanged (same188).
  - As built (share187 with the switch passed to the workers; the first on/off comparison was void): both down 5.7 -> 2.4%, knee 8.4 -> 6.5; changing 8.5 -> 6.4%, knee 14.9 -> 12.7; raised moving foot 6.2 -> 6.7 kg; a landing foot takes its weight 30 ms after the belief instead of 10.
  - Page, moments 1-16, middle, node today / before / now: knee 12.8 / 15.8 / 14.2; hip 13.2 / 23.8 / 21.9; ankle 8.3 / 5.5 / 4.2 Nm. Switches at live identical; 4.5 ms per frame.

- **Fault found and repaired in `SteadyPush`: thin load spikes at hard landings.** The trust in the standing foot came from the load it carried, and that load from the push: the push flipped between 0 and 3 x weight from frame to frame (S5 moment 4, frames 205-208). Trust now comes from the contact belief: it builds up over .05 s and is gone when the foot leaves; without a witness the leg's reading is the tracker's. Older numbers above for the push are from before this (torque_test_v12.py).
  - push190, middle of 8 (spikes: total): false ripple 3.9 kg (before 3.5, node 6.3); real bounce 84%, 50 ms; thin spikes in the push 21 (before 69, node 127); hard landings 86% of peak, 70 ms late (before 82%, 70 ms; node 95%, 40 ms).
  - Page, moments 1-16, middle, with sharing: knee 14.5, hip 21.9, ankle 4.3 Nm. Thin spikes in a foot's load: node 123, now 13.
  - Lesson: look at the curves, not only the averages; the ripple measure did not show the spikes. The page's server keeps results in memory: restart it after every new run. The page also failed to play once because its opening choice had been removed from the menu; it now opens with the newest version, tested by playing all 18 moments in a browser.

- **Hips (2026-12-30), two additions to the test copy, both switchable.**
  - `PlantedLeg` (switch `plant`): a standing leg is measured from the floor up; quick movement a planted foot seems to make is taken off the whole leg. Fades with foot speed (.3 m/s), so slides stay. Hip ripple, standing leg 14.4 -> 12.9, other times 22.2 -> 21.1 Nm (hip192-195).
  - `FootFriction` (switch `friction`): the floor force in smpl_processor is purely up-down, so the hip was charged with stopping a landing foot sideways. Force = foot's sideways acceleration x sum of leg mass x (distance from hip / leg length) squared, x belief, limited softly by .8 of the load. Middle of 8: hip ripple near landings 25.3 -> 21.3, elsewhere 18.3 -> 16.9; knee 13.0 -> 12.3 / 11.4 -> 11.5; average hip torque of a loaded foot 84.9 -> 82.2, lower for 7 of 8, S6 unchanged (side201).
  - Page, moments 1-16, middle, hip: node 13.2, sharing 21.9, plant 21.0, friction 19.4 Nm. Knee 14.5, ankle 4.4. Loads on the feet identical; joints outside the legs identical; same147 0.0; 4.7 ms per frame (node 2.4).
  - Tried and dropped: `FloorStop` (giving the foot its up-down load sooner): load 15 ms sooner, hip peaks unchanged, so timing is not the cause (stop198, torque_test_v15_floorstop.py). Friction for the whole body's sideways acceleration: average hip torque rises 85 -> 100, the acceleration is too shaky for a lever of a leg's length. Friction for the whole leg's acceleration: best at landings (19.5) but knee elsewhere 11.4 -> 14.4. side199 is void: stored torques are in the parent joint's frame, not room directions.
  - Not solved: thin hip spikes. S5 87 frames (node 29), the others 0-9. In S5 mostly the movement part, with the foot at 2-2.6 m/s; S2's come from weight+floor.

- **S5's thin hip spikes are the leg alone, not the tracker (spike207; two 10 s stretches, 56 spikes).** David: hips version "in general this all looks better"; S5 has many quick jumps, steps and double steps. At a spike the head follows 6% of the foot's jump, pelvis 11%, other foot 12%; whole body jumps with it in 7%. 44 of 56 with the foot down or landing, foot jump 51 m/s2 at .7 m/s (equally quick feet without a spike: 22). So mostly feet being stopped by the floor. The 2-2.6 m/s noted above was the highest speed within 30 ms, not the speed at the spike. Not separated: true knock or leg sensor jolted by it.

- **2026-12-30: the test copy is now in the code: `torque_method = 'steady'`** (`steady_torque.py`, option on `smpl_torque`, default 'standard'). Made for contact_method 'shared_body'; without it only the movement and noise parts work. torque_test.py stays as the reference.
  - Same maths, rearranged: six weights per segment come in opposite pairs, so four vectors per segment instead of six; all three Kalman pairs in one array; both bodies in one pass; the standard movement part is skipped. Per frame, S2: standard 2.54 ms, test copy 4.75, steady 3.22 (99% 3.91). Through the node's worker process 2.9 / 3.5 ms.
  - Checked: 'standard' bit-identical to before (3 performers x 5 contact methods x 200 frames, 51000 arrays: std209); 'steady' equals the test copy to 6e-11 Nm once a one-frame start difference has faded, 8 performers (steady210); tests/torque/test_steady_torque.py (switching, reset, broken frame, contact methods, 60/100/120 frames a second, worker process); node menu, saving, old patches load as 'standard'.
  - Different on purpose: per-frame constants became per-second (same at 100); the trunk's weight is spread by the body's own axes, not by the first pose of the take (trunk up to 1 Nm, S3 4 Nm; pelvis up to 7); broken frames do not enter the memories.
  - Trap: the processor must not have an attribute `_steady`: torque_test.py uses that name, and lost its memory every frame when it did.
  - Not done: tried live on a body.

### 2026-12-30 — Touch: who may carry (smpl_torque_landing only, switch `check_touch`)

Seen by David in Subject 15 take 10; judged against the session video (video = data - 0.35 s).

Faults, all in shared_body:
- Chest stand (50-65 s): feet high in the air were believed planted, and the height correction pulled the whole body
  down up to 55 cm until they met the floor. Same with either tracker_place.
- Plank (37-45 s): 30 kg on the seat. The hips' reach is a box around the whole thigh, 27 cm; real skin there 13 cm.
- Every candidate point got a few grams, and hands near the floor got kilograms on weak evidence.

Changes: a foot is believed by how far it is above the body's own lowest surface (half at 25 cm, .9 at 17 cm); other
parts carry as far as they are seen to touch, or are the lowest surface; the hips use their own skin.
First try used evidence alone and lost 10 of 75 kg in bridges, where evidence for planted hands drops out: hence "lowest".

12-31, David: "why does the body rise linearly around frame 6000?" The file is flat there. As the feet came down to
15-20 cm beside the head they were believed again and the height correction followed them. A foot may now teach the
height only within about 10 cm of the lowest hand, knee, seat or head (TEACH). Comparing it with the other foot too
moved up to 72 kg between the feet in capoeira, so foot against foot is left to the model. In bridges the hands are
no longer pushed through the floor (up to 16 cm), and the feet, which float in the file, carry less: 28 -> 18 kg.

12-31, one floor. What David saw at 6300-6500 was the contact CIRCLES falling (9 -> -7 cm), not the body rising: the
drawn body is the file, the circles sit at `_inferred_floor_height`, which follows the lowest foot at up to 2 mm a
frame, and it also feeds the contact evidence. In this node, with shared_body, the floor is now `floor_height`, fixed.
Ordinary stretches unchanged; handstands better (S14 take 3 frame 3148: hands 4 / 107 -> 61 / 61 kg, peak torque
392 -> 186 Nm); a drumming hand 8 cm up gets 10 instead of 5 kg; take 10's plank peak is now 571 Nm (hands captured
high, so the feet get the load). Still open: the hidden height correction sinks 11 cm at 6300-6500, because feet and
hands are compared with each other, which David rightly calls unreliable when tightly wound. Proposed, not built: judge
a foot against the floor already learned.

12-31, circles (David's idea): `smpl_torque_landing` sends each contact point at the skin of the DRAWN body straight
below it, not at the floor (`contact_places`; hook `_contact_places` in smpl_nodes, None = as before). Within about
.5 cm of the real mesh (left hand of S15 take 10: 1.2), .9 ms a frame, loads and torques untouched. TRAPS found:
`shared.raw.H` / `raw.gl` = incoming body, `last_world_pos` / `_prev_global_rots` = corrected body (differ by the
tilt, ~3 deg); `raw.H` leaves fingertips 26, 27 at zero.
FOUND, since fixed in `smpl_torque_landing` only (`real_shoulders`): `use_s_curve_spine` moves spine3 by 3.7 cm (front-back) in the torque skeleton and the collars keep
their offset from it, so both ARMS move with it: 3.7 cm back when upright, 3.4 cm too high in take 10's chest stand.
In every subject, in smpl_torque too. Would be put right by taking spine3's move out of the offsets of joints 13, 14.

12-31, shoulders put back (`real_shoulders`, test node, shared_body only): on the 12 stretches ordinary takes keep their
loads (within .3 kg), trunk torques change by 0-3 Nm, highest torque within 1.5%. S15 bridge (take 14): hands 57 -> 42,
feet 18 -> 33 kg, highest torque 292 -> 258. Plain balance asks the hands for .2-.4 of the weight there; they got about
.9 before, .6 now. So the touch rule above, which moved the bridge 28 -> 18 kg on the feet, had moved it the WRONG way.
Its feet are captured 12-20 cm above the hands.

12-31, balance before height (`height_doubt`, `nearness`; `trust_heights` = True is the old way): balance was always in
the sum, but a point's claim fell as exp(-(height / 8 cm)^2) above the lowest, so feet captured 14 cm up had 5% of it.
Now the height between two contact groups is as uncertain as the segments between them make it: 6 deg of direction error
times each segment's LEVEL length (trunk = one segment), added as squares. 1-4 cm standing or stepping, 6-7 in a bridge or
capoeira. Heel against ball keeps the 8 cm. S15 bridge: feet 33 -> 50, hands 42 -> 26 kg, highest torque 258 -> 127, load
centre to body centre 18 -> 7 cm (first 10 s); same for 6 and 10 deg, a little less for 4. The seven upright stretches:
averages unchanged, at most 10 kg moved in one frame. Capoeira averages unchanged, up to 32 kg for moments. S15 take 10
highest 635 -> 517. A drumming hand 8 cm up gets 2 kg more at one moment (7 -> 9).
Height LEARNING (TEACH) still compares feet with hands by a fixed scale: the 11 cm shift at 6300-6500 is still there.

12-31, reverse bridge (S15 take 14, 7000-9000), David: feet far too high, spine curve misapplied. Right: the suit has
hips 120 deg back and spine about 5; pelvis and chest sensors point the same way. Video (floor not used) wants the pelvis
turned 41-53 deg there, and over all bridges the spine at 37-41% of the arch whatever share the suit gave it. Built as
converter option `shared_arch` (share .4): each take predicted from the other four fits the video better (take 14 miss
per still 16.1 -> 8.7; take 10 better overall but its feet end 5 cm further above the hands). Floor misses by trunk
attitude: take 10 upside down +6 -> 0 cm, take 11 +4 / +10 / +11 -> -1 / 0 / +1, take 14 upright +8 -> 0. Feet above
hands in the reverse bridge about 25 -> 5-10 cm; feet load 1 -> 56 kg. Even joint spacing: no gain, not used.
Torques rise where the arms hold the body: 14 at 8300-9100 typical highest 42 -> 91, take 10 at 5800-6900 62 -> 97 Nm.
Files: Subject15_Contortion/smpl_shared_arch/. This explains much of what follows for takes 10, 11.

12-31, S15 take 14 at 2000-2250 and 9500-9700 (David: the shift upsets the hand / feet balance). Hands and feet stay on
the floor in the first, so their gap measures the error. TWO errors (scripts and stills: `contact_labels/work/shared_arch`):
1. The pelvis error is SLOW. Turn needed per 10 deg of hip bend: 1 deg between moments up to 3 s apart, 3.5 over 15-60 s.
   At 2000-2250 the hips ease 96 -> 68 deg, the turn needed stays 18-23, `shared_arch` drops from 23 to 13 and so opens
   the gap from about 4 to 11 cm; the uncorrected file keeps it near 12. Best so far: .31 x (hip bend / 10)^2 / 10 deg
   (30 deg at 100), slowed by 2 s: typical error 3.0 deg against 4.5, reverse bridge +3 against +6. Same video fit as
   `shared_arch` without the slowing (8.4 per still both). Not built.
2. DEEP KNEE BENDS are over-read. 9640-9780: suit knees 140-163 deg (150-173 as a pure hinge); off the hinge left 11-19 deg,
   right 45-60 (an earlier "twist -106 / +146" here was an artefact of measuring twist near a full fold).
   Video at 9625-9725: shins 15-35 deg nearer upright in the picture than the suit has them, left thigh 11-17 deg the
   other way (at 9425 the shins differ by 6-10). Ankles 36-39 cm up with the feet flat. Guess: calf against thigh pushes
   both straps. At 2000-2250 the right knee goes 50 -> 114 and the right ankle rises 3 cm: probably the same, not checked.
   Not modelled yet.

12-31, David: is the slow pelvis error the Shadow solver ramping in a correction? Very probably not (heap test below). Creep of the pelvis against
thighs and chest in quiet moments: arched over 100 deg +1.9 +-.5 deg/s, towards MORE hip bend (7 moments, 13 s), gone with looser
limits (+.1 +-.3 at 18 deg/s); none upright or folded. After quick arching (24 cases) no systematic drift in 3 s
(+-1-2 deg). A pull to the probable would take bend OUT of the hips. Subject 15's raw takes no longer exist (David).
HEAP TEST: two raw takes of 2026-06-16 (`~/Documents/Motion/take`, reader `ms.py` in `contact_labels/work/shared_arch`) hold the
suit apparently lying in a heap: knees at 177 and 180 deg, feet at 173-175. Over 90 s each the solver left them there (1-2 deg), and
solved tilt against each sensor's own accelerometer stayed constant within .3 deg (offsets 2-4 deg, head 10). So no joint
limits and no slow pull to the probable, with those settings. Not tested: errors that build up during movement, and
whether the settings of 2026-04-16 were the same. The suit has
sensors at Hips and Chest, none on the spine between.

12-31, curve tested alone, no lag (David: prefer few, principled pieces; at 9590 pelvis to ribs is FLAT in the video, the main
bend is at the base of the ribs). Pelvis turn = .35 x hip bend^2 / 100, no onset, no share. Not built into the converter.
Feet-hands gap in bridges, takes 3 / 5 / 13 / 14: as converted 15 / 10 / 12 / 12 cm, `shared_arch` 3 / 1 / 6 / 6, curve 1 / 3 / 3 / 3 (each
take from the others). Video miss 27.2 / 19.2 / 18.8 px; strength from the floor .35, from the video .40. WHERE the bend goes
(SMPL joint 3, 6, 9) changes neither measure: David's eye decides, joint 6 = base of the ribs.
But the curve fails both marked places: 2000-2300 gap 0 -> 7 -> 4 cm, 9580 slope pelvis to ribs -46 deg (as converted -64).
Levelling planted hands and feet instead (no fitted number) gives slopes of -5 to -15 deg at 2000-2300, -5 to -10 in the
reverse bridge, -20 at 9580: the flat back David sees. From 9640 it demands an impossible spine bend: that is the knees.

12-31, PLANTED ARCH prototype (scripts: `contact_labels/work/planted_arch`, main one `plant.py`; not in the converter yet). David: which limbs
support is decided by whether the pose REQUIRES it, not by height or stillness. Pelvis turns, bend goes in at the base of the ribs.
- Prior: curve .35 x hip bend^2 / 100, doubt as large as the curve itself. Legs apart lower the curve, not the doubt.
- Chance that both ends are needed: balance point outside the area of the feet alone, outside that of hands / forearms / head
  alone, near the line between the two, trunk not on the floor. It enters as a PROBABILITY (one floor, or anywhere within a metre),
  so far-apart ends need no rule of their own.
- Foot height is doubtful by the toe when pointed (ball or tip: David, take 14); by 14 cm for knees bent past about 130 deg.
- Take 14 2000-2300: gap 9-12 -> 4 cm or less; 9580: 19 -> 0; from 9640 it lets go (knees). Video miss 27.2 as converted,
  19.2 `shared_arch`, 18.8 curve, 17.7 this.
- LIVE: plain Kalman runs away (-400 deg, takes 3, 10): the height gap is too nonlinear and at times has two answers. Keeping a
  probability for every turn from -10 to 100 deg (same idea, a histogram filter, spread 20 deg per root second, evidence worth .1 s) is sound:
  60-120 ms behind, video miss per take within 1.1 px of the look-ahead version. Speed live not measured.
SCAN of all subjects (219 takes): hips back over 60 deg only in S15 (316 s) and S12 (6 s, kicks). S21 has NONE: handstands, folds,
splits (poses checked by drawing). Belly down on hands and feet the feet read LOWER than the hands: S2 -3 to -12, S6 to -17, S11
-9 to -13, S12 -8, S15 -3 to -11, S21 0 to -14 cm; S5 0. Belly up they read higher (S15 +12, S6 +7). Same direction as bend booked to
hips not spine, both ways; not proven (wrist and palm height could add a few cm).
Back height while lying, by leg raise (seconds): S3 +12 (legs low, 4) / +8 (20-50 deg, 8) / -3 (50-75 deg, 5) cm; S6 +5 / +4 / 0;
S5 the other way. So S3's back does sink about 15 cm when the legs go up: it is in the files, not only in the circles.

12-31, PLANTED ARCH: is it principled or overfitted (David)? Prototype frozen, then tested on S15 takes 6, 8, 11 (video never used
before; 114 arched stills; `fresh.py`, `robust.py`, `harm.py`, `loose.py` in `contact_labels/work/planted_arch`).
- Unseen video miss, px: as converted 26.2, `shared_arch` 21.1, curve alone 20.2, prototype 19.7. Gain over as converted 6.4 (4.9-8.2),
  over the curve .5 (.2-.9). Where it says both ends are needed: curve 17.7, prototype 17.7: the video does NOT separately confirm the
  floor part there, only that it does no harm; the gap goes 9.6 -> 1.1 cm, but that is what it solves for. On the stills it was built
  with the gain over the curve was 1.1, nearly all from takes 10 and 14.
- Curve strength .35 is the one fitted number that matters (halved: 19.3 against 17.7 px); unseen video alone would like .55.
- Balance margin matters some. Toe doubt, knee doubt, trunk-on-floor test: no measurable effect. Drop toe and knee terms.
- WHERE the bend goes (ribs or suit pattern) is not testable with these joints; it rests on David's eye.
- 9640-9700 stays wrong with or without it (42.5 -> 41.3 px).
- Others: at most 2 deg of turn in 12 of 19 performers. False alarms: S12 take 8 single-leg kicks (to 38 deg, about 7 s): the MEAN of
  the two thighs is taken as the hip bend, wrong with one leg kicked high. S6 68 s over 2 deg, at most 12.
- Same performer and session throughout; no second performer with bridges exists to test on.

12-31, PLANTED ARCH on takes without an arch (David: regressions?), all 219 takes at 20 Hz (`regress.py`). Pelvis turned by less than .1
deg in 88-100% of the time per performer. Largest turn at most 2.3 deg (feet against chest 1.4 cm) in 13 of 19 others; more in S6 13, S12 38
(20 cm, single-leg kicks: a real regression), S20 7, S10 6, S11 5, S14 4 deg; S15 away from arches 5.5 deg, 3 cm. Judging each leg
separately cuts S12 to 7.5 deg but costs the bridges: unseen video 19.7 -> 20.9 px (`shared_arch` 21.1), 2000-2300 gap 1.9 -> 5.3 cm.
So keep the prototype as it is and use it only by choice, for takes with bridges. Torques not compared.

12-31, PLANTED ARCH BUILT: `planted_arch` in `shadow_take_corrections.py`, off unless asked for (`--fix planted_arch`), without the toe and
knee terms. Subject 15 written to `smpl_planted_arch/` (13 takes, recipe beside them); `smpl/` and `smpl_shared_arch/` unchanged.
- Fault found on the first conversion and fixed: S15 take 2 12330-12720, face down, knees straight out to the sides (frog pose): the
  hip angle means nothing there and was read as a 115 deg back-bend, turn 69 deg. The doubt now shrinks with the thighs' length in the
  bending plane (no new number): 0 deg. S12 kicks 27 -> 13 deg (at 10 Hz), others unchanged.
- Video miss: takes used 17.7, unseen 19.8 px. Take 14 gaps 2.0 / 1.6 / 1.4 cm (2000-2300, 7300-8150, 9500-9600).
- OPEN: "floor": "body" puts take 14's floor at -3.524 m; takes 10-13 say about -3.58 (`smpl/` had -3.644). So it stands 6 cm
  too low in the 5 s upright, and sinks further than before while lying at the end (9645-9905: elbow -29 cm, was -18). With -3.58
  the bridges would hover about 6 cm instead: body height in a bridge and standing disagree (tracker on the thigh). David chose -3.58: set for take 14 in the folder's recipe, take reconverted.
- Not checked: torques on the new files; the face-down arches of take 2 (71 s, no video of them compared).

12-31, TORQUES on the Subject 15 versions (`tq.txt`, `tq.py` in `contact_labels/work/planted_arch`): 12 stretches of 9 takes, landing node; the four
take 14 stretches also in plain `smpl_torque` steady. Mean of the 12, as converted / `shared_arch` / `planted_arch`: feet 23 / 33 / 37 kg, arms
44 / 32 / 28, typical highest joint torque 92 / 94 / 96 Nm, near-peak (99.5%) 164 / 169 / 153, jump per frame 10 / 9 / 8. Plain node, take 14: feet 9 / 28 / 39,
highest 102 / 102 / 94.
- Reverse bridge 7300-7800: feet 1 / 59 / 61 kg, highest 106 / 65 / 68.
- Take 14 8400-8900: highest rises 46 / 101 / 87. Video: forearms AND both feet (on the toes) are down; feet 9 / 10 / 24 kg. The load
  is more believable; the torque size is not confirmed by anything.
- Takes 10 (7110-7610) and 11 (14667-15167) are CHEST stands: chin, chest and shoulders on the floor, palms down, feet in the air or by the head. No version puts
  any load on the chest (arms 34-64 kg, head 1-37): torques there cannot be trusted in any version. Contact fault, not a pose fault.

12-31, WHY THE CHEST GETS NO WEIGHT (trial only, nothing built; `hlog8.py` EXTRA=S/SC/K, `chcmp.py`, `chreg.py` in `work/planted_arch`):
- The contact groups (`contact_logodds.py` BODY_GROUPS) are feet, hands, knees, hips, elbows, head, pelvis. No chest, no shoulders: they can never carry.
- Adding them is not enough: body parts use the NEAREST skin, chest 2.1 cm from its joint; on the mesh the chest's lowest skin in these poses is 10 cm below it,
  shoulders 7-8 cm (the model has 1-3).
- With both put right, landing node, `smpl_planted_arch`, chest + shoulders carry: take 11 0 -> 33 of 74 kg (head 37 -> 25, hands 34 -> 14); take 10 0 -> 27 of 76
  (head 17 -> 12, hands 43 -> 25). Chest itself only 2-4 kg, the shoulders the rest. Typical highest torque does NOT fall: 97 -> 107, 53 -> 60 Nm; shoulders 33 -> 16, 37 -> 20.
- No side effects in 5 other stretches (takes 2, 5, 8, 14 twice): identical, except 14 8400-8900 at most 2 kg on the shoulders. Other performers not run.
- Separate: in take 11 the whole body sits 10-18 cm below the floor; take 10 3-9 cm.

12-31, BUILT in `smpl_torque_landing` on David's yes: chest and shoulders may carry (`trunk_contacts`, processor attribute, on; not a widget).
- `contact_logodds.py`: TRUNK_GROUPS + option `trunk_contacts`, off by default, read by `get_active_groups`; only the landing estimator turns it on, and only with
  a body model, since the skin depth is measured there (`_trunk`). Plain `smpl_torque` replay (take 14, 7050-7800): exactly the same.
- Same result as the trial in S15 (take 10 differs in the first 4 start-up frames only). Standing: under .0001 Nm. Tests: 3 new in test_landing_touch.py; all three files pass.
- Subjects 2 and 6, off -> on, 4 s each, right_thigh, 75 kg (older files store no mass). No change at all in 6 crouches, folds and low poses with the chest over 15 cm up. In the 4 with
  the chest near the floor, chest + shoulders carry: S6 t11 28417 20 kg, S6 t1 908 15, S6 t9 3276 18, S2 t3 32263 13, taken from elbows, hands, seat; highest typical
  175 -> 167, 197 -> 168, 125 -> 116, 167 -> 167 Nm. Not compared with video.

12-31, HEEL AGAINST BALL (David: raised heels keep load, circles jitter; scripts in `contact_labels/work/heel_ball`). Outcome: coherent heel shift built, see next entry; jitter left alone.
- Raised heel: the split allows 8 cm, so a heel 3-8 cm up kept about half the foot's load (S13 t13); the old method moved it all by 11 deg. Flat feet read the same to .1-.7 cm
  per performer, plus 0-1.5 cm constant per foot (S1 right 14 deg: unexplained).
- Jitter: follows the sideways acceleration that places the balance point (-.8 to -.94 in quiet standing), not heel height (shakes .01 mm).
  In quiet two-foot standing the planted feet shake along with the pelvis, so it is mostly tracker.
- Written, off: single-frame heel rule + 80 ms averaging. David prefers tilt RELATIVE to the foot's own flat, over frames that agree (coherent shift). Not built.
- **David: careful, on one foot near the edge the flicker is real balancing (S6 leg lifts, t1/t9/t11).** Tested on one-leg balances, 3-8 Hz: standing shin (no tracker in it) goes with the tracker's
  sway beyond chance in S6 t11 .29 (chance .19), S6 t9 .35 (.26), S20 .26 (.19), S15 -.42 (.19), not S18, S12 borderline. Slow sway (.7-3 Hz) agrees with the pose in S15 .52, S20 .45.
  Ankle swing 3-8 Hz, now / averaged / believed as far as tracker and legs agree: S6 t11 14.2 / 6.7 / 11.1 Nm, S6 t9 9.0 / 5.3 / 9.1, S18 6.1 / 2.4 / 2.1, S15 1.8 / .8 / .7, S12 3.4 / 1.1 / .9.
  So BOTH take real effort away; neither may go in as it is. Subtracting the feet's shake outright does not work (leg readings are as noisy).
- Lead, untested: the sole itself rocks .1-.6 deg at 3-8 Hz when balancing on one leg, about .01 deg in quiet two-foot standing: a sign of real effort without the tracker.

12-31, COHERENT HEEL SHIFT, built in `smpl_torque_landing` on David's yes (`FootTilt`, processor attribute `foot_ends`, on). The single-frame rule and the 80 ms averaging are removed.
- Per foot a running belief that one end is up: heel height over ball against that foot's own learned flat (starts within 1.2 cm, spread .7 cm), evidence per frame limited, so a clear lift takes
  3-4 frames (a slow one is seen before it passes 3 cm). A raised heel teaches the flat nothing. Load worked out with and without the raised end, mixed by the belief.
- Share of the foot's load on a heel 3-5 / 5-8 cm above its flat, before -> new: S13 t13 45 / 56 -> 3 / 7%, S15 t10 45 / 30 -> 1 / 0, S6 t11 50 / 37 -> 3 / 0, S1 38 / 26 -> 3 / 1. Flat feet within 2 points. (`ticmp.py`)
- No flutter: shortest state on a standing foot 90 ms (S13 jumps), none under 60.
- Balancing on one leg, 3-8 Hz ankle swing, heel down: S6 t11 12.3 -> 12.7, S6 t9 8.9 -> 8.8, S18 6.1 -> 6.1 Nm. Heel UP (S6 t11, 5.8 cm): 17.4 -> 6.1: the load no longer runs back to a heel that is in the air. (`tick.py`)
  Limit: the ball is one point, so real balancing between ball and toes is not shown at all.
- Tests: two new in test_landing_touch.py. Standing jitter still open (lead: rocking of the sole).

12-31, TOUCHING FEET GET TOO MUCH (David, S6 take 11, slow stepping at the start; S13 t13 looks good to him). Diagnosis; what was built is in the next entry. Scripts in `contact_labels/work/touching`.
- The same in plain `smpl_torque`; not caused by today's changes. Example 1850-2100: left foot comes down slowly from 10 cm above the right, gets 18-23% of the weight from 1875 on.
- Cause 1: a foot hovering nearly still is believed planted (story "both" from 1860, foot 12 cm up). Rare in his marks (feet marked off are believed down 6% of the time; no slow hovers marked).
  A tight height rule is wrong: planted feet differ by 2.8 cm (middle), 7.6 (90%).
- Cause 2: a foot has length but no WIDTH in the weight sharing, so leaning on the inner edge of the standing foot counts as weight on the other. Balance needs 0-7% on the left with a sole
  9 cm wide, 14-21% with none; given 18-23%.
- `tccmp.py`: load on feet he marked touching / landing while the other carries, against the least balance needs.

12-31, WIDTH OF THE FEET, built in `smpl_torque_landing` on David's yes (`foot_width`, processor attribute, on). Sole 9 cm wide in the weight sharing. For two feet: how much must each carry at the
least; what is left is shared in the same proportion, less to a higher foot. No memory, no time constant (a version that held on to the old split was tried and dropped: landing later, touching no better).
- S6 t11 1875-1950, left foot: 16-21 -> 6-9% of the weight (same start of the replay); 2000-2025 27-29 -> 14-17.
- His marks, other foot carrying (26 clips): touching 13 -> 10% (balance needs 8), landing 31 -> 25 (needs 33), lifting 35 -> 36, carrying 49 -> 49.
- HOVERING FOOT NOT BUILT: against the marks a slow hover cannot be told from a planted foot by height over the other foot, by the model's evidence, or by travel (feet over 9 cm up with good
  evidence were marked down 97%; slowly sinking ones 91-100%). The model's belief fits the marks at every level of evidence. A rule would deny real contacts. (`evt.py`, `evt2.py`)
- Checks: S13 jumps, S10 footwork unchanged. Quiet standing: ankle flicker .7 -> .2 (S13), 1.0 -> .4 Nm (S15). One-leg balances, quick ankle swing S6 t9 9.7 -> 8.1, S6 t11 10.2 -> 10.0, S18 5.7 -> 5.1.
  Cost: S15 t14 bridge, knee quick swing 5.0 -> 7.6 Nm, split between feet wobbles 2.7 -> 4.8%. .3 ms a frame.

12-31, SOLES WITH TOES (David: S6 t11 "still way too much contact on the unnecessary foot": bent against straight knee, no abrupt stop, body leaning away from the hovering foot).
CORRECTS THE ENTRY ABOVE: its 6-9% came from a replay started at 1100. From the start of the take, as David sees it, the foot still had 13-25%.
- His cues against his marks, among feet believed down, other foot carrying, carrying against touching (`cue2.py`): where the body is between the feet .89, straighter knee than the other .76
  (.63 on takes left out, nothing beyond the body's place), yielding of the ankle after arrival .65, abrupt stop .57, the model's contact evidence .47 (`fit.py`). So: down is judged by motion, CARRYING by the body.
- `one.py`: on the right foot alone (1800-1840) her body is 16 cm ahead of the heel, 4 cm in: the front inner corner of the sole. It moves only 1 cm forward and 2 cm in while the left foot comes near (to 1960).
- Two mistakes in the width version: the sole ended at the ball (15 cm), and "the least a foot must carry" still held the wish for equal heel and ball. Now toes (5 cm), and the least asks for balance only.
- S6 t11 left foot, from the start, no width / width / now: 1900 21/18/5, 1980 24/25/7, 2060 21/14/8, 2100 22/17/16, 2140 21/17/15 (by then the body has moved 6 cm towards it). Right foot 300-620: 15-29/11-17/1-11.
- Marks, no width / now: touching 13 -> 3%, landing 31 -> 25, lifting 35 -> 32, carrying 49 -> 49.
- What the toes carry goes to the ball with some of the heel's, so the pressure stays forward; simply adding it to the ball took ankle effort away (S6 t9 36 -> 29 Nm). Now 37; quick ankle swing 9.7 -> 9.2,
  S18 5.7 -> 6.8. S13 jumps unchanged; S10 quick knee swing 29 -> 32; S15 t14 knee 5.0 -> 5.7 (width version 7.6). Quiet standing S13: split between feet drifts more (.5 -> 1.4%).

12-31, HAS IT CARRIED YET, AND STRIKES (David: the balance point stays still and tight to the planted foot in S6 t11 around 500 and 1900-2000, yet contact is asserted; trust it more in slow movement).
His remark on 1900-2000 was probably made on the version before the toes (app started 14:26), the one on 500 on the toes version (restarted 14:47). Built in `smpl_torque_landing` (`calm_balance`, on):
- Weight goes to a foot that has come down only once the balance point has gone where the other foot could not hold it; from then until it lifts, need alone decides. Fades with sideways speed.
  Reason for the fade: marked one-foot moments, balance point outside the sole, 3 of 4 within 3.6 cm below .1 m/s, 5.9 at .2-.3, 8 at .3-.6, 11.5 above.
- S6 t11, kg, width without toes / toes / now: right foot 500: 11/6/2, 700: 15/10/5, 900: 20/17/16, 950: 31/27/27; left 1850: 10/2/1, 1900: 14/3/2, 1950: 15/5/3, 2050: 11/9/5, 2150: 15/15/14. Counted as carrying from 930 and 2197.
- Planned and dropped, on evidence: using the body's place instead of the balance point when calm (outside the sole 5.9 cm against .8, middle, below .1 m/s); a remembered offset per foot (no difference anywhere).
  A first version also doubted feet that already stood: S13 quiet standing went 46 -> 27% left. Hence the history. The acceleration in use lags 50 ms; left as it is.
- SUBJECT 19 TAPS (David asked). Sound as truth, 9 takes, 45 s each, 644 strikes. Regular node / landing before soles / soles + calm / with strikes: missed 10.1 / 10.2 / 15.1 / 10.4%; quick taps missed 14 / 16 / 24 / 16%;
  new contact within 60 ms 74 / 76 / 73 / 77%. Lost were 27 light taps with 73 kg on the other foot: no balance needs them. But the foot was stopped by the floor (sharpness 35-62; S6's hovering foot .03-.12):
  a striking foot now gets at least the push that stopped it (speed lost, foot and shank 5.7% of the body), at most what it had without soles. S6 t11 unchanged by it; S10 landings now 0-10 ms late (had been up to 80).
- Final checks: marks touching 13 -> 3%, landing 31 -> 25, lifting 35 -> 34, carrying 49 -> 49. S6 t9 ankle 36 -> 37 Nm, S18 38 -> 42. S13 jumps the same, two light brushes 24 -> 15 and 28 -> 16 kg. S15 t14 knee swing 5.0 -> 5.7.
- Scripts: `contact_labels/work/touching` (taprun.py, tapscore.py, tapwhy.py, calm.py, s6f.py, hlog15.py). S19 takes were renamed to Subject19_*; the saved results in work/tap100 keep the old names (tapscore.py maps them).

12-31, David's question: does a wrong tracker place make the height depend on orientation? Height of the lowest skin by
pelvis orientation, slow moments (`touch_check/orient.py`, `ofit.py`). It does depend on it, up to 9 cm within a session (S2: upright
5, upside down 7.5, face up -1, side -2), but ONE fixed place error per session does not explain it on takes left out
(S2 take 3 is in two files, so its test is weak; S5, S6, S15 no gain). S15 trunk on the floor: takes 2, 4, 8 within about 1 cm
in every orientation (place and body thickness right); takes 10, 11 float 6-12 cm in ALL orientations, and a place
fitted on the other late takes does not carry over. Not tested: a tracker turning round the thigh during a take.
"Face up / down" includes bending over with the feet on the floor. A calibration at the start of a session (stand, lie
face up, face down, each side, 5 s each) would measure it directly.

Checked on 12 stretches (`contact_labels/work/touch_check`: runreg.sh replays, cmpreg.py compares):
- switch off: identical to before (0 Nm, 0 kg).
- 7 ordinary stretches (jumps, kicks, drumming, steps, swords, skirt dance): total and foot load within 1%, no height
  change, points drawn 11-15 -> 4. Torque peaks up 1-5%: the stance foot has what used to leak to knees and hips.
- capoeira: hands keep their load, peaks up 6-8% for the same reason.
- bridges: 75.4 -> 74.4 kg, hands 46 -> 56, feet 28 -> 18.
- take 10: seat 30 -> 0 kg in the plank, hands 20 -> 41 at 41 s; pelvis -11 -> +35 cm in the chest stand.
Open: at the start of the plank the hands are captured 14-25 cm above the floor and still get too little, so the
imbalance at the pelvis rises there (peak 370 -> 460 Nm); knees get up to 29 kg. That is a pose error.

### 2027-01-02 — "Must carry" (trial `work/scan/must.py`, makes `land_must.py`; BUILT, `must_carry`), and the node made faster

- SPEED, ms per frame of process_frame (`work/scan/ms.py`; `stages` splits it, `plain` is smpl_torque): smpl_torque 2.6; landing node before 9-11 (plank, floor work), with must carry 11; now
  3.1-3.4, 99% under 4.0, worst 4.1. Compiled with numba: the sharing of the load (`shared_out`, `on_soles`), `not_held`, `reach`, the contact circles (`skin_below`).
  scipy's nnls is gone: `least_squares` (block principal pivoting, .013 against .3 ms) never gave up in 45000 problems, so no fallback is needed.
- SAME ANSWERS: 17231 frames of 71 stretches, torques within 3e-8 Nm of the trial, and with must_carry off of the version before (`work/scan/eq.py`; it must load each copy
  separately: the first try compared one with itself and read zero).
- First run after a change of the file compiles for some seconds. Constants used in compiled code cannot be changed with --set on the node itself, only with --code.

- The hands fix and the fallback solver are BUILT: on = the trial exactly over 71 cases, off = the node before exactly. A restart of the shared body now forgets what touched.
  Left open: a hand hanging in the air has `may` .055 (the evidence model's resting level), so it pushes a little: torque change .2 Nm in the middle, 6.7 at most over 64 pieces.
- A rule "not if the body is well below it" for hands was tried and TAKEN OUT: David: relative heights of parts far apart in the skeleton are unreliable. Height may be used for what MAY
  carry, not against what MUST carry.
- MUST: do the feet, and what is already seen to carry, explain how the body moves? Asked of the measured path of the centre of mass alone (fit over the last .35 s), because the
  model's own acceleration already supposes the feet. Distance of that balance point from the hull of the soles and those parts, against STRAY, CALM. Then another part may push and carry
  with that chance; its height (RAISED) only makes it likelier than others. The load is worked out with and without, and mixed.
  Look backs of .15, .25, .5 s must agree; as far as they do not, that is added to the error. WITHOUT THAT 7% of calm feet-only time had a tenth of the weight on a knee in the air, and
  neither the case set nor the detectors showed it: check with `air2.py`. With it 1% in the 90 pieces it was found on, .3% in 90 others.
- S7 low plank (hands read 30 cm up) 45 -> 10 cm, 361 -> 105 Nm; S18 knee 29 -> 3 cm, 238 -> 75 Nm. All else within .05, marks and taps the same. Load away from balance 50 -> 42 s
  (mostly the S18 piece) and, on pieces not looked at, 43 -> 37 s.
- Not helped: hands that slide (S14 2739, S3 24398), squats, quiet-standing flicker.
- Tried and left out: what may carry pushes only if the feet alone do not explain it (floor work 5-10% more torque, `must_asked.py`).

### 2027-01-02 — Case set, sweep of all takes for impossible loads, and the floor pushing on hands (BUILT, `hands_push`)

- David asked: redundant mechanisms? keep the difficult examples as tests; scan for more situations like the unsupported slides.
- CASE SET: `tests/torque/run_landing_cases.py`, `landing_cases.json`, `landing_taps.json` (Subject 19's strikes, heard; the scorer gives the same 10.5% missed as tapscore4.py).
  Every moment behind a change of this node, with what must hold there and why; "open" = known not right yet. `--set x=False` switches a part off, `--code FILE` runs a changed copy
  (without numba's cache, so the trap cannot happen), `--taps`. About two minutes.
- SWEEP (`work/scan`: scanrun.py saves, look.py finds, draw.py draws): 636 random pieces of 15 s out of 1969, 204 takes, 21 subjects, 155 min. Loads against the movement with hindsight.
  Held but nothing carries 5.2 s; falling but carried .4 s; push off by over .6 body weights for .1 s: 21 s; LOAD OVER 25 cm FROM THE BALANCE POINT FOR .3 s: 248 s.
  "Foot carries while rising" (56 s) is push-off, no fault. S16 is carried by the wheelchair, which the node cannot know.
- CAUSE of the last one: in contact_shared_body a foot that is believed to carry pushes the body straight away from itself (the stories know no hands). In a plank held still (S2 t1
  f3015-4375) that is a false sideways acceleration of 7 m/s2, and the balance point made with it falls back onto the feet, so balance can never ask for the hands. Hand low
  and seat up: balance point moved by over 15 cm 31-38% of the time; hands up: 3%.
- TRIAL: the model already lets the floor push anywhere between two feet. The same between a foot and any other part, as far as this node already lets that part carry (`may`, last frame).
  No new number. S2 plank 33 -> 8 cm, typical highest torque 254 -> 102 Nm; S15 t2 folded 29 -> 5 cm, 214 -> 37; S15 t10 plank 31 -> 7 cm, 254 -> 80. Judged on 180 swept
  pieces: hand low, middle 17.4 -> 5.1 cm (strongest 90), 8.6 -> 3.3 (hands low 40); torque 2.16 -> 1.09 N m/kg; random pieces unchanged. Marks within .2, taps 10.5 -> 10.5%, standing the same.
  "Weight jumps between still feet" went up only because those feet now hold under 10%: weight moved between parts per second is the same.
- SOLVER: scipy's nnls gave up ("Maximum number of iterations") in 3 of 636 pieces, one frame each; alone the same pieces run through, so it hangs on rounding. Replaced, see above.
- David's TURNING test as a referee: on one-foot standing (60 pieces) adding the body's turning to the balance point does not bring it closer to the sole (7.7 -> 8.3 cm at 130 ms, 5.6 -> 5.7 at
  330); the leftover goes the opposite way (factor -1.06, correlation .27). Likely shaking of the whole body about the planted foot, which enters both. So not to be trusted as a general referee yet.
- SWITCHED OFF ONE AT A TIME, on top of the trial, over the case set (`work/scan/ablrep.py`, `ablrep2.py`). Nothing is fully redundant. What each is still for:
  check_touch: most of it. real_shoulders: S15 bridge feet .57 -> .44. trust_heights: S15 bridge .57 -> .29 (the planks no longer need it). trunk_contacts: S15 chest stands only.
  foot_ends: S13 heel .01 -> .36, marks touching +11.7. foot_width: S6 hover .04 -> .27, touching +7.3. calm_balance: S6 hover .04 -> .09, touching +2.3. middle_split: S24 t5 weight moved
  1.2 -> 3.5 per s, touching +2.0. Strikes (LEG): taps missed 10.5 -> 15.2%. sliding, its stealing (OUT) and its level test (LEVEL): each breaks its own case. spot_calibration: 19 -> 304 Nm.
  WEAKEST: rebound: S23 raised foot .117 -> .077 (take 4), .147 -> .135 (take 1), taps .2% the other way. SPARE, TEACH: small.
  Overlap in the code, not in effect: "is this foot required?" is worked out three ways (`needed`, the least share in `_on_soles`, `_outside`). Worth making one.
- The trial in its last form is `work/scan/land_h2.py` (made by hands.py: also the fallback solver, same answers to 2e-14). The case numbers were saved again once this and "must carry" were built.
- Other leads: knee on the floor with no evidence of touch (S18 mime_stag 44186); hands that slide under weight (S14 t2 2739, S3 t2 24398): a moving hand may not carry; fast deep squats where the
  leg spring gives 1.7 for .8 needed, then 0 for .6 (S7 jathiswaram 16155); quiet standing with narrow feet, weight back and forth (S23 temp 1000-1335).

### 2027-01-01 — A suit calibration starts `smpl_torque_landing` afresh (`spot_calibration`; awaiting David's eye)

- David, S24 take 5: after the calibration near f1750 the load sat on the left foot with the balance point in the middle. Cause: at f1727
  all joints snap by up to 19 deg in one frame. Read as movement: 2 frames "in the air", load 1.8 then .09 body, torque 289 Nm, and both
  feet lost their `_carried`. Standing still with the feet 18 cm apart neither could show it again (right 21% of the load, balance point 44%).
- A rule for two feet landing together was considered and dropped (David: do not add rules; the calibration invalidates all history).
- **Detection:** a calibration sets every joint but the root to identity (raw data: within .04-.21 deg on that frame, 8 checked). After
  conversion that is a fixed pose (arm turns). Within 1 deg of it, and more than 3 deg off the frame before = calibration. 147 takes,
  5.2 hours: 28 found, none false; takes without one never come nearer than 10 deg. Read from the raw pose, before smoothing.
- **Then:** everything remembered is dropped, slow shared-body corrections included; body, settings and noise count stay. The frame is
  given twice, because a first frame has no load yet.
- 7 calibrated takes: load .98-1.03 through it, torque at the snap 11-15 Nm (was 49-312), no extra delay worth noting (at most 17 ms).
  Takes without a calibration are bit-identical (3 checked). Tests: tests/torque/test_landing_calibration.py.
- Real jumps do not get stuck that way: 86 landings (S12, S13, S14), neither foot trusted for at most .1 s.
- Left over: S24 take 5 right foot 35% against 45%. That is the sharing by need (SOLES), which exaggerates a small lean on a narrow stance.
- Not in `smpl_torque`, whose load and torque also jump at a calibration.

### 2027-01-01 — Fast full-weight slides had no contact at all (built as `sliding` in smpl_torque_landing; trial `Xabc` in `work/stomps/variants.py`)

- David: S19 acapella 8, slides from f1536 and f1798: contact completely missed, and then nothing holds the body up. True: f1561-1580 (left foot, 1.3-3.9 m/s) and
  f1808-1838 (right foot, 2-4 m/s, 300 ms) had no weight on anything. An earlier search for slides asked the foot to go at the body's speed and missed these.
- Support asked by the movement (1 + upward acceleration of the centre of mass / g, 210 ms, hindsight; held.py): about .1-.3 at the start of each slide (light,
  after a push-off), .5-1.1 later. Given: 0. Frames where the movement asks over 50% and under 10% is given, per 12 s: S19 4-55, S24 55, S14 38, S13 21,
  S12 7; none in S15, S17, S21, S22, S23. The opposite (given over 50%, asked under 10%): 0-3.
- Why: (1) the story "something else holds the body" gave feet nothing, though a sliding foot is such a thing (standing feet are held still in the
  model); (2) from "nothing" to "something else" had a chance of 1e-5 per frame.
- Trial: (a) in that story a low foot may carry like any other part; (b) that chance is the one from "nothing" to "both feet" (.021); (c) the foot has to be at the floor
  (LOWEST, 4 cm), not only lowest: without it a foot 32 cm up in a leap got 80% (S24 f8004).
- Slides now .3-1.1 (first) and .5-1.7 (second, asked .5-1.1: too much for some frames). Held-but-not-carried frames in 8 fast passages 292 -> 150. No false ones added.
- Marks within .3, S6, standing, bridges, S17, S22, S23 take 1 unchanged, top torques the same, S19 taps missed 10.5 -> 10.5%. S14 t3 load .945 -> .980.
- Built = trial exactly (27 marks/S6 + jumps and 4 fast passages); `sliding = False` = the version before exactly. Test: test_a_foot_carries_while_it_slides_but_not_in_the_air.
- Trap: loading smpl_torque_landing.py under another module name writes that name into numba's cache in the repo's __pycache__, and the real node then fails to
  import (ModuleNotFoundError). Comparison scripts must load a copy with cache=False.
- Why 1.7 body weights at f1832 (work/stomps/why17.py): not the tracker and mostly not noise. LandingPush's leg spring is driven by the sinking of the body (.9 m/s),
  but the foot slides out from under it and the leg shortens by only .2 m/s. Spring off: 1.09 there. Driving it by the real shortening is the candidate; not built.
  f1830-1835 means: asked .92; now 1.63; path smoothed (hindsight) 1.47; real shortening 1.29; both 1.13; no spring .84-1.02. First slide: real shortening does not
  help (mean miss .29 -> .36), so its overshoot at the end has another cause. Landings not tested with it.
- David: the spring should depend on the angle of the push; a slide steals momentum from it. Trial (`Yd..` in work/stomps/variants.py, lean.py; `Ydefg` BUILT, part of `sliding`): the leg
  pushes along the line foot-centre of mass: sinking counts by cos^2 of the slant, minus cos*sin times the speed at which the foot runs out from under the body.
  f1830-1835, needed .92: now 1.60; slant only 1.52; with the stealing 1.19, miss .68 -> .28. Stealing for planted feet too weakens push-offs and landings (S13 landings
  1.58 -> 1.46, needed 1.84), slant for all feet is mixed (S12, S14, S15 t3, S21 closer; S13 landings 1.50), so both only in the sliding story (`Ydefg`): marks, S6,
  standing, bridges, taps unchanged, S13 landings 1.59. First slide's end still overshoots (1.60). It looks like a real push of
  about 2 at f1580, 70 ms window, shown 30-40 ms late. Worse: S14 t3 f3032-3063 (a foot reads 12 cm under the floor there). Built = trial exactly, off = before exactly.
- David: S24 afro house, jump at f7518-7533: the right foot swings past close to the floor and got up to .36 in free fall. Caused by `sliding` (0 without it): "something
  else" accepts nearly any motion, is entered easily now, and the body's path stops falling for 50 ms at f7526 (limbs or tracker). The body alone does not settle it: no drift
  to body weight, easier leaving, looser free fall (Zi, Zr, Zh) each leave .21-.29 and cost the slides. What does: a foot pinned to the floor runs along it. Vertical speed of the
  foot's middle: slides .3 m/s or less, this swing -.9 to +.8. Trials in variants.py: Zv50 (a factor by it, 50 ms memory) .09, but S14 landing f2758 1.36 -> .91;
  Zw50 (the same, except as far as the body shows a push) .17 and 1.26: BUILT 2027-01-02, part of `sliding` (`_passing`).
- Is that 50 ms missing limb physics (David)? No (air.py-air6.py). Centre of mass, no smoothing: f7519-7525 .97 g, f7525-7531 .49, f7531-7537 1.81, whole flight 1.09: free
  fall, with the reading 5-7 mm off in the middle (5 mm over 100 ms looks like .4 g). Faster than gravity afterwards, so no real support. It is in trans_raw: the tracker alone
  bends the same. Limb masses +-20%, a tracker/suit offset of up to 60 ms, the 8 Hz low-pass and the 50 ms average do not explain it (without low-pass it is worse).
  Likely the tracker moving on the body (strap, soft tissue, ~10 Hz); a real change of body shape the suit misses is not excluded. Over 9 clear flights no common shape.
- David: a foot dragging under load would also turn the body. True, and independent of the tracker (turning about the centre of mass comes from the suit alone; spin.py). With
  hindsight, friction .4: second slide f1820-1832 the turning shows .24-.93 of body weight (given .40-1.29), first slide f1568-1578 .32-.65; the jump f7526-7530 -.12 to -.33,
  so no load. Limit: noise in the air is about .09-.13 m x body weight, and .36 on that foot would make .1.
  Live (30-40 ms late; Zt/Zu/Zq/Zp in variants.py): turning alone, every foot assumed to drag: jump .05-.10, but S14 landing 1.36 -> .51-.74 and slides weaker. Friction left
  open for feet that stick (right physics): landing .89-1.11, jump back to .30-.35. With the level-foot clue (Zu50_5): .09 and .97, about the same as Zv50. So: a good referee
  with hindsight, too weak live, NOT built. Zw50 loses least.
- 2027-01-02, Zw50 built (David's yes). Built = trial exactly (48 passages), `sliding = False` = before exactly (7). Slides unchanged (.75, .72). Not in the trial: a foot that
  moves over 20 cm in one frame (tracker jump) counts as not moving. Test: test_a_foot_that_swings_past_the_floor_does_not_carry. Left in that jump: up to .17 on the right foot.
  The left foot still takes weight from ~f7536, real impact ~f7540.
- Left: S19 acapella 8 f2400-3800 hardly better (46 -> 44): lowest foot reads 5 cm up there (the take is called a bit misaligned).

### 2027-01-01 — It reverses AND balance does not need it (David; built: `rebound` in `smpl_torque_landing`; awaiting David's eye)

- David: a stomp that reverses should also show as a contact that is not required, the weight being on the other leg. True: at a kathak reversal the balance
  point is 4.5 cm from the middle of the other foot (on its sole, this foot needed for 0%, median); at landings it goes on from 9 to 16 cm. The centre of
  mass alone does not tell (11 cm in both). In S19 and S24 most fast reversals are needed (about 60%): hops and running steps, which really carry.
- Trial: a stop is discounted by (chance that the foot is rising) x (1 - least share balance needs from it). Replaces "something else is believed to hold the body".
- S23 belief 60 ms after a reversal 83 -> 61% (staysheld 57), 100 ms 58 -> 23; weight at 100 ms 24 -> 15%. S22 88 -> 47. S24 73 -> 69, S19 93 -> 90, S12 90 -> 86. Landings 100.
- S14 t3 f2778 peak 452 -> 554 Nm (staysheld 1016), take peak as before. S13 jumps load .935 -> .930. Marks lifting 33.1 -> 32.4, the rest within .1;
  S6, standing, slides, bridges the same; S19 taps missed 10.0 -> 10.5%.
- Built as tested: 40 passages and the stomps bit-identical to the trial, `rebound = False` bit-identical to before (31 passages). contact_shared_body.py untouched.
- It discounts the stop as LANDING EVIDENCE only, and so did `staysheld` (the entry below reads as if leg shaking were included). With the leg shaking
  discounted too (`unneededsh`): belief at 60 ms 61 -> 50%, S14 landing 554 -> 476 Nm, marks and jumps the same. Not built; taps, slides and standing not run.
- What is left: the live balance point lags. With hindsight it jumps to about 10 cm at the strike and is back at 5 by 60 ms; live it still reads 9 there.
  Not circular: the stories "other foot only" and "both" differ by 1 cm.
- Correction: of the lifts of 1.5-2.5 cm that "never release", balance needs the foot for over 10% all along in 71%. They are mostly not errors by this measure.

### 2027-01-01 — A strike that bounces off is no landing (trial outside the code, `work/stomps/bounce.py`; nothing built)

- David: many of the stomps are glancing blows with a clear reversal; foot height is not the clue; and full-weight slides (S19) move but never reverse.
- From the motion alone: a foot under weight, still or sliding, moves evenly (median acceleration about 1, slides 1.5-5 m/s2); strikes 16. Foot SPEED does
  not tell them apart (slides are as fast). In fast jumps acceleration tells little, the rebound more.
- Cause: a sharp stop counts as landing evidence, and as leg shaking that excuses movement, for 80 ms. Without stops: belief down 60 ms after a reversal
  83 -> 16% in S23 (but real landings are then seen later: 84% at 20 ms).
- Trial (`staysheld`): the stop's say fades with the chance that the foot (slower of heel and ball) is not rising, against the vertical leg error already in
  the model (legv .05 m/s), and only as far as something else is believed to hold the body. No new number. Past frames only.
- Belief down 60 ms after a reversal, now -> trial: S23 83 -> 57% (48 reversals), S22 88 -> 47 (9), S24 73 -> 65 (84), S19 93 -> 88 (68), S12 90 -> 81 (21). Landings 100 -> 100.
  Weight 100 ms after, S23: 24 -> 13%. Release after lifts over 3 cm: 120 -> 100 ms.
- NOT fixed: lifts of 1.5-2.5 cm still never release in 80% (was 88); even with no stops at all 71%.
- Unchanged: marks (touching 12.0 -> 12.1, landing 25.6 -> 25.6, lifting 33.1 -> 31.2, carrying 50), S6 t11, slides, calm standing, bridges, S19 taps missed 10.0 -> 10.5%.
- Worse: S14 t3 near f2778, a jump landing: peak 325 -> 1016 Nm there. The left foot lands but reads 4 cm of rise while the pelvis sinks (capture error), and the
  right foot, 17 cm up, was already wrongly believed to carry; the trial leaves it there 80 ms longer. S13 jumps: load .935 -> .927 (without "something else holds": .906).

### 2027-01-01 — Subject 23 (kathak): weight stays on a foot between stomps (diagnosis only, nothing changed)

- S23 takes 1-4, 9 s of stomping each, 61 lifts over 3 cm with the other foot down. Weight falls under 5% 120 ms (median; 90%: 210) after the
  foot leaves (1 cm); it is then 3.5 cm up. Lifts of 1.5-2.5 cm: 88% never get under 5% (lowest: 17% of body weight, median); 2.5-4 cm: 19%; higher: none.
- Not the sharing: middle_split, calm_balance, foot_width, foot_ends off = same belief, same delay (100-130 ms); plain smpl_torque 130 ms. The belief
  "both feet down" (contact_shared_body) lasts: half only after 100 ms.
- Switched off or changed one at a time, none explains it: leg error from shank turning, leg error size, body push, landing hold-off (stay), ankle
  kicks, switching rate, sideways-only foot speed (upward speed added: 110 ms). The learned movement evidence tracks the delay best (rank
  correlation .72): on slow small lifts (upward .19 m/s) it still says planted. Without it: worse (150 ms).
- Foot against foot height hardly counts (lamh .2, width 3.5 cm + 5% of the stance), though in takes 1-3 standing feet read within about 1 cm of each other.
  Counting it 10 times more, 7 mm wide, movement evidence at a third, upward speed in: 85 ms, weight at 2.5-5 cm 16 -> 9%, lifts of 1.5-2.5 cm never
  released 88 -> 67%. NOT checked against the marks or other performers. S23 take 4 reads the standing feet 5 cm apart (few still frames).
- Trap: a worker pool that is reused carries changed settings from one variant into the next; st.py now starts a new process per run.
- Arm movements asked for after the calibration (forearms forward, reaches across, hands together, hands on hips) follow 14 calibrations of S23
  and S24: frames and first readings in `contact_labels/work/stomps/arm_sequences.txt` (seq.py). S23 left forearm points 22-37 deg outward when
  asked forward (5 of 7), right 2-17 inward; S24 left about straight, right 4-18 inward.

### 2027-01-01 — Two feet that carry share by the balance point (`middle_split` in `smpl_torque_landing`; awaiting David's eye)

- Sharing by need (SOLES) exaggerated a lean: each foot's least load lets the pressure run to the edge of its sole, so a lean counts
  stance / (stance - sole width): 1.4 times at 30 cm, 2 at 18. Right for a foot that may only be touching, wrong for two that carry.
- Now: both shown to carry (`_carried`, item 7) -> the split follows the balance point between the middles of the soles; not shown -> by
  need as before; mixed by that belief. No new threshold. Off = bit-identical to before (3 takes).
- Calm on two feet, right foot, before / now / balance point: S24 t5 38 / 46 / 46%, S24 t4 47 / 49 / 50, S23 t1 34 / 43 / 42, S13 t8 27 / 34 / 33.
  Share changes per frame in S24 t5 1.28 -> .45%.
- Marks (36 clips): touching 12.0 -> 12.0, landing 24.8 -> 25.6, lifting 33.9 -> 33.1, carrying 50 -> 50. S6 t11 hovering foot within 1 kg,
  loaded foot +3 kg. S19 taps missed 10.0 -> 10.0%. Jumps, kicks, flamenco, capoeira: torques within 2 Nm typical.
- Hands on the floor: pressure against the balance point .1-.5 cm worse along the feet (S15 t3, t10, t14). Taking the hands' part out first was
  tried and dropped: in two S2 clips with hands down it gave touching feet 53 and 22% (was 8 and 1).
- To watch: S13 t8 standing, typical leg torque up 16-24% (hip 36 -> 44 Nm).
- The saved set in work/touch_check/reg was made 12-31 09:32, before later changes of that day; compare with the version just before instead.
- Scripts: `contact_labels/work/split` (ex.py runs, rep.py and rep2.py report).

### 2026-12-30 — Landing push: the floor load rises at the landing (separate test node, awaiting David's eye)

David: too little contact weight on the fast jumps of Subject 13 take 13. True: on hops under .7 s the feet got 71% of the load the movement calls for while on the floor, and .58 of body weight was left in the air. The average over whole hops is right (.99), so the load is LATE, not missing: 50 ms mean of the position, then a 60 ms curve.

- **Settings alone (S13 take 13, patch full_speed_muscle_visualization + shared_body, belt), fast hops, on the floor / peak / in the air:** as is .71 / .84 / .58; line_fit 80 ms .78 / .94 / .44; average 20 ms .77 / .90 / .48; steady .61 / .78 / .60. adaptive_frontend and carry_speed make no difference.
- **`smpl_torque_landing` (`smpl_torque_landing.py`, node in `_nodes.py`):** a Kalman model of the height of shared_body's corrected body, unaveraged. In the air the push dies away in 20 ms and the body falls freely; on the floor the push changes by -200/s2 x speed (legs as a spring), drifts back to body weight in .15 s, and the measured height corrects it (4 mm). Blended by 1 - belief in 'none'. It replaces the 60 ms curve, the caution after impacts, the filling in and the load smoothing. Sharing between the feet unchanged. smpl_torque, contact_support.py and contact_shared_body.py unchanged. 2 us a frame.
- **Offline (need220, push221, sweep222, held223), 21 takes; tuned on 8, judged on 13. True push = 1 + acceleration/g of the same height, with hindsight.** Held-back suit takes, node / new: error .35 / .25 body weights, late 50 / 30 ms, in the air .42 / .27, calm ripple .034 / .036; held-back optical: error .63 / .29, in the air .32 / .03. Peaks a little lower (suit .91 either way on the held-back takes, .94 / .86 on the tuning ones). These are with CHANGE 4; 5 was built in, between 4 and 6 (peak .97, ripple .045).
- **Whole pipeline, S13 take 13, fast hops (6) / slower (9):** on the floor .86 / .86, peak .86 / .86, 30 ms late, in the air .19 / .33. Leg torque: highest 435 -> 321 Nm, frame-to-frame change 5.97 -> 6.34.
- Limits: the tracker on the back bounces a little (height falls faster than free fall at times), so true peaks are approximate. A tracker jump while standing gives a false push as today (9 cm: 0 to 4 x weight, .16 s). torque_method 'steady' has its own push and overrides this one.
- **Trap:** contact_mass has 30 entries, toes and heels are 24-29. Cutting at 24 made the load look like half.
- Same day: adaptive_frontend blended rotations across the 180-degree number jump (S13 take 8, 16 torque surges up to 4500 Nm); repaired in smpl_processor.process_frame.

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
