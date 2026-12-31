# smpl_utilities

Pipeline for cleaning Shadow mocap takes and converting them to AMASS-style
SMPL `.npz` files for downstream use (`smpl_torque`, AMASS-format consumers,
etc.).

## Standard conversion (start here)

`convert_shadow_takes.py` turns a session of recorded takes into SMPL takes in one step:

```
python convert_shadow_takes.py SESSION_FOLDER            # writes SESSION_FOLDER/smpl/<take>_smpl.npz and a report
python convert_shadow_takes.py SESSION_FOLDER --check    # the report only
```

It takes the `*betas*.npy` beside the takes (or `--betas`), with its gender and mass. It reads the 20-joint files with a
back tracker (`trans_raw`/`trans_ori`, or the earlier `trans`/`tracker_ori`) and the older 37-joint files with `positions`
(their root is kept as recorded; only the floor is set). A new recorded layout needs a change in `read_take` only.

Always done: joints with the T-pose differences; tracker spikes and repeats bridged, 8 Hz zero-phase low-pass; tracker
world turned to the suit's; tracker moved from the back to the pelvis; floor at z = 0. Joint angles are not touched.

- **The turn comes from planted feet**, not from the file's live turn and not from `trans_ori`. In December 2026 the feet
  gave about -63 in every session in the old space and about -89 in the new one, whatever the live patch had used (-68 to
  -88). Assuming the tracker sits square on the back is up to 110 deg wrong (Subjects 12, 13, 15), so `trans_ori` is only
  used to report the tracker moving on the back. Each take's value is blended with the room's by how sure it is; feet
  that disagree wildly (wheelchair) leave the room's value. A new room needs a line in `ROOMS`.
- **Reported, not corrected:** tracker gaps, tracker jumps that do not come back, tracker turning on the back, feet off
  the floor level for long, knees off their hinge. Leave those stretches out. They are also in the file (`_` fields).

- **Where the tracker was strapped.** By default its place on the back is fitted in each take from planted feet. That is
  enough for performers who stay upright. When they go upside down an error in its height counts double (Subject 14: hands
  12-25 cm under the floor), and it may not be on the back at all (Subject 15, contortion: on the left thigh). The report
  says which segment the tracker turns with, and how far the lowest point of the body is from the floor when the trunk is
  upright, level and upside down. If those look wrong, run `find_tracker_mount.py SESSION_FOLDER` and put its answer in the
  recipe: `{"all": {"tracker_on": "left_thigh", "tracker_at": [18, -28, -3], "floor": "body"}}`. `"floor": "body"` sets the
  floor by whatever the body rests on, for sessions with much floor work. A tracker that never moved is refused.

Optional, off unless asked for, with `--fix` or per take in a `--recipe` JSON (see the script's header):

| To correct | Use |
|---|---|
| one sensor turned on its segment, or its heading, whole take or a stretch | `segment_offset segment=right_shin bone=12` |
| deep back-bends with the feet far off the floor: the arch is all in the hips, the spine straight | `shared_arch` (share=0.4 onset=35); measured on Subject 15 only |
| the same, and hands and feet of a bridge at different heights; takes with bridges only, high kicks can fool it | `planted_arch`, instead of `shared_arch`; measured on Subject 15 only |
| elbows hinging the wrong way (upper-arm roll) | `elbow_turn left=auto right=auto`, or degrees |
| arms hanging to one side | `arm_symmetry sym=a:b,c:d relax=e:f`, or `fit=saved.npz` and dials (`ARM_FIX_TUNING.md`) |
| a one-frame shift of the tracker's reference | recipe setting `"shifts": [45.24]` |
| turn, floor, low-pass by hand | `turn`, `floor`, `lowpass` |
| where the tracker was strapped | recipe settings `tracker_on`, `tracker_at` |

These run on the converted file, for the older takes with the tracker on the right thigh: `correct_thigh_offset_flexion.py`
(hip offset), `smooth_stomp_jolt.py`, `reconstruct_shadow_100hz.py` (60 Hz files), `repair_chest_orientation.py`.
Corrections that need video are in `SHADOW_CORRECTION_PROCESS.md`; its per-sensor results can be entered as `segment_offset`.

Test against known truth (AMASS takes rewritten as suit files): `../tests/shadow_takes/test_convert_shadow_takes.py`.

## How tall was the performer?

`height_from_video.py` measures it from the session video and the back tracker, to about 3 to 5 cm. It changes no takes.

```
python height_from_video.py SESSION_FOLDER --video FOLDER_OF_CLIPS          # clips named ...take3.mov, one per take
python height_from_video.py SESSION_FOLDER --pairs pairs.json               # any other naming, or one long video
```

A camera alone sees proportions, not size; the tracker's path is in metres. Where the camera stands still, that path is a
ruler for the picture. Camera, time offsets, room turn and one body size are solved together. The report and the joints
found go to `SESSION_FOLDER/height_from_video/`; a second run uses the joints again. Needs `~/Projects/GVHMR` (ViTPose).

- **Not from planted feet.** Making feet skate least in metres shrinks the body: 3 deg of suit error gave 20% too small on
  optical takes of known size. Turned round, the fit reads far too high on real takes (163 against 213 cm, Subject 20).
- **Trust** the overall height when single takes that travel over 1 m agree. Takes that stay in one place say little.
- **It gives one scale** for the body in the betas file; it does not correct proportions. "legs" reads 4 to 12% high in five
  of six subjects, which is mostly the joint finder's idea of a hip.
- Other people, and the skeleton projected on the wall, are sorted out by pose and then by where they stand.
- Leave out stilts and long skirts with `--skip`.

December 2026, assumed in the betas / measured (cm): Subject 13 165 / 158 +- 5, 14 180 / 175 +- 4, 15 167 / 168 +- 5,
17 165 / 165 +- 3, 18 175 / 177 +- 3, 20 162.5 / 162 +- 3.

Test against known truth: `../tests/shadow_takes/test_height_from_video.py`.

## The earlier step-by-step pipeline

```
Shadow .npz  (quats + positions, Y-up)
   │
   │  batch_add_betas_framerate.py        stamp betas / gender / mocap_framerate
   ▼
Shadow .npz  (now with metadata)
   │
   │  batch_shadow_to_smpl_aligned.py     Shadow → SMPL, with T-pose retarget
   ▼
SMPL .npz  (_smpl_poses_aligned.npz)
   │
   │  batch_correct_sensor_pos.py         fix Vive-tracker mount offset in trans
   ▼
SMPL .npz  (_<seg>fix.npz)
   │
   │  align_worlds.py                     IMU-world vs tracker-world yaw + offset
   ▼
   │  yaw_align_smpl.py                   residual yaw cleanup via foot-skate
   ▼
SMPL .npz  (fully aligned)
```

You can skip stages when not needed — e.g., for clean takes that already have
metadata, jump straight to `batch_shadow_to_smpl_aligned.py`.

## Three "alignment" problems (don't confuse them)

| # | Problem                                                  | Solved by                                          | Mechanism                                                            |
|---|----------------------------------------------------------|----------------------------------------------------|----------------------------------------------------------------------|
| 1 | Skeleton T-pose mismatch: Shadow rest ≠ SMPL rest        | `shadow_to_smpl_aligned.py`                        | Per-bone global-orientation retargeting                              |
| 2 | Sensor mount offset (Vive tracker not where solver thinks) | `correct_thigh_offset.py` / `batch_correct_sensor_pos.py` | Iterative planted-foot LS: `trans_err = R_segment @ delta + [0,0,c]` |
| 3 | World-frame yaw misalignment + back-surface offset       | `align_worlds.py`, `yaw_align_smpl.py`             | (a) walking-velocity correlation, (b) foot-skate minimization        |

Problems 1 and 3 sound similar but are different: (1) is a *skeletal*
rest-pose mismatch; (3) is a *world-frame* mismatch between the IMU's
orientation world and the 3D-tracker's translation world.

## Per-script reference

### Conversion (Shadow → SMPL)

**`shadow_to_smpl.py`** — basic converter.
- Input: Shadow `.npz` with `quats: (T,37,4)` local wxyz (Y-up) and
  `positions: (T,37,3)` (Y-up).
- Reindexes Shadow → bmolab-active → SMPL joint order.
- Root orientation and `trans`: Y-up → Z-up via −90° X rotation.
- Writes AMASS axis-angle `poses` + `trans`. **No skeleton retargeting** —
  assumes Shadow's rest matches SMPL's exactly (it doesn't, quite).
- Output suffix: `_smpl_poses.npz`.

**`shadow_to_smpl_aligned.py`** — preferred converter.
- Same conversion job as above, **plus** T-pose structural retargeting:
  per-frame Shadow-bone global orientations → deviation from Shadow rest →
  applied to SMPL rest → back-projected to SMPL local quats.
- Reads bone offsets from `../definition.xml`; loads SMPLH from `../smplh/`.
- Output suffix: `_smpl_poses_aligned.npz`.

**`batch_shadow_to_smpl_aligned.py`** — directory wrapper around the aligned
converter.
- Skip-tags for already-converted outputs, skip-if-output-exists with
  `--overwrite`, `--glob` filter, per-file try/except, end-of-run summary
  table.
- All CLI flags pass through; omitted flags fall back to per-file auto-
  detection (see "Auto-detection" below).

### Metadata stamping

**`batch_add_betas_framerate.py`** — add `betas`, `gender`, `mocap_framerate`
to existing `.npz` files (Shadow or SMPL). Output suffix `_beta.npz`. Idempotent
(skips files already ending in `_beta`). After this, the converters and the
sensor-correction can auto-pick up these values without CLI flags.

### Sensor-mount correction

**`correct_thigh_offset.py`** — corrects `trans` for an offset error in the
Vive-tracker mount.
- Model: `trans_recorded[t] = trans_true[t] + R_segment_world[t] @ delta` plus
  a constant floor offset `c`.
- Algorithm: SMPL FK → inlier mask → iterate { pick "planted" foot frames →
  ridge-regularized LS refit with MAD outlier trim } → pick `c` from bottom-
  quantile of corrected lower-foot z → Savitzky-Golay smooth the per-frame
  shift → apply to all frames.
- Knobs: `--segment pelvis|lhip|rhip|auto[:cands]`, `--full` (9-coef model
  for axial strap slip), `--fit-range LO:HI`, `--smooth`.
- Output suffix: `_<seg>fix.npz` / `_<seg>fullfix.npz`.

**`batch_correct_sensor_pos.py`** — directory wrapper. Each file fit
independently (strap pose may drift between takes). Same knobs as the
single-file script, plus `--glob` and `--overwrite`.

### World alignment

**`align_worlds.py`** — solves two calibrations from a converted SMPL file:
1. **Yaw alignment** between the quaternion world (IMU-derived rotations)
   and the translation world (3D tracker). Infers the yaw offset by
   correlating pelvis-forward direction with ground-plane velocity over
   walking segments.
2. **Sensor-to-root offset** for the back-mounted tracker: applies a
   configurable local-frame offset rotated by pelvis orientation per frame.

**`yaw_align_smpl.py`** — *residual* yaw cleanup, post-everything.
- Runs `SMPLProcessor` (the `smpl_torque` pipeline) to get per-frame contact
  pressure + world joint positions.
- 2-D Procrustes solve over planted-foot frames to find the yaw of `trans`
  (poses untouched) that minimizes foot skating.
- Iterates because the closed-form solve recovers only ~90% per pass
  (non-linear filter interactions inside the processor that don't commute
  exactly with rotation).
- Use when you have residual heading drift after `align_worlds.py`, or when
  you don't have a clean walking segment for the velocity-correlation method.

### Other

**`prepare_amass_data.py`** — MPG's reference AMASS data-prep code
(third-party, license header in the file).

## Auto-detection of fps / gender / betas

Both `shadow_to_smpl.py` and `shadow_to_smpl_aligned.py` (and the batch
wrapper) auto-pick up `mocap_framerate`, `gender`, and `betas` from the input
`.npz` when the corresponding CLI flag is omitted. Precedence:

1. Explicit CLI flag → wins (applies to every file in batch mode).
2. File's own field, if present.
3. Hard fallback: 100 fps, `neutral`, zeros.

Companion: `batch_add_betas_framerate.py` stamps these values once; the
converters pick them up automatically afterward.

## Filename suffix conventions

| Suffix                                  | Produced by                          |
|-----------------------------------------|--------------------------------------|
| `_beta.npz`                             | `batch_add_betas_framerate.py`       |
| `_smpl_poses.npz`                       | `shadow_to_smpl.py`                  |
| `_smpl_poses_aligned.npz`               | `shadow_to_smpl_aligned.py`          |
| `_pelvisfix.npz` / `_lhipfix.npz` / …   | `correct_thigh_offset.py` (rigid)    |
| `_<seg>fullfix.npz`                     | `correct_thigh_offset.py --full`     |
| `_corrected.npz`                        | reserved tag for external tools      |

## External resources expected one level up

- `../definition.xml` — Shadow skeleton definition (bone offsets).
- `../smplh/SMPLH_MALE.pkl`, `../smplh/SMPLH_FEMALE.pkl` — SMPLH model files.

The aligned converter's `load_shadow_offsets` and `load_smpl_offsets` look
in both `./` and `../`, so the scripts work whether or not the resources are
co-located.

## Conda environment

Run everything inside `dpg_system_2025`. The aligned converter pulls in
`torch`, `smplx`, and `dpg_system.body_defs` (for the joint-name maps).
