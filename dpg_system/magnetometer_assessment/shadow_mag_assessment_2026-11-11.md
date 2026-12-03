# Shadow IMU Magnetometer Assessment — 2026-11-11 (suit 3)

Full sweep of suit 3's 17 physical IMU sensors in the new studio, using the
`shadow_sensor` + `mag_offset` nodes (`triple_magnetization_checker.json`).
Sweeps at waist height or above (per the 2026-08-13 floor-gradient finding).
Compared against the 2026-06-18 verification re-sweep (old studio).

**Status: COMPLETE — 17/17 clean. No recalibration needed.**

## Executive summary

- **Every sensor clean:** offsets 0.16–2.43% of field (mean 0.75%), residuals
  0.33–1.07%.
- **The June recalibrations are holding after five months.** All five sensors
  recalibrated on 06-17 remain recentered: right ankle 0.34% (was 17.9%), left
  shoulderblade base 0.52% (was 16.2%), base of skull 0.72% (was 10.1%), chest
  0.47% (was 4.69%), left hip 0.29% (was 3.18%).
- **No drift.** Mean |change| vs 06-18 = 0.32 pt (June's session-to-session noise
  was mean 0.57 / σ 0.73). The largest rise is +0.57 pt (right knee).
- **Stable intrinsic offsets reproduce component-wise** — left knee, right hip,
  pelvis anchor and left shoulder all land within ~0.1 µT of their 06-18 centers
  in every axis. Those offsets belong to the sensors and were already accounted for.
- **Two large improvements:** right elbow 1.35→0.22% and right shoulderblade base
  1.75→0.50%. Either partial recalibration after 06-18 (unconfirmed) or the
  06-18 readings ran high.

## Watch item

- **Right knee 2.43%** (06-18: 1.86%) — highest on suit 3, under the 3% line.
  Same offset direction as June (z unchanged at −0.78; x, y each grew ~0.25 µT).
  +0.57 pt is within noise but could be the start of slow drift (cf. suit-2 left
  hip 2.09→4.46% in June). Re-check next sweep; recalibrate if it crosses 3%.

## Field magnitude (radius)

Radii 49.7–51.5 µT (mean 50.6), vs ~52.7 µT in the 2026-08-13 survey spot and
52.4–54.2 in the old studio. Fits stayed tight throughout, so the variation comes
from where each sensor was swept or from the sensors themselves, not from a
gradient across the sweep. The radius went up and down rather than falling steadily
(49.7 right ankle → 51.2 right shoulderblade → 49.9 chest), so it isn't a
room-field fade. Offsets (sphere centers) are unaffected by radius.

**Right-arm radius deficit reproduces across rooms:** right-arm sensors read
50.4–50.6 vs left arm 51.3–51.5 (Δ≈0.9); on 06-18 in the old studio the gap was
≈1.2 (52.4–52.6 vs 53.7–53.8). The right-arm residuals are also ~2× the left's in
both sessions. Likely a slightly different magnetometer scale or higher noise
on those three sensors; harmless at this level.

## Results

| Sensor | Offset (x, y, z) µT | Offset %r | 06-18 %r | Radius µT | Residual %r | Note |
|---|---|---|---|---|---|---|
| Left wrist | −0.19, 0.13, 0.23 | 0.63 | 0.38 | 51.34 | 0.53 | clean |
| Left elbow | −0.28, 0.15, −0.04 | 0.62 | 0.92 | 51.43 | 0.57 | clean |
| Left shoulder | −0.13, −0.17, 0.18 | 0.54 | 0.51 | 51.53 | 0.55 | reproduces 06-18 within 0.04 µT |
| Right wrist | 0.04, −0.13, 0.18 | 0.45 | 0.64 | 50.47 | 0.90 | clean |
| Right elbow | 0.09, 0.06, −0.01 | 0.22 | 1.35 | 50.38 | 1.07 | pristine; −1.13 pt |
| Right shoulder | −0.10, 0.14, 0.17 | 0.48 | 0.53 | 50.61 | 1.07 | clean |
| Left ankle | −0.05, −0.06, −0.02 | 0.16 | 0.23 | 50.55 | 0.40 | pristine |
| Left knee | 0.19, −0.66, −0.06 | 1.36 | 1.09 | 50.82 | 0.65 | stable intrinsic offset |
| Left hip | 0.07, −0.10, 0.08 | 0.29 | 0.21 | 50.08 | 0.57 | recal holding |
| Right ankle | −0.05, 0.16, 0.03 | 0.34 | 0.40 | 49.72 | 0.48 | recal holding (was 17.9%) |
| Right knee | 0.48, −0.80, −0.78 | 2.43 | 1.86 | 50.14 | 0.52 | **watch** |
| Right hip | −0.59, −0.40, −0.16 | 1.46 | 1.17 | 50.14 | 0.33 | stable intrinsic offset |
| Right shoulderblade base | 0.10, −0.23, 0.06 | 0.50 | 1.75 | 51.19 | 0.83 | −1.25 pt |
| Chest | 0.02, −0.16, −0.17 | 0.47 | 0.49 | 49.85 | 0.79 | recal holding |
| Base of skull | −0.19, −0.13, 0.28 | 0.72 | 0.90 | 50.68 | 0.68 | recal holding (was 10.1%) |
| Pelvis anchor | 0.62, −0.47, 0.17 | 1.55 | 1.52 | 51.29 | 0.55 | reproduces 06-18 within 0.08 µT |
| Left shoulderblade base | 0.09, 0.19, 0.15 | 0.52 | 1.25 | 49.68 | 0.74 | recal holding (was 16.2%) |

Per-sensor CSV: `shadow_mag_assessment_2026-11-11.csv`.

## Open

- Left-wrist re-sweep in the same spot at session end (room-field stability check)
  — pending.
- Confirm whether any suit-3 sensors were recalibrated between 06-18 and today.
- Sweep heights were taken as waist height; not confirmed for each sensor.
