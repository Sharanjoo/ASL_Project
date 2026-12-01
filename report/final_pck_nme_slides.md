# Final presentation: PCK / NME slides (draft text)

Answers the professor's midterm comments: explain PCK and NME with formulas, and measure and compare them for our model and the baselines.
All numbers come from `report/results/` (files named per slide below). Nothing here is new data.

---

## Slide A. How we measure keypoint accuracy: PCK and NME

**Normalized error of one labeled point**

e = ‖p̂ − p‖₂ / s

- p̂ = predicted (x, y), p = ground-truth (x, y); only labeled points count (COCO visibility v > 0)
- s = normalizer: longer side of the person box (COCO-WholeBody val), or labeled shoulder width (our 100 hand-labeled WLASL frames)
- A point the model fails to detect counts as a miss

**PCK@α** (higher is better) = (1/N) · Σᵢ 𝟙[eᵢ < α]  → share of points within α of the truth

**NME** (lower is better) = (1/N) · Σᵢ eᵢ  → average error

**Worked example** (shoulder width s = 80 px): a wrist predicted 6 px off has e = 0.075, so it counts as a hit at PCK@0.1 and PCK@0.2. A wrist 20 px off has e = 0.25, a miss at both.

PCK is a hit rate at a chosen tolerance; NME is the average error and is pulled up by a few large misses.

Speaker note: thresholds are 0.05 / 0.1 on COCO and 0.1 / 0.2 / 0.5 on WLASL; the signer is closer to the camera and the hand-labels are noisier, so a looser tolerance is used.

---

## Slide B. Keypoint accuracy vs. other extractors

Source: `report/baseline_comparison.md` section 1; `report/results/baselines/*_coco_val_metrics.json`.

| | COCO val PCK@0.05 | COCO val PCK@0.1 | COCO val NME | WLASL PCK@0.1 | WLASL PCK@0.2 | WLASL NME |
|---|---|---|---|---|---|---|
| RTMW (OpenPose stand-in) | 92.2% | 96.5% | 0.025 | 77.3% | 99.0% | 0.063 |
| Stage 1 (ours) | 90.4% | 95.2% | 0.030 | 71.7% | 97.6% | 0.074 |
| MediaPipe | 41.8% | 46.2% | 0.404 | 66.1% | 95.4% | 0.127 |

- COCO val: 3,545 person instances, GT-box crop, error / box side. WLASL: 90 scored frames, error / shoulder width.
- RTMW is a stand-in for OpenPose (hard to install on current CUDA). Its weights were trained on more data than ours, so this is not an architecture-for-architecture comparison.
- MediaPipe's COCO-val score is low partly because it misses the small hands in COCO crops, and a miss counts. On signer-centred WLASL frames it is much closer.
- VGG-GRU and I3D do not output keypoints, and the WLASL paper publishes no PCK/NME for the OpenPose used by Pose-GRU and Pose-TGCN. We compare those on top-1 only (published: 26 / 46.5 / 55.4 / 65.9).

---

## Slide C. Does Stage 2 refinement improve keypoint accuracy?

Source: `report/results/refined/refined_pck_nme.md` (90 labeled WLASL frames, ground truth always the clean-frame label).

| Condition | NME: Stage 1 | NME: + robust refiner | PCK@0.2: Stage 1 | PCK@0.2: + robust refiner |
|---|---|---|---|---|
| Clean | 0.074 | 0.074 | 97.6% | 97.6% |
| Occlusion, severe | 0.110 | 0.110 | 89.5% | 89.5% |
| Blur, severe | 0.099 | 0.099 | 92.3% | 92.2% |
| Missing, mild | 0.261 | 0.088 | 73.0% | 94.8% |
| Missing, moderate | 0.518 | 0.109 | 42.2% | 90.3% |
| Missing, severe | 0.624 | 0.183 | 26.7% | 75.3% |
| **Average of 9 degraded** | **0.215** | **0.101** | **78.7%** | **91.9%** |

Take-aways
1. The refiner repairs missing-frame damage: at mild severity PCK@0.2 returns to 94.8%, near the clean 97.6%.
2. It does not change keypoint accuracy under blur or occlusion, and adds no error on clean frames.
3. The refiner trained on synthetic keypoint noise (+Temporal) changes nothing in any condition (within ±0.002 NME of Stage 1), matching its weak top-1 result.
4. The top-1 gains under severe blur (+8.5) and occlusion (+4.7) are therefore not explained by better positions on the labeled frame. Possibly the re-estimated confidence scores or other frames in the clip; not yet tested.

Caveats to say aloud
- One refiner checkpoint set (probably seed 0): no error bars. 90 frames × 19 points, so small differences are noise.
- Missing-frame damage is seeded per video and hits 25 / 50 / 75% of frames, so the labeled frame is only sometimes blacked out. The table is a mix of repaired and untouched frames.
- WLASL only: the refiner needs a clip, so it cannot be scored on COCO val.

---

## Slide D. Architecture vs. the four baselines (answers comment 1)

| | Input | Feature extractor | Temporal model | Trained on |
|---|---|---|---|---|
| VGG-GRU | RGB frames | VGG (ImageNet) | GRU | WLASL clips |
| I3D | RGB clip | 3D-conv Inflated Inception | 3D convolutions | Kinetics, then WLASL |
| Pose-GRU | OpenPose keypoints (55) | fixed OpenPose | GRU | WLASL clips |
| Pose-TGCN | OpenPose keypoints (55) | fixed OpenPose | Temporal graph conv. | WLASL clips |
| **Ours** | RGB frames | **trained** ResNet-50 heatmap extractor, 73 points (COCO-WholeBody) | **Stage 2** Transformer refiner (t-2…t+2), then **Stage 3** bi-GRU | Stage 1: COCO-WholeBody; Stages 2-3: WLASL |

What differs: our keypoint extractor is trained and evaluated by us (so PCK/NME apply to it), a separate refiner is trained on degraded frames to repair keypoints, and robustness to occlusion, blur and missing frames is measured explicitly on 10 conditions. The pose baselines use a fixed, off-the-shelf OpenPose.

Check before presenting: the baseline rows are from the WLASL paper as described in `report/presentation_script.md`. Confirm the VGG / I3D / TGCN details against that paper, as I did not re-read it.
