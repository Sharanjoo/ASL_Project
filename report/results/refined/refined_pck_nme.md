Keypoint accuracy on the 100 hand-labeled WLASL frames, before and after Stage 2 refinement.
Error = distance to the hand label on the clean frame / shoulder width. NME = mean error (lower is better);
PCK@t = share of the 19 labeled points with error < t (higher is better).
Frames scored per condition: 90.

### NME, all 19 points

| Condition | Stage 1 (no refiner) | +Temporal | +Temporal & robust training |
|---|---|---|---|
| clean | 0.074 | 0.075 | 0.074 |
| occlusion_mild | 0.079 | 0.079 | 0.079 |
| occlusion_moderate | 0.083 | 0.083 | 0.083 |
| occlusion_severe | 0.110 | 0.111 | 0.110 |
| blur_mild | 0.075 | 0.075 | 0.075 |
| blur_moderate | 0.082 | 0.083 | 0.082 |
| blur_severe | 0.099 | 0.100 | 0.099 |
| missing_mild | 0.261 | 0.260 | 0.088 |
| missing_moderate | 0.518 | 0.517 | 0.109 |
| missing_severe | 0.624 | 0.627 | 0.183 |
| **avg of degraded** | **0.215** | **0.215** | **0.101** |

### PCK@0.1 (%), all 19 points

| Condition | Stage 1 (no refiner) | +Temporal | +Temporal & robust training |
|---|---|---|---|
| clean | 71.7 | 71.4 | 71.5 |
| occlusion_mild | 69.4 | 69.0 | 69.3 |
| occlusion_moderate | 66.9 | 66.7 | 66.7 |
| occlusion_severe | 59.2 | 58.7 | 59.0 |
| blur_mild | 70.9 | 70.3 | 70.7 |
| blur_moderate | 67.5 | 67.1 | 67.3 |
| blur_severe | 59.6 | 59.6 | 59.3 |
| missing_mild | 53.0 | 52.8 | 64.6 |
| missing_moderate | 30.0 | 29.9 | 56.7 |
| missing_severe | 16.8 | 17.1 | 40.9 |
| **avg of degraded** | **54.8** | **54.6** | **61.6** |

### PCK@0.2 (%), all 19 points

| Condition | Stage 1 (no refiner) | +Temporal | +Temporal & robust training |
|---|---|---|---|
| clean | 97.6 | 97.8 | 97.6 |
| occlusion_mild | 96.2 | 96.5 | 96.2 |
| occlusion_moderate | 95.4 | 95.6 | 95.4 |
| occlusion_severe | 89.5 | 89.5 | 89.5 |
| blur_mild | 97.6 | 97.7 | 97.6 |
| blur_moderate | 95.6 | 95.9 | 95.5 |
| blur_severe | 92.3 | 92.5 | 92.2 |
| missing_mild | 73.0 | 73.0 | 94.8 |
| missing_moderate | 42.2 | 42.5 | 90.3 |
| missing_severe | 26.7 | 26.9 | 75.3 |
| **avg of degraded** | **78.7** | **78.9** | **91.9** |

### NME by group, average of the degraded conditions

| Group | Stage 1 (no refiner) | +Temporal | +Temporal & robust training |
|---|---|---|---|
| upper_body | 0.175 | 0.172 | 0.087 |
| mouth | 0.264 | 0.265 | 0.092 |
| left_hand | 0.259 | 0.262 | 0.113 |
| right_hand | 0.190 | 0.192 | 0.114 |
