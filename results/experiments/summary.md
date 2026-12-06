| group | run | cameras placed | frames | rot mean / max (deg) | pos mean / max (cm) | pairs kept (wrong) | pipeline time (s) |
|---|---|---|---|---|---|---|---|
| timing | timing run 1 | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 42 |
| timing | timing run 2 | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 42 |
| timing | timing run 3 | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 42 |
| sets | set A (12 cams, main) | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 48 |
| sets | set B (12 other cams) | 12/12 | 54 | 6.721 / 73.713 | 31.37 / 342.14 | 27 (1) | 91 |
| sets | all 31 cams | 31/31 | 53 | 4.817 / 143.873 | 17.88 / 527.53 | 129 (7) | 442 |
| sets | set B (12 other cams), 00_14 left out | 11/11 | 54 | 0.022 / 0.034 | 0.29 / 0.49 | 27 (1) | 91 |
| sets | all 31 cams, 00_14 left out | 30/30 | 53 | 0.022 / 0.054 | 0.30 / 0.57 | 129 (7) | 442 |
| datasets | 171026_pose1 set A | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 42 |
| datasets | 171204_pose1 set A | 12/12 | 53 | 0.102 / 0.148 | 0.94 / 1.62 | 30 (0) | 41 |
| datasets | 161029_sports1 set A | 12/12 | 53 | 0.079 / 0.124 | 0.32 / 0.65 | 27 (0) | 41 |
| datasets | 171204_pose1 set B | 12/12 | 54 | 0.035 / 0.068 | 0.21 / 0.40 | 27 (1) | 35 |
| datasets | 161029_sports1 set B | 12/12 | 53 | 0.053 / 0.084 | 0.24 / 0.48 | 32 (0) | 35 |
| ablation | full method | 12/12 | 53 | 0.054 / 0.071 | 0.61 / 0.90 | 30 (1) | 107 |
| ablation | no pooling (1 frame at a time) | failed: ValueError: max() iterable argument is empty | | | | | |
| ablation | no pair check | 12/12 | 53 | 0.056 / 0.089 | 0.61 / 0.96 | 54 (25) | 108 |
| ablation | pair check 2 deg | 12/12 | 53 | 0.054 / 0.072 | 0.52 / 0.87 | 28 (0) | 46 |
| ablation | pair check 10 deg | 12/12 | 53 | 0.052 / 0.068 | 0.52 / 0.75 | 31 (2) | 83 |
| ablation | ratio test 0.6 | 12/12 | 53 | 78.907 / 144.623 | 255.38 / 526.73 | 31 (6) | 138 |
| ablation | ratio test 0.7 | 12/12 | 53 | 0.061 / 0.100 | 0.66 / 1.13 | 32 (0) | 89 |
| ablation | ratio test 0.8 | 12/12 | 53 | 0.067 / 0.098 | 0.34 / 0.47 | 29 (3) | 120 |
| ablation | first 5 frames | 3/12 | 5 | 0.045 / 0.048 | 0.22 / 0.35 | 3 (0) | 17 |
| ablation | first 10 frames | 7/12 | 10 | 0.069 / 0.109 | 0.53 / 1.09 | 11 (0) | 24 |
| ablation | first 20 frames | 12/12 | 20 | 0.050 / 0.064 | 0.87 / 1.41 | 29 (0) | 78 |
