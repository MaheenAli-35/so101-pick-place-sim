# act_run1 results (Maheen)

## Setup
- Task: pick the red cube and place it in the green box (SO-101, MuJoCo)
- Data: 50 scripted-expert demos, 338 frames each, 25 fps, cube start within +-2 cm (record seed 123)
- Model: ACT, chunk size 100, batch 8, lr 1e-5, 80,000 steps
- Training: Google Colab T4 GPU, 3 h 03 min, final loss about 0.020
- Testing: seed 4000, 20 trials, cube start within +-2 cm

## Result
| Model | Test | Result |
|---|---|---|
| act_run1 | 20 trials, +-2 cm | 20/20 (100%) |

## Image robustness (act_run1, seed 4000)
| Image change | Result |
|---|---|
| none | 20/20 |
| brightness x0.7 | 20/20 |
| brightness x1.3 | 20/20 |
| noise sigma 0.03 | 20/20 |
| shift 5 px | 1/9 trials succeeded (run stopped early; consistent with the group's 0/20) |

Failed shift trials left the cube untouched: the gripper closed 14-22 mm to the side of the cube.
