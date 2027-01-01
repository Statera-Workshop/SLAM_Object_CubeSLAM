# SLAM_Object_CubeSLAM

**PAI-SG Phase 11 `CubeSLAM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| CubeSLAM | `state_spatial.mapping_slam` | non_learning | not_applicable | pass | 0.917 | 5 / 5 |

## Method

Cuboid proposals from vanishing points in single images, scored on edges, then joint optimisation of cameras and cuboids. Reference: the noisy odometry that the method receives; minimum 0.30.

Paper: Yang & Scherer, CubeSLAM: Monocular 3-D object SLAM, IEEE T-RO 2019

### Step by step

```text
CubeSLAM - monocular 3D object SLAM with cuboids (Yang and Scherer, IEEE T-RO 2019).

Idea: one image is enough to guess a 3D box. The parallel edges of a cuboid meet in three VANISHING POINTS that depend only on the camera
rotation and the yaw of the object. With them, one corner on the upper side of the 2D box fixes all eight corners.
  1. For many yaw angles and many positions of the top corner the other corners are found by intersecting lines (proposals).
  2. A proposal is good when its edges lie on image edges. The best one is lifted to 3D by intersecting its bottom corners with the ground.
  3. All frames together: camera poses and cuboids are optimised with odometry factors, the 3D measurement of each frame and the 2D box.
Input here: odometry that drifts in heading and position (height and gravity direction are known, as the method assumes), noisy 2D boxes and noisy points on the visible cuboid edges.
```

Read `code/slam_cubeslam.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated cuboids on a ground plane: noisy 2D boxes, noisy points on visible edges, odometry that drifts in heading and horizontal position.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_cubeslam` | 0.917 | 0.000 | 0.300 | - | pass |
| 778 | `cpu_sl_cubeslam_s778` | 0.946 | 0.000 | 0.300 | - | pass |
| 779 | `cpu_sl_cubeslam_s779` | 0.958 | 0.000 | 0.300 | - | pass |
| 780 | `cpu_sl_cubeslam_s780` | 0.762 | 0.000 | 0.300 | - | pass |
| 781 | `cpu_sl_cubeslam_s781` | 0.958 | 0.000 | 0.300 | - | pass |

All 5 finished seeds: mean 0.908, range 0.762 - 0.958 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.0347 |
| ate_reference_m | 0.4184 |
| reference | odometry |
| path_points | 40 |
| seconds_per_run | 41.5 |
| objects | 6 |
| image_cuboids | 217 |
| detections | 217 |
| median_object_error_m | 0.0354 |
| median_object_error_at_start_m | 0.0885 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: camera height and gravity direction are known; edge points are simulated, not detected in images; no point features.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model cubeslam --name cpu_sl_cubeslam
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
