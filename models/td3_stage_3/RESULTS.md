# Residual TD3 checkpoint comparison

Waypoint scenarios use seeds 42–51 at each of three fixed current speeds. Wayfinding and Station Keeping use seeds 42–46 at 1.2 m/s. Each seed matches the goal scenario and horizontal current vector across all controllers. The core benchmarks use the bundled VRX targets and project scoring in Sydney Regatta.

Station Keeping allows 60 simulated seconds to enter the 3 m target zone. The next 30 seconds define the hold, including excursions after arrival. Success requires a full collision-free hold with RMS position error at most 3 m and mean absolute yaw error at most 30°. Hold RMS is averaged across completed hold windows. Full RMS includes the approach. First-30-second RMS uses the original release-to-30-second window.

## Waypoint navigation

| Current (m/s) | Controller | Success | Steps | Final distance (m) | Mean CTE (m) | Mean return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.0 | PD | 10/10 | 27.4 | 2.65 | 1.82 | 221.53 |
| 0.0 | TD3 10000 | 10/10 | 34.6 | 2.84 | 2.45 | 218.55 |
| 0.0 | TD3 20000 | 10/10 | 31.9 | 2.50 | 1.15 | 220.76 |
| 0.0 | TD3 30000 | 10/10 | 34.6 | 2.92 | 1.98 | 218.12 |
| 0.0 | TD3 40000 | 10/10 | 33.3 | 2.89 | 1.13 | 218.46 |
| 0.0 | TD3 50000 | 10/10 | 34.2 | 2.82 | 1.78 | 218.67 |
| 0.0 | TD3 final | 10/10 | 32.7 | 2.85 | 1.68 | 218.74 |
| 0.6 | PD | 8/10 | 111.5 | 3.67 | 2.67 | 187.98 |
| 0.6 | TD3 10000 | 10/10 | 40.4 | 2.70 | 2.64 | 218.49 |
| 0.6 | TD3 20000 | 10/10 | 38.4 | 2.66 | 1.71 | 218.98 |
| 0.6 | TD3 30000 | 10/10 | 42.5 | 2.77 | 2.03 | 217.77 |
| 0.6 | TD3 40000 | 10/10 | 37.2 | 2.72 | 1.96 | 218.73 |
| 0.6 | TD3 50000 | 10/10 | 36.3 | 2.66 | 2.03 | 219.18 |
| 0.6 | TD3 final | 10/10 | 36.7 | 2.70 | 2.06 | 218.91 |
| 1.2 | PD | 10/10 | 74.4 | 2.59 | 6.82 | 217.12 |
| 1.2 | TD3 10000 | 9/10 | 93.1 | 3.04 | 4.20 | 199.48 |
| 1.2 | TD3 20000 | 9/10 | 86.7 | 4.47 | 4.30 | 193.14 |
| 1.2 | TD3 30000 | 9/10 | 68.6 | 3.88 | 3.99 | 198.59 |
| 1.2 | TD3 40000 | 9/10 | 66.2 | 7.47 | 5.74 | 180.91 |
| 1.2 | TD3 50000 | 9/10 | 64.8 | 5.38 | 4.77 | 191.58 |
| 1.2 | TD3 final | 10/10 | 54.9 | 2.73 | 4.30 | 216.25 |

[Episode CSV](eval/waypoint_paired_fixed_sweep_episodes.csv) · [Summary CSV](eval/waypoint_paired_fixed_sweep_summary.csv) · [0 m/s trajectories](eval/waypoint_paired_fixed_c0.png) · [0.6 m/s trajectories](eval/waypoint_paired_fixed_c0.6.png) · [1.2 m/s trajectories](eval/waypoint_paired_fixed_c1.2.png)

## VRX Wayfinding

| Current (m/s) | Controller | Success | Steps | Final distance (m) | Mean CTE (m) | Mean return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.2 | PD | 5/5 | 251.8 | 2.65 | 11.59 | 1099.79 |
| 1.2 | TD3 10000 | 5/5 | 247.8 | 2.59 | 8.35 | 1092.81 |
| 1.2 | TD3 20000 | 5/5 | 275.8 | 2.56 | 8.16 | 1085.44 |
| 1.2 | TD3 30000 | 4/5 | 548.4 | 13.02 | 20.25 | 845.55 |
| 1.2 | TD3 40000 | 4/5 | 549.0 | 16.74 | 26.14 | 827.71 |
| 1.2 | TD3 50000 | 5/5 | 380.6 | 2.74 | 16.13 | 1064.92 |
| 1.2 | TD3 final | 5/5 | 290.6 | 2.64 | 15.86 | 1084.26 |

[Episode CSV](eval/wayfinding_paired_fixed_c1.2_episodes.csv) · [Summary CSV](eval/wayfinding_paired_fixed_c1.2_summary.csv) · [1.2 m/s trajectories](eval/wayfinding_paired_fixed_c1.2.png)

## VRX Station Keeping

| Current (m/s) | Controller | Success | Steps | Final distance (m) | Initial (m) | First 30 s RMS (m) | Full RMS (m) | Hold RMS (m) | Hold yaw error (°) | Holds completed | Mean return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.2 | PD | 4/5 | 157.0 | 2.02 | 6.86 | 2.53 | 2.51 | 2.22 | 7.74 | 5/5 | 231.28 |
| 1.2 | TD3 10000 | 5/5 | 160.6 | 1.59 | 6.70 | 1.95 | 1.91 | 1.48 | 21.88 | 5/5 | 241.16 |
| 1.2 | TD3 20000 | 5/5 | 159.0 | 1.43 | 7.10 | 2.12 | 2.09 | 1.67 | 25.49 | 5/5 | 230.76 |
| 1.2 | TD3 30000 | 5/5 | 158.2 | 2.14 | 6.96 | 2.32 | 2.32 | 1.99 | 22.15 | 5/5 | 211.80 |
| 1.2 | TD3 40000 | 4/5 | 159.0 | 2.13 | 6.86 | 2.15 | 2.15 | 1.81 | 24.81 | 5/5 | 222.90 |
| 1.2 | TD3 50000 | 5/5 | 156.2 | 1.57 | 6.86 | 2.14 | 2.12 | 1.81 | 24.54 | 5/5 | 218.73 |
| 1.2 | TD3 final | 4/5 | 156.8 | 1.70 | 6.83 | 2.46 | 2.43 | 2.13 | 21.92 | 5/5 | 215.34 |

[Episode CSV](eval/stationkeeping_paired_fixed_c1.2_episodes.csv) · [Summary CSV](eval/stationkeeping_paired_fixed_c1.2_summary.csv) · [1.2 m/s trajectories](eval/stationkeeping_paired_fixed_c1.2.png)

## Unified checkpoint selection

[TD3 at 10,000 steps](savepoints/step_10000/td3_wamv.zip) has the highest balanced success score (98.9%). The score weights the three tasks equally, with the three currents averaged within Waypoint. Post-arrival position RMS breaks ties. [Matching normalizer](savepoints/step_10000/vec_normalize.pkl)

[Final model](td3_wamv.zip) · [Final observation normalization](vec_normalize.pkl) · [Learning curves](learning_curves.png) · [Benchmark protocol](../../rl_nav/BENCHMARKS.md)
