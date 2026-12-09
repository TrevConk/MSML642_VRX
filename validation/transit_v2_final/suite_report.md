# Validation suite results

66 trials completed. [Per-trial CSV](all_trials_summary.csv)

| Mode | Task | Current (m/s) | Controller/checkpoint | Success | Mean steps | Mean final distance (m) | Mean CTE (m) | Hold RMS (m) | Hold yaw (°) | Mean return | Latest VRX score | Failure reasons |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Project | stationkeeping | 0–1.2 sampled | PD | 10/10 | 157.30 | 0.75 | — | 0.94 | 5.42 | 294.31 | — | — |
| Project | stationkeeping | 0–1.2 sampled | step_10000 | 10/10 | 156.90 | 0.94 | — | 1.24 | 8.28 | 271.82 | — | — |
| Project | wayfinding | 0–1.2 sampled | PD | 10/10 | 219.70 | 2.79 | 2.77 | — | — | 423.93 | — | — |
| Project | wayfinding | 0–1.2 sampled | step_10000 | 10/10 | 215.50 | 2.82 | 2.73 | — | — | 415.18 | — | — |
| Project | waypoint | 0–1.2 sampled | PD | 10/10 | 91.10 | 2.74 | 4.53 | — | — | 199.58 | — | — |
| Project | waypoint | 0–1.2 sampled | step_10000 | 10/10 | 77.10 | 2.80 | 4.51 | — | — | 197.82 | — | — |
| Official | stationkeeping | 0 fixed | PD | 1/1 | 1497.00 | 0.76 | — | 0.67 | 4.05 | 3130.44 | 1.00 | — |
| Official | stationkeeping | 0 fixed | step_10000 | 1/1 | 1496.00 | 1.20 | — | 0.85 | 6.25 | 2897.14 | 1.14 | — |
| Official | wayfinding | 0 fixed | PD | 2/2 | 224.00 | 2.74 | 2.45 | — | — | 1114.52 | 1.25 | — |
| Official | wayfinding | 0 fixed | step_10000 | 2/2 | 240.00 | 2.63 | 2.96 | — | — | 1102.20 | 1.48 | — |
