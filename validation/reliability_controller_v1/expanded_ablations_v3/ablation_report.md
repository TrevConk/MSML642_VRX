# Paired reliability ablations

| Task | Current (m/s) | Profile | Controller | Passes | Mean steps | Mean CTE (m) | Hold RMS (m) | Hold yaw (°) | Failure reasons |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| stationkeeping | 0.0 | baseline | pd | 3/3 | 158.00 | — | 0.67 | 10.68 | — |
| stationkeeping | 0.0 | baseline | td3 | 3/3 | 158.67 | — | 1.94 | 19.86 | — |
| stationkeeping | 0.0 | reliability | pd | 3/3 | 158.00 | — | 0.79 | 8.29 | — |
| stationkeeping | 0.0 | reliability | td3 | 3/3 | 158.67 | — | 0.82 | 11.72 | — |
| stationkeeping | 0.6 | baseline | pd | 3/3 | 159.00 | — | 1.11 | 6.15 | — |
| stationkeeping | 0.6 | baseline | td3 | 3/3 | 159.67 | — | 2.49 | 17.06 | — |
| stationkeeping | 0.6 | reliability | pd | 3/3 | 158.67 | — | 0.91 | 4.49 | — |
| stationkeeping | 0.6 | reliability | td3 | 3/3 | 159.33 | — | 1.10 | 10.48 | — |
| stationkeeping | 1.2 | baseline | pd | 2/3 | 158.67 | — | 2.14 | 6.73 | hold_threshold: 1 |
| stationkeeping | 1.2 | baseline | td3 | 0/3 | 166.67 | — | 3.94 | 20.73 | hold_threshold: 3 |
| stationkeeping | 1.2 | reliability | pd | 3/3 | 164.67 | — | 1.07 | 6.56 | — |
| stationkeeping | 1.2 | reliability | td3 | 3/3 | 164.67 | — | 1.70 | 7.60 | — |
| wayfinding | 0.0 | baseline | pd | 3/3 | 88.00 | 1.96 | — | — | — |
| wayfinding | 0.0 | baseline | td3 | 3/3 | 132.00 | 3.17 | — | — | — |
| wayfinding | 0.0 | reliability | pd | 3/3 | 88.33 | 2.09 | — | — | — |
| wayfinding | 0.0 | reliability | td3 | 3/3 | 121.33 | 2.80 | — | — | — |
| wayfinding | 0.6 | baseline | pd | 3/3 | 110.33 | 2.37 | — | — | — |
| wayfinding | 0.6 | baseline | td3 | 3/3 | 131.33 | 3.39 | — | — | — |
| wayfinding | 0.6 | reliability | pd | 3/3 | 103.00 | 2.46 | — | — | — |
| wayfinding | 0.6 | reliability | td3 | 3/3 | 117.33 | 2.78 | — | — | — |
| wayfinding | 1.2 | baseline | pd | 1/3 | 1178.00 | 2.85 | — | — | step_limit: 2 |
| wayfinding | 1.2 | baseline | td3 | 1/3 | 1482.33 | 3.83 | — | — | step_limit: 2 |
| wayfinding | 1.2 | reliability | pd | 3/3 | 189.33 | 2.90 | — | — | — |
| wayfinding | 1.2 | reliability | td3 | 3/3 | 142.67 | 4.41 | — | — | — |
| waypoint | 0.0 | baseline | pd | 3/3 | 30.00 | 2.53 | — | — | — |
| waypoint | 0.0 | baseline | td3 | 3/3 | 43.00 | 3.68 | — | — | — |
| waypoint | 0.0 | reliability | pd | 3/3 | 28.33 | 2.24 | — | — | — |
| waypoint | 0.0 | reliability | td3 | 3/3 | 37.00 | 3.38 | — | — | — |
| waypoint | 0.6 | baseline | pd | 3/3 | 33.33 | 2.36 | — | — | — |
| waypoint | 0.6 | baseline | td3 | 3/3 | 33.00 | 3.61 | — | — | — |
| waypoint | 0.6 | reliability | pd | 3/3 | 33.33 | 2.31 | — | — | — |
| waypoint | 0.6 | reliability | td3 | 3/3 | 33.33 | 3.16 | — | — | — |
| waypoint | 1.2 | baseline | pd | 3/3 | 36.00 | 3.18 | — | — | — |
| waypoint | 1.2 | baseline | td3 | 3/3 | 40.33 | 4.22 | — | — | — |
| waypoint | 1.2 | reliability | pd | 3/3 | 45.67 | 3.66 | — | — | — |
| waypoint | 1.2 | reliability | td3 | 3/3 | 56.67 | 4.41 | — | — | — |

Gate: PASS. 108 trials recorded and 0 candidate failures.
