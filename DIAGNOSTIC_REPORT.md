# WAM-V navigation diagnostic and trade-offs

## Recommendation

Keep one task-aware Residual TD3 model for the next run. First fix simulator reset reliability, contact termination, and the gap between training and evaluation control. Then test the transit and station controllers against their specific failure modes. Keep separate transit and station policy heads as a controlled comparison if the shared network still shows a repeatable trade-off after those fixes.

## Baselines

The workspace currently contains 34 episode CSVs with 804 rows, including the 280 published fixed-course rollouts and 500 historical full-suite rows. These runs use different routes, simulator states, seeds, and checkpoint coverage. Compare within a protocol. The audit also checked both Stage 3 monitors, all six model/normalizer pairs in each bundle, and representative trajectory and contact traces.

| Published evaluation, seeds 42–51 or 42–46 | PD | Original 10k TD3 | Original final TD3 |
|---|---:|---:|---:|
| Waypoint, 0.0 m/s | 10/10 | 10/10 | 10/10 |
| Waypoint, 0.6 m/s | 8/10 | 10/10 | 10/10 |
| Waypoint, 1.2 m/s | 10/10 | 9/10 | 10/10 |
| Fixed-course Wayfinding, 1.2 m/s | 5/5 | 5/5 | 5/5 |
| Station Keeping, 1.2 m/s | 4/5 | 5/5 | 4/5 |

Source: [original checkpoint results](models/td3_stage_3/RESULTS.md). The published balanced score selected 10k at 98.9%, with Station Keeping RMS breaking ties. At 1.2 m/s, fixed-course Wayfinding mean CTE was 8.35 m at 10k, 8.16 m at 20k, 20.25 m at 30k, and 26.14 m at 40k. The 30k and 40k models both failed seed 46. A 98.9% score on these samples is a checkpoint-selection result.

| Historical full suite, seeds 144–153 | TD3 passes at 0.0 / 0.6 / 1.2 m/s | PD passes at 0.0 / 0.6 / 1.2 m/s |
|---|---|---|
| Waypoint | 30/30 · 30/30 · 30/30 | 24/30 · 23/30 · 30/30 |
| Random Wayfinding | 28/30 · 29/30 · 14/20 | 24/30 · 25/30 · 17/20 |
| Station Keeping | 30/30 · 29/30 · 8/20 | 30/30 · 30/30 · 10/20 |

The historical directory covers 10k, 20k, and part of 30k. Counts include separate PD replays. For example, calm Waypoint PD got 4/10 alongside 10k and 10/10 alongside 20k. Matching task parameters and seeds leave wave phase, sensor timing, and reset state free to vary. The CSV paths identify checkpoint steps but do not record model hashes. [Historical full-suite files](validation/full_suite/project/)

The newer `td3_stage_3_rand_wf` run finished 50,000 steps and has all five savepoints and a final model. Its validation reached strong-current Station Keeping before aborting on two consecutive pose-service timeouts at final, seed 150. The dedicated validation directory and master CSV are absent from the current workspace, so there is no complete, recoverable checkpoint ranking for that bundle. The available official CSV shows two calm PD Station Keeping successes with a **4-second** test hold, with native state still `running`. Previous live 10k Wayfinding checks reached all three controller targets in 5/5 calm runs after the approach fix. A native final score requires observing VRX through `finished`. [Training log](models/td3_stage_3_rand_wf/training.log) · [Pipeline status](models/td3_stage_3_rand_wf/pipeline_status.log) · [Official smoke CSV](validation/direct-launch/navigation_official/official_stationkeeping_pd_max_c0_episodes.csv)

## Failure breakdown

- **Wayfinding:** The original and newer training monitors show 13/51 and 12/53 successes, with 38 and 41 rollouts respectively reaching the 750-step cap. In the historical random-route suite, all 23 failures reached 1,500 steps. Over the last 50 samples, two stayed entirely in the 3–6 m band, four travelled less than 0.5 m outside that band, and 17 fit neither pattern. Stationarity alone cannot establish contact. One separate 1.2 m/s fixed-route run, seed 144, logged WAM-V hull contact with `sydneyregatta::link::collision`, travelled 0.002 m over its final 50 samples, and timed out 80.39 m from waypoint 3 with `collision=False`. An earlier replay logged a 166° heading error on leg 3 and ended 106.39 m away. The logged current opposed the outgoing leg in that case. The available data do not establish a following-current overshoot rate. [Contact log](validation/full_suite_wayfinding_fix/final_strong_standard/contacts.yaml) · [Grounded trajectory](validation/full_suite_wayfinding_fix/final_strong_standard/wayfinding_td3_fixed_c1.2.png)
- **Waypoint:** In the published suite, the two moderate-current PD failures reached 350 steps, ending 5.80 m and 8.47 m away. Every TD3 checkpoint from 10k through 50k timed out on strong-current seed 43, with final distances from 5.81 to 49.19 m. The final model passed that seed and averaged 4.30 m strong-current CTE versus 6.82 m for PD. In the historical suite, strong-current TD3 passed 30/30 but averaged 4.25 m CTE versus 3.60 m for PD. The available Waypoint CSVs establish the timeouts and drift, with insufficient per-step telemetry to assign a physical cause to each. [Waypoint episode CSV](models/td3_stage_3/eval/waypoint_paired_fixed_sweep_episodes.csv)
- **Station Keeping:** Historical strong-current failures were 21 position-RMS-only and one yaw-only, with zero entry failures or incomplete holds among the 40 trials. The moderate-current TD3 failure was yaw-only at 30.45°. In the published suite, PD and final TD3 failed seed 46 on RMS at 3.45 m and 3.65 m. The 40k checkpoint failed seed 45 on yaw at 30.61° with 1.31 m RMS. Retain the entry logic and focus on hold disturbance rejection and yaw margin. [Station Keeping episode CSV](models/td3_stage_3/eval/stationkeeping_paired_fixed_c1.2_episodes.csv)

## Training and architecture

| Completed training episodes | Original Stage 3 | Newer Stage 3 |
|---|---:|---:|
| Waypoint | 21/35 | 25/36 |
| Wayfinding | 13/51 | 12/53 |
| Station Keeping | 35/51 | 40/53 |
| Wayfinding share of completed transition steps | 61.8% | 64.6% |

The newer run's Wayfinding success went from 3/9 in the first 10k-step band to 1/12 in the last, while Waypoint went from 8/11 to 5/5. Episodes are assigned by completion step and the sampled cases differ between bands. The 35% Wayfinding reset probability yielded roughly two-thirds of replay traffic because failed episodes run long. Training also samples Wayfinding targets around the spawn, uses 2–3 targets, and omits the GPS-route approach limiter used in evaluation. Training Station Keeping starts its scoring clock immediately, while validation scores after entry. These are concrete distribution differences.

Between 10k and 50k, the largest observation-mean move was 0.32 initial standard deviations in the original run and 0.56 in the newer run. Per-feature standard deviation ratios ranged from 0.79–1.18 and 0.67–1.44 respectively. These are measured shifts, with no controlled evidence that freezing normalization would improve success. In both runs, the 50k and final normalizer files are byte-identical, so their differences cannot come from different normalizers. [Original monitor](models/td3_stage_3/monitor.csv) · [Newer monitor](models/td3_stage_3_rand_wf/monitor.csv) · [Training setup](rl_nav/train_td3.py)

One unified model preserves deployment simplicity and shared transit behavior. A shared encoder with separate transit and hold heads would isolate residual authority while keeping one deployment artifact. Three separate models simplify task-specific reward and replay tuning, at the cost of three training pipelines and task dispatch. The current evidence supports testing a unified model with task-balanced replay first. Compare task heads or separate models only on identical held-out scenarios and equal simulator-step budgets.

## Ranked implementation plan

1. **Make failures reproducible and explicit.** In `gz_utils.py`, `wamv_io.py`, `wamv_env.py`, `eval_td3.py`, and `run_full_validation.sh`, verify reset pose, near-zero vessel speed, fresh sensors, and wrench state. Recover from a failed reset with a fresh simulator and retry the same trial key. Preserve infrastructure failures separately from controller failures. Subscribe to hull–terrain contacts and terminate after a short debounce with the collision penalty. Log command, body velocity, measured joint angle, heading, contact, active leg, and termination reason. Use sustained high command with low speed and negligible target progress as a distinct `stuck` reason when contact is unavailable.
2. **Share the Wayfinding geometry and controller between training and evaluation.** In `wamv_env.py` and `eval_td3.py`, use one project route generator constrained by a surveyed navigable polygon with clearance for the hull and turn. Check whole segments and turn corridors, including deliberately sampled sharp turns in open water. Official routes and deadlines stay native. Use a per-leg project budget based on leg length and turn time, with a no-progress cutoff and a hard total cap. Replaying a live but slow leg beyond 750 steps can test whether the old budget alone caused a failure. More time cannot free a grounded hull.
3. **Tune control before retraining.** In `wamv_env.py`, keep zero forward surge at heading error ≥90° and test earlier braking for sharp transitions. Near a goal, restore bounded thrust only when aligned and measured closing speed stays low. The current 0.10 cap requests about 800 N total before steering, versus 1,068 N of disturbance at 1.2 m/s. A blanket floor could bring back the calm-water orbit. For Station Keeping, compare bounded position integral action with anti-windup and yaw-priority azimuth allocation against the existing PD. Use measured drift, heading, and actuator feedback for control. Keep simulator current values outside observations.
4. **Train and select against held-out conditions.** In `train_td3.py`, compare the existing 50k replay buffer with task-stratified sampling first, then test capacity or normalization freezing one at a time. Progress through 0.0, 0.6, and 1.2 m/s while retaining earlier conditions and targeting head, beam, and following currents. Match station scoring to the arrival-and-hold protocol. Save each model with its own frozen evaluation normalizer. Rank checkpoints by worst task/current cell, then by contact rate, error, and steps. Use a development seed set for selection and a separate locked test set.

Write controller ablations to `validation/reliability_controller_v1/`, fresh training to `models/td3_stage_3_reliability_v1/`, and held-out results to `validation/reliability_holdout_v1/`. First replay the known failures and verify there are no unclassified timeouts or missing trial keys. Then require at least 99% observed success per claimed task/current cell, report binomial confidence bounds, and require no terrain contact on acceptance routes. For context, 299 independent successes with zero failures give a one-sided 95% lower bound just above 99%. Keep native official Wayfinding minimum pose errors, Station Keeping mean pose error, final task state, and project completion metrics in the report. Compare official scores on fresh worlds against a frozen baseline for the full official window.
