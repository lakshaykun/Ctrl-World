# Experiment 01 — Can learned history selection improve Ctrl-World video predictions?

**Completed December 23, 2026 · 174/174 units · 9 h 31 min 7 s · exit 0.** The full batch `history-20261220a` ran from 08:13:55 to 17:45:06 UTC. Nine methods completed. Four unsupported variants remained blocked as planned.

**Keep fixed history as the default.** PHHS reduced average pixel error by 1.52% against fixed history, but four of six episodes got worse. Fixed history had the best average PSNR, SSIM, LPIPS and optical-flow accuracy. PHHS is worth testing again because it improved on recent history in every episode at almost identical rollout cost.

## What this experiment tests

Ctrl-World predicts what three robot cameras will see as the robot follows a recorded motion. At each step it has six slots for past observations. **Does choosing those observations based on the upcoming motion reduce prediction errors as the model feeds its own predictions back into the next step?**

For example, if the gripper obscures an object, an earlier view might show its position more clearly than the latest view. A useful selector could retrieve that view when the gripper moves back. This is a motivation for testing memory selection. The experiment measures video accuracy across whole trajectories and has no separate occlusion labels.

We freeze the world model and train only the modules that choose history. All methods receive the same initial observation, text, recorded pose sequence and matched diffusion seeds for each comparison. Each [replay step](../../inference/history_replay.py) predicts four new frames per camera. The last prediction becomes the next starting point. After frame zero, the history comes from generated observations. Recorded future images are reserved for scoring.

## What changes between methods

| Method | How it fills the six history slots |
| --- | --- |
| Fixed baseline | Keeps two copies of the initial view and four views at fixed offsets. Early steps repeat the initial view. |
| Recent | Takes the latest available transitions. Tests how far recency alone gets us. |
| Random | Samples completed transitions with a fixed seed. Tests whether learning adds value over sampling. |
| SRHS | Updates its query after each choice to seek information still missing. |
| ATDR | Favors past transitions relevant to the planned motion while avoiding similar choices. |
| CMSL | Tests whether two observations are more useful together than individually. |
| PHHS | Scores observations for different points in the upcoming motion and combines those scores. |
| Unified | Combines residual selection, motion diversity and pair utility. The dependency term is disabled. |
| AHSL | Uses uncertainty to decide when to stop selecting. Compare its extra computation with any reduction in selected views. |

Unused slots repeat the initial view. The model always receives six slots. IDAR and the dependency-enabled unified variant lack a teacher that can score edge changes. CADM lacks paired alternative outcomes and SIMR lacks labels for when past events become invalid. The [method notes](METHOD.md) explain these exclusions.

## How the batch tests the hypothesis

1. **Smoke check.** The fixed baseline runs first on validation episode `86399` for two steps with seed 17. This tests the replay and scoring pipeline. Only one completed transition is available by the second step, so this check cannot show whether a selector chooses well among competing memories.
2. **Fit the six learned selectors.** For each of eight DROID training episodes, the [trainer](../../training/history_selection.py) uses one observed history through frame 32. It asks the frozen model to predict frames 32–36 with different memories under matched noise. The reduction in latent prediction error from adding a memory supplies the training signal. Each selector gets 12 consecutive updates per episode, 96 in total. This is a small feasibility study.
3. **Check longer replay.** After method-specific smoke checks, the pilot uses episode `88299` with seed 17 for 12 steps. This is the first stage with more candidates than slots. The [runner](../../scripts/experiments/history_batch.py) uses pilot runtime and output size to decide if each full comparison fits the remaining budget.
4. **Compare matched runs.** The [plan](../../configs/experiments/history_selection.json) schedules six other validation episodes with seeds 17 and 29. Each method can produce 12 rollouts, each covering 48 new frames per camera. Report missing or blocked runs and compare only matching episode and seed pairs.

## Results · full evaluation only

Each row summarizes six validation episodes with two matched seeds per episode. We scored 108 rollouts, 15,552 camera frames and 15,228 adjacent-frame transitions. Smoke checks and pilot episodes are excluded. The [paired data table](01_paired_metrics.csv) includes all six episode means, sample standard deviations, paired intervals, camera breakdowns and time windows for each metric.

### Does learned selection improve visual fidelity?

| History | MSE ↓ | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | RGB Δ error ↓ | Flow error ↓ |
|---|---|---|---|---|---|---|
| Fixed | 515.35 | 24.866 | 0.84821 | 0.09634 | 6.9578 | 1.0555 |
| Recent | 513.34 | 24.716 | 0.84487 | 0.09923 | 6.9494 | 1.0673 |
| Random | 516.64 | 24.741 | 0.84578 | 0.09890 | 6.9554 | 1.0638 |
| SRHS | 510.76 | 24.747 | 0.84602 | 0.09874 | 6.9361 | 1.0651 |
| ATDR | 511.83 | 24.743 | 0.84603 | 0.09847 | 6.9449 | 1.0615 |
| CMSL | 519.41 | 24.733 | 0.84549 | 0.09880 | 6.9571 | 1.0603 |
| PHHS | 507.51 | 24.756 | 0.84622 | 0.09854 | 6.9302 | 1.0644 |
| Unified | 509.46 | 24.757 | 0.84611 | 0.09846 | 6.9431 | 1.0617 |
| AHSL | 509.22 | 24.757 | 0.84588 | 0.09794 | 7.0714 | 1.0873 |

PHHS has the lowest MSE and RGB change error. Fixed history has the lowest LPIPS on **every episode** against PHHS and higher PSNR and SSIM on five of six. PHHS changes PSNR by −0.110 dB, SSIM by −0.00199 and LPIPS by +0.00221 relative to fixed. PSNR is averaged after taking the logarithm for each frame. A large reduction on a few high-error frames can lower mean MSE even while average PSNR falls.

RGB Δ error measures disagreement in frame-to-frame image changes. Flow error compares Farnebäck optical flow. Lower is better for both. Neither establishes physical correctness or consistency across camera views.

### How reliable are the differences?

| History | MSE SD | Δ MSE vs fixed [95% CI] | Δ % | Wins / 6 | Δ MSE vs recent [95% CI] |
|---|---|---|---|---|---|
| Fixed | 391.16 | +0.00 [+0.00, +0.00] | +0.00 | 0 | +2.01 [-19.95, +33.46] |
| Recent | 360.43 | -2.01 [-33.46, +19.95] | -0.39 | 2 | +0.00 [+0.00, +0.00] |
| Random | 372.35 | +1.29 [-18.14, +15.81] | +0.25 | 2 | +3.30 [-5.23, +16.10] |
| SRHS | 360.67 | -4.59 [-34.97, +15.90] | -0.89 | 2 | -2.57 [-5.87, -0.20] |
| ATDR | 359.48 | -3.52 [-37.99, +19.49] | -0.68 | 2 | -1.51 [-4.80, +1.99] |
| CMSL | 378.02 | +4.06 [-12.00, +17.16] | +0.79 | 2 | +6.07 [-3.09, +22.85] |
| PHHS | 357.02 | -7.84 [-41.62, +14.71] | -1.52 | 2 | -5.82 [-8.71, -3.04] |
| Unified | 360.05 | -5.89 [-37.02, +14.77] | -1.14 | 2 | -3.88 [-5.38, -2.21] |
| AHSL | 342.45 | -6.13 [-71.00, +38.93] | -1.19 | 2 | -4.12 [-37.98, +25.44] |

Differences are method minus comparator. Negative MSE differences favor the method. Wins count episodes with strictly lower MSE than fixed. Percent changes use the fixed mean as denominator. SD describes variation among the six episode means. For each metric we averaged over frames and camera indices, then over the two seeds within each episode. We paired the resulting episode means and took the 2.5th and 97.5th percentiles of the mean difference across all 46,656 ordered resamples of six episodes with replacement. These exploratory intervals assume independent episodes. Shared recording groups, six episodes and multiple comparisons limit their interpretation. No adjustment for selecting the best observed method was applied.

Every alternative's MSE interval against fixed includes zero. PHHS improves on recent by 5.82 MSE units (1.13%), and also improves PSNR, SSIM and LPIPS in each of the six paired episodes. Against random it wins five of six on MSE, but the mean difference of −9.13 has a wide interval [−24.40, +0.66]. This leaves uncertainty about the benefit of learning over sampling.

| Episode | Fixed MSE | Recent MSE | PHHS MSE | PHHS − fixed | PHHS − recent |
|---|---|---|---|---|---|
| 57899 | 199.31 | 208.20 | 202.58 | 3.26 | -5.62 |
| 27699 | 1213.34 | 1135.02 | 1123.87 | -89.47 | -11.15 |
| 18999 | 181.39 | 199.53 | 197.07 | 15.68 | -2.46 |
| 74299 | 376.99 | 400.18 | 397.50 | 20.52 | -2.67 |
| 84999 | 413.55 | 406.42 | 403.92 | -9.63 | -2.50 |
| 56399 | 707.52 | 730.68 | 720.14 | 12.62 | -10.53 |

**Sensitivity to episode and camera.** Episode 27699 alone changes the conclusion about average MSE. Excluding it as a diagnostic, PHHS increases MSE by 8.49 against fixed across the other five episodes. It remains in all headline results. Camera 2 accounts for the aggregate improvement. Mean MSE changes from 939.45 to 886.00 there, but rises from 312.80 to 336.38 on camera 0 and from 293.80 to 300.17 on camera 1. These indices follow the saved camera order.

### When can selection make a difference?

| History | 1–8 | 1–24 | 1–48 | 29–48 |
|---|---|---|---|---|
| Fixed | 62.64 | 270.17 | 515.35 | 787.90 |
| Recent | 62.29 | 275.01 | 513.34 | 771.66 |
| Random | 62.29 | 275.01 | 516.64 | 779.58 |
| SRHS | 62.29 | 275.01 | 510.76 | 765.48 |
| ATDR | 62.29 | 275.01 | 511.83 | 768.03 |
| CMSL | 62.29 | 275.01 | 519.41 | 786.22 |
| PHHS | 62.29 | 275.01 | 507.51 | 757.68 |
| Unified | 62.29 | 275.01 | 509.46 | 762.36 |
| AHSL | 62.64 | 272.05 | 509.22 | 769.06 |

The table shows mean MSE over cumulative prefixes and separately over the last 20 frames. The six-slot budget first forces a choice at step 7 (zero-based), after 28 generated frames. Recent, random, SRHS, ATDR, CMSL, PHHS and unified have identical frame-level MSE, PSNR, SSIM and LPIPS through frame 28. Early differences from fixed reflect how the slots are filled. On frames 29–48, PHHS reduces MSE by 13.98 against recent and 30.22 against fixed.

![Mean paired PHHS error by four-frame block with episode bootstrap intervals](01_error.png)

Each point covers four new frames. Shading shows pointwise 95% paired bootstrap intervals. The dotted line marks the end of warm-up. Values below zero favor PHHS. The panels use different vertical scales.

### What do the gains and losses look like?

![Matched three-method predictions alongside the reconstructed reference](01_examples.png)

Both rows show frame 40, seed 29. We selected the episodes with the largest improvement and deterioration in PHHS episode MSE against fixed, then the cameras with the largest corresponding changes. These are illustrative extremes. In 27699, PHHS reduces pixel error, yet the dark object still appears displaced and the red container differs from the reference. In 74299, the views look similar at this scale, but fixed has the lower frame error. A lower pixel error alone cannot establish correct object motion.

### Which memories did the methods use, and at what cost?

| History | Fit min | Loss first → last | s/rollout | Select ms/step | Predict s/step | Peak MiB | Distinct | Differs / 60 |
|---|---|---|---|---|---|---|---|---|
| Fixed | — | — | 98.5 | 4.1 | 7.35 | 9764 | 4.80 | 60 |
| Recent | — | — | 98.4 | 4.1 | 7.34 | 9764 | 6.00 | 0 |
| Random | — | — | 98.4 | 4.2 | 7.34 | 9764 | 6.00 | 60 |
| SRHS | 31.7 | 0.808 → 0.541 | 98.4 | 14.3 | 7.33 | 9764 | 6.00 | 54 |
| ATDR | 31.8 | 1.393 → 1.050 | 98.7 | 18.7 | 7.34 | 9764 | 6.00 | 60 |
| CMSL | 78.2 | 2.056 → 1.090 | 98.6 | 16.6 | 7.34 | 9764 | 6.00 | 56 |
| PHHS | 31.8 | 0.778 → 0.576 | 98.6 | 16.6 | 7.34 | 9764 | 6.00 | 56 |
| Unified | 78.4 | 4.793 → 1.730 | 98.8 | 36.1 | 7.34 | 9764 | 6.00 | 57 |
| AHSL | 54.0 | 1.330 → 0.598 | 404.5 | 25517.1 | 7.33 | 9764 | 1.00 | 60 |

Fit time covers the entire training job. Loss compares the mean first and twelfth update within the eight training windows. Objectives differ across methods. Lower training loss within a method does not establish generalization. Rollout time includes scoring and file output. Selection includes context construction and packing. Prediction covers the model call. Peak is the reported CUDA reserved-memory peak during full evaluation. Distinct counts unique timestamps per decision and the final column counts decisions whose packed timestamps differ from recent, both over the last five steps of 12 rollouts.

![Frequency of selected ages including initial-frame repetitions](01_memory.png)

Each row covers 360 slots. The initial column includes repeated padding. Age zero is the latest generated boundary. Fixed history repeats the initial observation and averages 4.8 distinct timestamps. PHHS uses six distinct timestamps and differs from recent in 56 of 60 decisions, adding about 12.5 ms per step for selection. No fixed-budget learned method needed padding once more than six transitions were available.

**AHSL stopped immediately on all 132 decisions with a candidate.** Its six slots always contained the initial observation, while current state and the pose plan remained available separately. The uncertainty computation still ran, raising mean rollout time from 98.5 to 404.5 seconds (4.1×). The trace establishes the behavior. It does not establish why the stop rule saturated. Check the scale of teacher gains relative to the 0.02 threshold on training data before spending more GPU time on this variant.

## Recommended next experiment

Retain fixed, recent and random controls and prioritize PHHS. Add a control that matches the number of distinct generated views and treatment of the current boundary. This separates learning which observations to retrieve from changing the effective memory budget. Use fresh, recording-group-disjoint episodes and multiple windows per training episode. Choose thresholds on development data, lock the comparison before evaluation and report per-camera results over both the full rollout and the period after warm-up. Keep these six validation episodes out of future tuning and independent confirmation. No follow-up GPU run has been submitted.

The reference images pass through the model’s video autoencoder, which can introduce reconstruction and camera-boundary artifacts. The [dataset audit](../research/REMOTE_DATASET_AUDIT_2026_12_21.md) also found recording groups shared across splits. Conclusions are limited to visual replay under recorded poses on this small sample. The batch does not measure autonomous robot task success or establish performance in unseen recording environments.

## Approved launch

```bash
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 history-20261220a -- python -B -m scripts.experiments.history_batch --execute --source-id dd2c9ca07dd2a772ec25efefb0fb6c2975cabd8c2cd75971b43fa9cb710bb030
```

The user approved this full command on December 23. One RTX 6000 Ada, two PyTorch CPU threads, 24,000 MiB minimum free, maximum 5% utilization. The launcher sampled 48,022 MiB free and 3% utilization. The plan sets a 22,000 MiB peak memory guard, 20 GiB disk reserve and 24 h admission budget. Checks occur at unit boundaries.

Interactive SSH and the BTP helper both returned GPU telemetry. Disk had 2.3 TiB available and RAM had 41 GiB available. The output path was fresh. All 16 episode annotations met the length and camera requirements and all 48 video paths existed. See the [configuration](../../configs/experiments/history_selection.json) for IDs and pinned weights. Fit seed 71, smoke and pilot seed 17, full seeds 17 and 29.

The recorded command, HEAD, GPU, thresholds and artifact location matched the plan. All 43 scoped run.json source hashes including the configuration matched the laptop and the approved source ID. Recorded Python 3.11.0, torch 2.7.1+cu128, diffusers 0.34.0 and transformers 4.57.6. Remote evidence lives under `logs/lakshay-btp/history-20261220a/` with outputs under `artifacts/`. Reconcile inputs.json, settings.json, logs and exit status after execution.

## Earlier preflight and deployment · 2026-12-21

- Laptop HEAD `5e78fe3a779a4e536b82ae35d17fb314f5f9ed27`. Local unit tests ran 29 with 5 skipped and no failures.
- Remote disk had 2.3 TiB available and RAM had 26 GiB available. Multiple GPU queries were in uninterruptible I/O. GPU telemetry recovered on December 23.
- Proposed batch limits are one BF16 GPU, 22,000 MiB peak reserved memory guard, 20 GiB disk reserve and 24 h admission budget. Launch approval followed on December 23.
- Expected weight digests are in the plan. Record the runtime input manifest, package versions, effective settings, device and actual source hashes before interpreting results.
- Scoped checksum preview matched the prior review byte for byte. 13 files matched and all 30 conflicts were absent remotely. The user delegated one-time approval for these 30 conflicts. The guarded apply used review 9859720d36c9e7a3d98a after an identical repeat preview. Verification 7ff4cd2b3c507d6c888c found 0 changes across 43 sources. The December 23 launch was approved separately.

```text
source ID: dd2c9ca07dd2a772ec25efefb0fb6c2975cabd8c2cd75971b43fa9cb710bb030
CONFLICT configs/__init__.py - -> e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
CONFLICT configs/experiments/history_selection.json - -> 23d8b1211a70ed3582b56aff0c160b07bf73e591b597ddd7aa8ca059bfa26d52
CONFLICT configs/world_model.py - -> 11cea80a1a91361b3dd66e95ec2b50d6d162404e1017d16bd8e407f2881513f0
CONFLICT eval/scripts/history_metrics.py - -> 8bef16203cf0240e184d46e413b333f7dee0c8428a9a549cf047a75beaff515f
CONFLICT inference/__init__.py - -> e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
CONFLICT inference/history_replay.py - -> 96ba1f19bc781889ba3cee0550062881e9d7c0750744f53a4776b03929ebba59
CONFLICT inference/replay_baseline.py - -> f00aff41900f27df1b64764804155fba9fb90943b323634810541bbdbbeb4cc9
CONFLICT inference/replay_dynamic_memory.py - -> 06aded19898a8fc98bd90b1b7f10f5487b3b472d662dfd033945958b9b106a7a
CONFLICT models/memory/__init__.py - -> e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
CONFLICT models/memory/dynamic_memory_v1.py - -> 4cb3c7602981bf5a72c8f3f940881123960194bea2b2156bbb74dd0cd096b3a5
CONFLICT models/memory/dynamic_memory_v2.py - -> 46c3bf1486635c2ea21a657d4e3d7b9ada1f787c5e83c0d40c41d5b7a488889b
CONFLICT models/memory/history_selection/__init__.py - -> 64ea5c0eee8382fdfe26860cf995a9ccba7e9b02c6f6a514478e6f9ed564b2c0
CONFLICT models/memory/history_selection/ahsl.py - -> fff774236a68c07daf738790602aca4f8d8e7103d2bbfc93e625a69efb40fee1
CONFLICT models/memory/history_selection/atdr.py - -> 13f56668afa0eafcbd83ccc94adeb683c586f789c5e9883870f5fce76bf7b840
CONFLICT models/memory/history_selection/cadm.py - -> ae46bdb97f9ba0b96a952aed323f72e80a5d57ca1b38096db100df3c478c5dae
CONFLICT models/memory/history_selection/cmsl.py - -> 67341b2ca9356b9c008e8bfa26599882261e4a4622bc33946a17bd824a308f6d
CONFLICT models/memory/history_selection/common.py - -> 18fb595a8785c7f790cbe558d2587905eff192ee07acb00adc2d54ddd5ea31b3
CONFLICT models/memory/history_selection/idar.py - -> 1c6eec28ff1239fe5861a8d909537924e3b76f19704279f28fb293c17b33e9d8
CONFLICT models/memory/history_selection/phhs.py - -> 2fa4036e90703c75b1c6ae90e2d77caecbc1e91cde74af8de26adca727761602
CONFLICT models/memory/history_selection/replay.py - -> 6216f2c3f9489b7405dfb196639cd787065209a21721099645faead7ffa08d96
CONFLICT models/memory/history_selection/simr.py - -> 4967035fc569adb0e2fc44a884c2cbfd162ec9d49effe106431adfc18f481270
CONFLICT models/memory/history_selection/srhs.py - -> 387842ba27a863d3fbee012aa2574bc1ea1111aef0f186c44fcc8b63dba8aa3a
CONFLICT models/memory/history_selection/unified.py - -> 3c390e4d646bd1eee2ff76a634654943a386769dc5d7341e251dfe14737f0ff8
CONFLICT models/memory/history_selection/world_training.py - -> 296f001aa730a776ac23958a3ba812feed8130a4596ad784874353d78849cac7
CONFLICT retrieval/__init__.py - -> e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
CONFLICT retrieval/generate_teacher_pilot.py - -> 45c046152a1c48a4ca1c76f19ddffad7a68bf55effba9450548ffd6d5789b143
CONFLICT scripts/__init__.py - -> f41fa7dfbf71a7c325fed18576c5c009e3ed3f8b0c317893165fa43fa7f4101c
CONFLICT scripts/experiments/history_batch.py - -> 006375d2f940ccdcb4b4eeb8735373f2a2fd390dd986150555f0c7d3ac987abc
CONFLICT training/__init__.py - -> e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
CONFLICT training/history_selection.py - -> 53a619078dad30d530a0ab82f2a56ea404942ead2cad2b7acdbeaa3232583385
43 sources checked; 30 changes; review ID: 9859720d36c9e7a3d98a
```

## Evidence checks · December 24

The remote monitor reported a validated runnable suite, no live session, 174 completed units and exit 0. The downloaded exit code agreed. The status SHA-256 was `89dd9b951ef636503fafbed424aa2b8b8654142e605ef21e69bf565393930906`. The recorded input manifest digest was `1ffe23158f0a5f506f3aa0bba53b9ddd5c794ee3a26ce39d691a7642f1a38bf0`. The input manifest digest, 43 scoped source hashes, configuration, job inventory, HEAD and completed counts agreed with the run records. Effective settings included BF16, 50 diffusion steps, guidance 1 and six history slots.

All 33 completed job catalogs and the hashes of their listed files were checked. The six fitted selectors had distinct hashes and 96 finite loss values each. No checkpoint was deserialized. A read-only remote scan verified 1,422 interaction archives across smoke, pilot and full runs, including timestamps, array shapes, matching reference bytes across methods and MSE recomputed from saved pixels. The remaining metrics use recorded values. Local checks covered the expected per-camera frame and transition rows, finite full-run metrics, diffusion seeds and history indices through the current boundary. Camera alignment was checked by array position and identical references. Physical calibration was unavailable.

Local ignored evidence directories under `remote-results/` are `fetch-w03aZEfC` for logs and process records, `fetch-DCLPLxeP` for JSON results and `fetch-El4dxyHl` for six hash-checked example archives. The full artifact tree remains on the remote host. This is a manually verified BTP experiment. The checks establish internal consistency and do not establish numerical reproducibility.
