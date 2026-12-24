# Experiment 02 — Does PHHS beat simple memory rules on fresh recordings?

**Completed · 2,910/2,910 units · 22 h 52 min 27 s · exit 0.** Batch `phhs-20261224b` completed all 500 full rollouts and all ten smoke and pilot runs. The runner validated all 16 jobs. The analysis below uses only the full evaluation.

**Keep fixed history as the default.** After the six slots filled, PHHS reduced mean squared error (MSE) by 0.56% against recent history. It won 34 of 50 episodes, but the 95% interval for the mean difference includes zero. Fixed history achieved lower MSE than PHHS on 34 of 50 episodes and better mean image fidelity on every camera.

[Experiment 01](01_baseline_smoke.md) found that PHHS beat recent history on all six episodes, while its mean MSE gain over fixed history depended on one episode. This follow-up tests the same idea on fresh recording groups and adds a simple evenly spaced control.

## Primary result · frames 29–48

The primary comparison was PHHS minus recent history after the first seven prediction steps. Recent scored **944.47 MSE** and PHHS **939.17**. Their paired difference was **−5.31** with a 95% bootstrap interval of **[−12.67, +0.94]**. Negative values favor PHHS. The result is compatible with a small benefit or a slight increase in error. It does not establish a reliable average improvement.

| Comparator | Δ MSE | Δ % | 95% interval | PHHS wins / 50 | Median Δ | Leave-one-out means |
|---|---|---|---|---|---|---|
| Fixed | +19.44 | +2.11% | [+6.11, +33.40] | 16 | +16.94 | +16.69 to +22.27 |
| Recent | -5.31 | -0.56% | [-12.67, +0.94] | 34 | -2.95 | -6.75 to -2.66 |
| Random | -8.98 | -0.95% | [-41.05, +12.63] | 18 | +2.87 | -11.78 to +4.13 |
| Spaced | -0.52 | -0.06% | [-10.93, +8.24] | 17 | +3.74 | -1.52 to +2.71 |

Each episode contributes one paired difference after averaging the three cameras, 20 frames and two matched seeds. The interval uses 10,000 paired bootstrap samples of 50 episodes, NumPy default_rng seed 20261224 and percentile endpoints. Percentages divide the mean difference by the comparator mean. A win is strictly lower episode MSE. There were no ties. The last column gives the range of estimates obtained by leaving out one episode at a time. Only the comparison with recent was primary. All other comparisons are exploratory, without adjustment for multiple testing.

![Late-frame paired differences ranked by episode and confidence intervals against four controls](02_pairs.png)

- **Sensitivity.** Removing any single episode leaves the average change against recent negative. The two seed-specific means differ considerably, −9.05 for seed 17 and −1.57 for seed 29. A consistent direction under single-episode removal can coexist with an interval crossing zero when many episodes are resampled together.
- **Spaced history.** PHHS is only 0.52 MSE lower on average and loses 33 of 50 episodes. Its median difference is positive. There is little evidence here that learning improves on deterministic spacing.
- **Random history.** PHHS wins only 18 episodes. A few large gains outweigh more frequent losses. Dropping one episode can reverse the mean. The random strategy uses the same two seeded selection schedules across episodes, limiting conclusions about random sampling generally.
- **Fixed history.** The direction is consistent across leave-one-out estimates. Fixed retains the initial observation and excludes the latest endpoint from history. PHHS usually repeats the current observation in a history slot. This comparison changes several properties together and cannot identify which property matters.

### Image quality and motion after warm-up

| History | MSE ↓ | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | RGB Δ error ↓ | Flow error ↓ |
|---|---|---|---|---|---|---|
| Fixed | 919.73 | 20.888 | 0.76240 | 0.16772 | 9.0528 | 1.3756 |
| Recent | 944.47 | 20.705 | 0.75619 | 0.17281 | 9.0224 | 1.3662 |
| Random | 948.15 | 20.777 | 0.75880 | 0.17042 | 9.0208 | 1.3667 |
| Spaced | 939.69 | 20.775 | 0.75843 | 0.17084 | 9.0181 | 1.3642 |
| PHHS | 939.17 | 20.749 | 0.75758 | 0.17171 | 9.0294 | 1.3671 |

Against recent, PHHS improved mean PSNR by 0.044 dB, SSIM by 0.00139 and LPIPS by 0.00110 in the favorable direction. These small secondary effects have paired intervals excluding zero in the [statistical table](02_paired_metrics.csv). Spaced has the lowest mean error for adjacent RGB changes and Farnebäck optical flow. Fixed leads on all four image metrics. The temporal measures compare changes in decoded pixels and do not demonstrate physical consistency.

### Which camera accounts for the difference?

| View | Fixed | Recent | Random | Spaced | PHHS | Δ vs recent | 95% interval | Wins |
|---|---|---|---|---|---|---|---|---|
| Exterior 1 | 630.82 | 645.58 | 646.25 | 644.98 | 638.97 | -6.60 | [-13.46, -1.12] | 36 |
| Exterior 2 | 608.32 | 639.25 | 618.84 | 629.04 | 629.04 | -10.21 | [-22.80, -2.26] | 36 |
| Wrist | 1520.04 | 1548.59 | 1579.35 | 1545.04 | 1549.49 | +0.89 | [-10.67, +13.38] | 29 |

Rows show MSE. The exterior cameras favor PHHS over recent on 36 episodes each. The wrist view has much higher error and little mean change. All three camera means favor fixed over PHHS. The same trajectory supplies all three views, so they are not independent trials. Camera labels follow the [audited processing order](../research/REMOTE_DATASET_AUDIT_2026_12_21.md).

### Matched examples

![Frame 48 at seed 29 for the largest PHHS improvement and deterioration against recent](02_examples.png)

The rows show the largest gain and largest loss in episode MSE against recent. Both use frame 48 and seed 29, with the camera contributing most to the episode difference. These selected extremes illustrate failure modes. The numbers beneath the images are single-frame MSE.

- **78399, exterior 2.** PHHS reduces the error near the robot and tabletop compared with recent history. Fixed and spaced are closer to the reconstructed reference in this frame. The episode-level PHHS improvement over recent averages 135.20 MSE across cameras and seeds.
- **66599, wrist.** The dark foreground and bright background occupy different areas in the predictions and reference. PHHS loses 65.46 MSE on the episode average. In the wrist view its late-frame difference against recent changes from −206.10 at seed 17 to +596.92 at seed 29. A single seed would give a misleading impression.

## Error over time and complete rollouts

| History | 1–8 | 1–24 | 1–28 | 29–48 | 1–48 |
|---|---|---|---|---|---|
| Fixed | 153.16 | 415.12 | 458.43 | 919.73 | 650.64 |
| Recent | 153.75 | 417.59 | 461.66 | 944.47 | 662.83 |
| Random | 153.75 | 417.59 | 461.66 | 948.15 | 664.36 |
| Spaced | 153.75 | 417.59 | 461.66 | 939.69 | 660.84 |
| PHHS | 153.75 | 417.59 | 461.66 | 939.17 | 660.62 |

The table reports MSE by frame range. Through frame 28, recent, random, spaced and PHHS all selected the same available transitions and had identical frame-level image metrics. All 2,100 expected cache hits matched the recent archive bytes. **No cached steps enter the primary window.** Fixed uses different history from early in the rollout. Later errors can reflect drift that accumulated before frame 29.

![Mean four-frame paired MSE differences against recent and fixed, with pointwise 95% intervals](02_error.png)

The dotted line marks the last warm-up frame. Each point covers four new frames. The panels have different vertical scales. The shared warm-up is not an independent replication. After warm-up, PHHS has lower mean MSE than recent in each four-frame block, and higher mean MSE than fixed in each block.

### All 48 frames

| History | MSE ↓ | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | RGB Δ error ↓ | Flow error ↓ |
|---|---|---|---|---|---|---|
| Fixed | 650.64 | 23.504 | 0.80658 | 0.12601 | 8.1828 | 1.2539 |
| Recent | 662.83 | 23.411 | 0.80361 | 0.12864 | 8.1517 | 1.2461 |
| Random | 664.36 | 23.441 | 0.80469 | 0.12765 | 8.1510 | 1.2463 |
| Spaced | 660.84 | 23.440 | 0.80454 | 0.12783 | 8.1498 | 1.2452 |
| PHHS | 660.62 | 23.429 | 0.80418 | 0.12819 | 8.1546 | 1.2465 |

Across the full rollout, PHHS minus fixed MSE is +9.98 (+1.53%, interval [+4.22, +16.01]). PHHS wins 13 of 50 episodes. Compared with recent the difference is −2.21 (−0.33%, interval [−5.28, +0.39]). The common 28-frame prefix dilutes the late difference by a factor of 20/48. Metrics use reconstructed references. Temporal rows are assigned to the later frame, so the late window includes the transition from frame 28 to 29.

## What the selector and caches did

| History | s/rollout | Hits / 1,200 | Selection ms/step | Miss s/step | Age (frames) | Latest included |
|---|---|---|---|---|---|---|
| Fixed | 99.01 | 0 | 4.07 | 7.385 | 22.67 | 0.0% |
| Recent | 98.82 | 0 | 4.06 | 7.376 | 10.00 | 100.0% |
| Random | 45.95 | 700 | 3.41 | 7.327 | 16.20 | 70.0% |
| Spaced | 45.90 | 700 | 3.44 | 7.320 | 16.00 | 100.0% |
| PHHS | 45.96 | 700 | 14.06 | 7.308 | 13.98 | 84.6% |

Rollout time includes scoring and output. Selection includes context construction and packing. Miss time covers prediction on uncached steps. Age is the mean number of frames since the six stored observations, including initial repetitions. Latest is the share of the last 500 decisions per method containing the current endpoint. The current state is also supplied separately to all methods.

PHHS used the latest endpoint 423 times out of 500 and chose exactly the recent set 73 times. Its typical history was older than recent and younger than spaced. It costs about 10 ms more per selection than recent. The shorter recorded wall time comes from reuse of the warm-up, not faster PHHS inference.

Training took 13 h 13 min 56 s. Mean training loss fell from 0.6946 to 0.5699 across 12 epochs. All 200 teacher files contained 34 finite five-horizon loss vectors. No additional GPU jobs were needed for analysis. The full evaluation skipped 35% of its 6,000 nominal prediction calls. At the measured recent-history miss time, that represents roughly 4.3 hours of prediction work. This is an estimate, not a timed uncached rerun. The highest recorded reserved CUDA memory was 8,086 MiB.

## Recommendation

Keep the original fixed schedule for normal use. Before increasing the training set again, isolate the effect of retaining the initial view and repeating the current endpoint. Compare fixed, spaced and PHHS with the same initial slots and the same rule for excluding the current endpoint, then compare a version with no initial anchor. Use a fresh development cohort and keep these 50 episodes out of tuning. The present results do not isolate the effect of more training data because the validation groups changed too.

## Evidence and exports

- [Paired statistics](02_paired_metrics.csv) contains comparator and PHHS means, sample SDs, uncertainty intervals, episode differences, wins and leave-one-out ranges by metric, camera and window. Percentages are omitted for PSNR.
- [Rollout data](02_rollouts.csv) contains 7,500 rows covering 500 rollouts × three cameras × five windows. Selection time, cache hits and duration are rollout-level fields repeated for each camera and window. Count them once per episode, seed and method.
- The live monitor and downloaded exit record agreed. The run started December 23 at 21:22:48 UTC and finished December 24 at 20:15:18 UTC. Runtime above uses the runner's measured interval. Status SHA-256 was `01e35d8df9587f654f6a425d9c45c1e2daf16a39dd8e8aa6a45a20a27a143733`. Recorded command, GPU limits, source identity, configuration, input digest and planned job counts matched the approved records.
- The read-only remote check verified all 16 catalogs and their listed hashes. Across 6,100 archives it checked timestamps, episode and step IDs, shape, reference equality across methods and recomputed MSE from saved pixels. Other measures use recorded scores. The full comparison includes 72,000 camera frames and 70,500 adjacent-frame transitions. No checkpoint was deserialized. These checks establish internal consistency, not independent numerical reproduction.
- Ignored local evidence under `remote-results/` includes `fetch-tWbjFFQY` for JSON, `fetch-r5qaVIrm` for logs and process records and `fetch-7FcZfTNx` for eight hash-checked examples. Full archives remain on the remote system.

## Design locked before launch

- **Sample.** The [dataset audit](../research/REMOTE_DATASET_AUDIT_2026_12_21.md) found that train and validation labels cross recording groups. We used building, collector ID and date as a session proxy. The [specification](../../configs/experiments/phhs_followup.json) records one hash per selected episode. The 100 training episodes span 46 recording groups. Each of the 50 evaluation episodes, the smoke check and the pilot has its own group. None of those 52 groups occurs in training. All groups seen in Experiment 01 were excluded. These are fresh validation examples for this comparison. Prior exposure by the frozen model or unrelated historical experiments is unknown.
- **Selection.** Python random seed 20261224 shuffled validation candidates 99–95599 in increments of 100, then training candidates 0–15671. Keep original split membership, skip missing annotations, audited suspect IDs 5071 and 11403 and incomplete records. Require nonblank first instruction, three available views and at least 77 training or 49 validation frames. Select the first eligible validation episode per unused group. Training allows at most five episodes per remaining group. Two CPU workers verified camera order, minimum annotated length and first-frame dimensions for all 456 videos. This checks the chosen inputs without certifying every decoded frame. Runtime rehashes the statistics, annotations and videos against input ID `14704e804ab6d8287eeb1606abe35ca1ef32779e6b94b52330a63fca87689655` and checks five pinned weights.
- **Fit.** Freeze Ctrl-World. Train PHHS on 100 episodes with two disjoint windows each, frames 0–36 and 40–76 inclusive. Each window has eight completed transitions, a five-pose plan and target frames 32–36 or 72–76. Use window-relative timestamps and pooled 48-D visual features, 7-D endpoint pose proxies and a [5, 11520] latent target. Seed 71 initializes the selector and a separate shuffle generator. Window seeds 71–270 follow episode and offset order. Shuffle the 200 windows each epoch, reuse per-window teacher losses, and run 12 epochs of Adam at 0.001 with gradient norm clip 1. The original configuration retains sequential updates on one window per episode.
- **Comparison.** Fixed repeats the initial view and uses historical offsets. Recent takes the latest six transitions. Random samples without replacement. Spaced uses six evenly spaced indices from the first to latest completed transition, including both endpoints. PHHS learns which transitions help at different future horizons. All receive the same current state, recorded poses, text and diffusion seeds. The four nonhistorical rules share six distinct generated slots after warm-up. Spaced and recent always include the latest endpoint, while PHHS and random may omit it. Report that frequency to distinguish recency from retrieval quality.
- **Stages.** Smoke on 7099 runs eight steps, enough for one decision with seven candidates. Pilot on 35699 runs 12 steps. Both use seed 17. The full stage uses 50 other episodes × seeds 17 and 29 × five methods = 500 rollouts. Each predicts 48 new frames across three cameras. The monitor counts 2,400 optimizer steps plus 510 rollouts. These 2,910 units have very different durations. The first epoch populates teacher caches and should take substantially longer than later epochs.

## What the caches change

**Teacher supervision.** For each training window the first update scores the empty set and 33 candidate additions along the greedy teacher path. The trainer saves five horizon losses per set under `fit-phhs/teacher/` and releases the full rollout tensors. The remaining 11 epochs use these values. The previous implementation already reused predictions in memory. The new format reduces retained GPU memory and preserves completed supervision if fitting is interrupted. It does not remove the initial 6,800 frozen-model calls. Only a separately approved resume with a pinned status digest can import interrupted-fit records. Source, input, config, file and feature checks must agree. Optimizer steps replay from initialization.

**Shared warm-up.** In full evaluation, recent history can populate up to 700 in-memory entries covering the first seven four-frame steps for each episode and seed. Random, spaced and PHHS independently choose history. Reuse requires matching episode, seed, step, text, ordered indices and exact tensor fingerprints for conditioning, current state, history and reference. Hits copy compressed predictions and references and restore the generated endpoint. The baseline, smoke and pilot remain uncached. Steps after frame 28 always run separately. At most 2,100 of 6,000 full evaluation calls can be avoided. The cache lives in one worker and is empty after restart.

**Timing.** Experiment 01 suggests roughly 13 hours for first-pass supervision and 14 hours for full evaluation without prefix sharing. At about 7.34 seconds per prediction, maximum reuse saves roughly 4.3 hours before overhead. The estimated 23–28 hours is a planning range. Use recorded hits, inference times on misses and end-to-end wall time for actual savings. A warm-up hit is shared output and cannot independently confirm numerical reproducibility. Keep GPU work serial.

## Analysis plan

Primary comparison is PHHS minus recent MSE over frames 29–48. Also report paired differences against spaced, random and fixed on these frames and at cumulative 8, 24 and 48 frames. Average equally across camera frames and then seeds within each episode. Bootstrap paired episode differences across 50 groups with seed 20261224 and 10,000 resamples. Report 95% percentile intervals, episode wins, leave-one-out sensitivity and each camera separately. Treat secondary comparisons as exploratory. Keep fixed as the deployment reference and check PSNR, SSIM, LPIPS, RGB changes, flow, latency and memory before recommending a change.

Compare history indices and errors through frame 28 among the four rules using the same candidate pool. Report cache hits separately from independent predictions. Investigate unexpected differences on misses. Use the inherited VAE reconstruction reference, recorded pose conditioning and decoder. Reconstruction artifacts, earlier training exposure and session proxies limit generalization. Comparing Experiment 01 directly with Experiment 02 cannot isolate the effect of changing training because the evaluation sample changes too.

## Execution record

Prepared from laptop HEAD `5e78fe3a779a4e536b82ae35d17fb314f5f9ed27` plus local changes. Scoped review `3aab58f56f16bbbd4990` covers 43 paths, one addition and four updates, no conflicts. The user approved that review and separately approved the exact GPU command. The preview matched on repeat. Post-transfer review `582cf3b7535266f93c75` found zero differences. Recorded HEAD, 43 scoped hashes including the config, output path, argv and GPU thresholds matched the approval. Python 3.11.0, torch 2.7.1+cu128, transformers 4.57.6 and diffusers 0.34.0 were recorded. GPU 0 had 47,910 MiB free at 0% utilization at admission. The original history plan is selected when the follow-up flag is omitted.

Local tests passed with one CUDA-only skip. A synthetic CPU comparison found identical training losses and parameters with and without cached teacher losses and zero teacher calls on verified reload. Synthetic replay reused seven matching steps, recomputed the eighth and missed on a seed change. These tests do not measure GPU performance.

The command below records the one-time submission. Use only the status command to check progress.

```bash
python3 -m scripts.experiments.history_batch --phhs-followup
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 phhs-20261224b -- python -B -m scripts.experiments.history_batch --phhs-followup --execute --source-id 469a2aed8d7d43043efb794446fae3ed914c902a69ab4b6a8549e7baa2a84f7d
scripts/check_history.sh --batch phhs-20261224b
```

One BF16 GPU, two PyTorch threads, 24,000 MiB minimum free and 5% maximum utilization at launch. The existing runner checks 22,000 MiB peak reserved, 20 GiB disk reserve and 36 hours at unit boundaries. These checks are not hard OS limits. Review the remote run.json, artifacts/status.json, inputs.json, settings.json and catalog hashes under `logs/lakshay-btp/phhs-20261224b/`. Require exit 0 and validate paired coverage before reporting findings.
