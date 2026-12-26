# Experiment 04 — Which generated views should survive?

**Completed · exit 0 · corrected run `eviction-20261226b`.** The [specification](../../configs/experiments/history_eviction.json) reuses the [Experiment 03 cohort](03_history_anchors.md) after seeing its results. No fresh-group claim. Use 15 validation episodes in ten recording groups, seeds 17, 29 and 43, 12 interactions each. The inherited input digest is `1aba021ef2f56835d68dd1623ba2ef56b58e71ac9df233d64179aec9f139ac4c`. The same 469 files and five pinned model weights are checked at execution. No fitting or teacher import.

## Results

**Visual eviction met the prespecified H4 rule on this reused cohort.** Compared with FIFO it lowered late MSE by 7.93 (0.90%, paired 95% interval −17.73 to −0.51) and increased mean pairwise LPIPS within the bank by 0.0358 (16.5%, interval +0.0225 to +0.0534). Keep fixed history as the practical reference. Visual had 9.62 higher late MSE than fixed (−2.89 to +23.19).

| Policy | MSE 33–48 ↓ | MSE 1–48 ↓ | PSNR ↑ | SSIM ↑ | Prediction LPIPS ↓ | Bank LPIPS ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 865.96 | 632.07 | 20.226 | 0.7519 | 0.1673 | — |
| FIFO | 883.51 | 638.76 | 20.114 | 0.7476 | 0.1690 | 0.2166 |
| Visual | 875.58 | 636.12 | 20.170 | 0.7497 | 0.1675 | 0.2524 |

Except for full MSE, scores cover frames 33–48 or the four corresponding memory reads. All 15 episodes gained diversity. Only 7 improved late MSE, with a median change of +0.36. Six of ten group means improved. The largest gains were episodes 59299 (−44.81) and 20099 (−37.55). Leaving out each group in turn gave −10.54 to −5.29. Seed-specific differences were −9.95, −3.60 and −10.23 for 17, 29 and 43. The interval narrowly excludes zero, and the effect varies across episodes.

| Camera | FIFO MSE | Visual MSE | Difference (95% interval) |
| --- | ---: | ---: | ---: |
| Exterior 1 | 710.91 | 706.11 | −4.80 (−13.86 to +4.26) |
| Exterior 2 | 482.81 | 481.77 | −1.04 (−7.10 to +4.58) |
| Wrist | 1456.81 | 1438.87 | −17.94 (−40.36 to −0.93) |

The wrist accounted for most of the mean reduction. Camera comparisons are secondary. This study weights episodes equally. Experiment 03 weighted groups equally, explaining the different fixed-history summary on the same cohort.

### What changed in memory

At the first overflow, visual and FIFO saw identical histories and evicted different timestamps in 31 of 45 pairs. Visual retained frame 4 through the last read in 21 pairs. Average slot age rose from 14.00 to 18.75 frames and timestamp span rose from 20.00 to 27.53. On identical training streams the policies evicted different timestamps in 14 of 15 overflow decisions and mean bank LPIPS rose from 0.2311 to 0.2620.

Both bounded arms used 138,408 logical bytes for six slots plus 23,068 each for initial and current, totaling 184,544. All three full jobs peaked at 8,076 MiB reserved. FIFO and visual averaged 0.46 and 0.91 ms per write and 100.05 and 100.14 seconds per rollout including evaluation. Fixed averaged 97.93 seconds.

I inspected frames 4 and 48 for the two largest single-seed losses. In 28499 at seed 29 (+46.3), exterior 1 shows the purple cup on its side in both predictions at frame 48, while the reference shows it upright. In 61999 at seed 17 (+27.7), visual retained frames 4–20 plus 40 for the last read. In exterior 2 both methods still show the gripper approaching the orange object. Neither example establishes that stale memories caused the loss.

**Next comparison.** Test whether the benefit survives with two fixed initial slots and four generated slots. Compare visual with FIFO within that capacity. Retaining old views changes age as well as content, so this result alone cannot identify which helped. No follow-up run has been launched.

### Evidence and reproduction

The corrected process ended after 14,178 seconds with 141/141 units complete. Terminal status SHA-256 was `8b50cbbc564488bfaa14744ed80449e7d8da34a8ea9974d7ddc9f64f1a4e53ec`. The local analysis verified the exit record, configuration, input manifest, scoped sources, nine catalogs and downloaded metrics. CPU audit `eviction-audit-20261227a` exited 0 after checking catalog entries including 1,683 archives. Reference hashes matched across all three arms in 561 blocks. FIFO and visual prediction hashes matched in all 376 common-prefix blocks including smoke and pilot. All 135 evaluation rollouts were included, with the six planned checks excluded.

The [rollout table](04_rollouts.csv) uses metric suffixes for first frame through 48. Blank fields are inapplicable. The [write table](04_writes.csv) records the four overflows that affect measured predictions per bounded rollout. Each row gives the offered and evicted timestamps, resulting chronological bank and visual minimum distance where applicable.

Reproduce the primary estimate from the repository root. Only the ten evaluation groups enter the bootstrap. Each draw retains all episodes of every sampled group, including multiplicity.

```python
import csv
import numpy as np
from collections import defaultdict

pairs = defaultdict(dict)
with open("docs/history_selection/04_rollouts.csv") as stream:
    for row in csv.DictReader(stream):
        key = row["group"], row["episode"], row["seed"]
        pairs[key][row["arm"]] = float(row["mse33"])
groups = defaultdict(list)
for (group, episode, seed), values in pairs.items():
    groups[group].append(values["visual"] - values["fifo"])
assert len(groups) == 10 and len(pairs) == 45
draws = np.random.default_rng(20261226).choice(sorted(groups), (10000, 10))
means = [np.mean([x for g in draw for x in groups[g]]) for draw in draws]
print(np.mean([x for xs in groups.values() for x in xs]), np.percentile(means, [2.5, 97.5]))
```

## Design

Follow [H4](../hypotheses/H4.md) with the [frozen replay protocol](METHOD.md). Run original fixed history separately for context. For FIFO and visual, keep one initial observation for left padding, the current observation and at most six strictly older generated endpoints. Read oldest first, then predict, then offer the outgoing current if its timestamp is positive. Never offer reference frames. Each slot carries a latent [1, 4, 72, 40] and seven pose values. The denoiser sees [1, 6, 4, 72, 40] plus current and the five-pose plan. Report logical tensor bytes for initial, bank and current separately from peak CUDA reservation.

FIFO removes the oldest. Visual pools each camera to 4 × 2 × 2 in FP32 and averages half cosine distance equally across cameras (epsilon 1e-8, two zero vectors have zero distance). From seven candidates remove the oldest endpoint participating in a minimum-distance pair. Check paired input and prediction hashes through frame 32. The first overflow offers frame 28 after predicting 29–32. Only frames 33–48 can reflect divergent writes. An outlier or hallucination may survive for many steps.

**Temporal control.** Every gap in the first seven timestamps is four. Removing the oldest restores six evenly spaced timestamps, so induction gives FIFO forever. Verify this on identical training streams and omit duplicate diffusion. A distinct spacing control requires a separately specified tie rule. This design cannot isolate content from spacing. Pose, dense writes and fixed-anchor banks are deferred.

## Checks and analysis

Before smoke generation, compare all three writes on the first 37 frames of five pinned training examples with seed 17. Use raw RGB for training pairwise LPIPS and generated decoded endpoints for evaluation. Check retained timestamps and diversity after overflow. This automated check does not establish occlusion labels or validate pause and revisit strata. Reserve those for qualitative follow-up. Smoke on 7099 for nine steps and pilot on 35699 for twelve, both seed 17. Require each stage's visual comparison before advancing. Exclude these six checks from the 135 evaluation rollouts.

Primary outcome is visual minus FIFO MSE on novel frames 33–48, averaging cameras and seeds within episode and weighting episodes equally. Report episode wins, group counts, leave-one-group-out means and a 95% paired percentile interval (10,000 recording-group resamples with replacement, NumPy default_rng seed 20261226, keeping all episodes per sampled group). Require complete pairs. Support the hypothesis only if the upper bound is below zero and mean late bank diversity rises. Measure diversity by averaging LPIPS over 15 unordered pairs per camera per read at steps 8–11. Report wrist separately, plus all-frame MSE, PSNR, SSIM, LPIPS, ages, span, evictions, latency and memory. Check stale artifacts in large losses. Recorded-pose replay cannot establish task success.

## Manual run record

CPU preflight `eviction-inputs-20261226a` matched 469 hashes and found the output path unused. Estimate four hours and about 7 GiB of artifacts. Allow eight hours at unit boundaries, two PyTorch threads, one BF16 GPU, 22,000 MiB reserved guard and 20 GiB disk reserve. The runner supplies the output directory. The launch command below is a historical record. Use the last command for status.

```bash
python3 -m scripts.experiments.history_batch --eviction-study
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 eviction-20261226a -- python -B -m scripts.experiments.history_batch --eviction-study --execute --source-id 619120c4701111d6570cff36088a720e7d0dfd99ad26ec1382e47bb6efeacb81
scripts/check_history.sh --batch eviction-20261226a --details
```

Reconcile run.json, source hashes, effective settings, input hashes, terminal status, exit code and artifact catalogs before interpreting results.

The operator approved preview `d0b0ac428d61626a1611`, separately approved creation of the missing eviction specification, and authorized the GPU command and limits above. The identical repeat preview was applied. Verification `1bb5bc486f5de95c0a13` found zero differences. Local checks passed (107 tests passed, one CUDA skip, shell syntax clean).

Submitted once on 2026-12-26 at 08:48:37 UTC (14:18:37 IST). Admission reported 48,317 MiB free and 0% utilization on GPU 0. The downloaded run.json matched commit `b3b83156c062b3da5ed4cad4af7cde3db6c8d986`, all 45 scoped hashes, command, GPU limits and output under `logs/lakshay-btp/eviction-20261226a/artifacts/`. Runtime versions include torch 2.7.1+cu128, diffusers 0.34.0 and transformers 4.57.6. The monitor observed PID 37790 in detached tmux.

At 210 seconds the worker had matched the effective configuration and input digest, completed the five automated training-prefix checks and begun baseline smoke diffusion. No terminal result was available at that check.

## Recovery after the FIFO pilot

The first attempt exited 1 after 604 seconds. Terminal status SHA-256 was `6dd629d6607726ef3a3ba2e13fe934e204c3addf40c994cf2e95e2945ece5c3e`. All three smoke checks and the baseline pilot completed. The FIFO pilot failed in pose diagnostics because the code used absolute endpoint IDs to index the bounded bank. No evaluation rollouts started.

The correction keeps local slots for pose lookup and emits absolute IDs only in the diagnostic output. A 12-step regression reproduced the error and now passes for FIFO and visual with time-varying poses. The changed source requires a fresh batch with all 141 rollouts. Preserve the original evidence. The cohort, seeds, policies and limits are unchanged. CPU preflight `eviction-inputs-20261226b` matched all 469 files.

The operator approved sync review `cc7f49cd865c48bbdcdf` and separately approved the fresh GPU command below. The repeated preview matched. Verification `b80462500c3ee4d5df02` found no differences across 45 sources. Local checks passed with 107 tests, one CUDA skip and clean shell syntax.

Submitted once at 11:34:04 UTC on December 26 (17:04:04 IST). Admission reported 48,328 MiB free and 0% utilization on GPU 0. The downloaded run.json matched commit `8e683f479c1b55eb853ea6d31c307b31af824d75`, all scoped hashes, command, output path and GPU limits. The recorded versions were torch 2.7.1+cu128, diffusers 0.34.0 and transformers 4.57.6. The first command records the launch. Use the second to check progress.

```bash
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 eviction-20261226b -- python -B -m scripts.experiments.history_batch --eviction-study --execute --source-id 959558d5a36eb00ba1f2a966b46b3193e0f8fd07781f66030153561cac1ad61f
scripts/check_history.sh --batch eviction-20261226b --details
```

At 735 seconds all three smoke checks and all three pilots were marked complete. Both bounded policies reached step 12 and the common-prefix check passed. Full baseline evaluation was running. No terminal exit status or final comparisons were available.
