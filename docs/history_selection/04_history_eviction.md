# Experiment 04 — Which generated views should survive?

**Full evaluation started · corrected run `eviction-20261226b`.** The [specification](../../configs/experiments/history_eviction.json) reuses the [Experiment 03 cohort](03_history_anchors.md) after seeing its results. No fresh-group claim. Use 15 validation episodes in ten recording groups, seeds 17, 29 and 43, 12 interactions each. The inherited input digest is `1aba021ef2f56835d68dd1623ba2ef56b58e71ac9df233d64179aec9f139ac4c`. The same 469 files and five pinned model weights are checked at execution. No fitting or teacher import.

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
