# Experiment 03 — Does an initial view prevent drift?

**Completed · `anchors-20261225a` · exit 0.** This manual history batch follows [Experiment 02](02_phhs_followup.md), where PHHS had 2.11% higher late-frame MSE than fixed history. Fixed history kept two copies of the initial observation and never repeated the latest generated endpoint. Both details could matter when predicted images accumulate errors.

## Results

**Two initial slots lowered late MSE by 1.38%** across the eight matched conditions, from 872.24 to 860.16. The paired difference was −12.07 (95% group bootstrap interval −27.63 to −1.10). Keep fixed history as the reference. Its mean was lowest, and anchored PHHS without repetition scored 9.03 higher than fixed (−1.00 to +20.31). The results support retaining the initial view in this replay setting. They leave open whether it slows drift or improves predictions earlier in the rollout.

| History | Initial slots | Repeat current | MSE 1–48 | 29–48 | 33–48 |
| --- | ---: | --- | ---: | ---: | ---: |
| Fixed | 2 | No | 627.61 | 846.96 | 852.92 |
| Spaced | 0 | No | 632.09 | 856.27 | 862.47 |
| Spaced | 0 | Yes | 640.54 | 875.83 | 884.81 |
| Spaced | 2 | No | 629.65 | 850.56 | 856.45 |
| Spaced | 2 | Yes | 631.01 | 854.17 | 859.64 |
| PHHS | 0 | No | 633.56 | 859.79 | 866.87 |
| PHHS | 0 | Yes | 637.30 | 868.06 | 874.80 |
| PHHS | 2 | No | 631.70 | 855.51 | 861.95 |
| PHHS | 2 | Yes | 631.71 | 856.16 | 862.61 |

Seven groups improved. The median change was −2.29. Leaving out one group at a time gave means from −13.85 to −5.15, with the weakest gain when omitting 848e34bd. Seed-specific changes were −3.26 (17), −26.98 (29) and −5.98 (43). Ten groups provide limited precision.

| Group hash prefix | Two minus zero, MSE 33–48 |
| --- | ---: |
| 0540865d | −0.80 |
| 07ddfe76 | −3.76 |
| 3c247aa8 | +2.41 |
| 5075f023 | +3.94 |
| 64b42f1c | +3.52 |
| 67d9f163 | −19.15 |
| 7aa922b1 | −19.88 |
| 848e34bd | −74.40 |
| c479410a | −11.78 |
| cdc9308f | −0.82 |

Repeating current raised late MSE by 8.53 (−18.19 to +34.41). Anchors helped more with repetition (spaced −25.17, PHHS −12.19) than without (−6.01 and −4.92). PHHS minus spaced was +4.40 without anchors or repetition, −10.01 with repetition alone, +5.50 with anchors alone and +2.97 with both. These secondary comparisons are exploratory.

Anchors reduced late MSE by 6.48, 7.77 and 21.97 on cameras 0, 1 and 2. PSNR rose 0.073 dB and SSIM rose 0.0032. LPIPS fell 0.0012, temporal difference error fell 0.050 and flow difference fell 0.0105. Mean slot age increased by 6.17 frames. Mean rollout time increased by 0.09 seconds against roughly 99 seconds per rollout. Each full job reported 8,076 MiB peak.

The [405 rollout rows](03_rollouts.csv) include all planned evaluation cells. Numeric metric suffixes give first frame through frame 48. Age averages the six slot ages at steps 8–11. Bootstrap draws used NumPy default_rng(20261225) with sorted group hashes and paired resampling of ten groups per draw. The 18 smoke and pilot checks were excluded as planned.

## Comparison fixed before launch

Keep Ctrl-World frozen. Give the model six history slots, the current image and the same five recorded poses. The primary question is whether dedicating two of those six slots to the initial observation reduces MSE in frames 33–48. We compare the following eight conditions and retain the historical baseline as a ninth reference.

| Choice of older observations | Initial slots | Current endpoint excluded | Current endpoint repeated once |
| --- | ---: | --- | --- |
| Even spacing | 0 | spaced_0_past | spaced_0_repeat |
| Even spacing | 2 | spaced_2_past | spaced_2_repeat |
| PHHS | 0 | phhs_0_past | phhs_0_repeat |
| PHHS | 2 | phhs_2_past | phhs_2_repeat |

Each rule selects strictly older generated endpoints. The repeat condition appends the current endpoint after selection and gives the older observations one fewer slot. The selector still receives the current query and pose plan. During warm-up, unused positions repeat the initial view. Diagnostics distinguish that padding from the requested anchors. The historical baseline keeps two initial slots and uses four fixed offsets. Even spacing spans all eligible older endpoints. These changes trade available slots for specific observations, so they cannot isolate image content from the loss of capacity.

All eight variants preserve the [existing representation](METHOD.md). PHHS ranks 48-dimensional pooled views and 7-dimensional pose proxies. The denoiser receives unpooled history of shape [1, 6, 4, 72, 40]. No new channels or training objective were added. At step 8, seven strictly older transitions are available for a maximum of six slots. Frames 33–48 therefore cover four decisions with real competition in every variant. Report frames 1–48 and 29–48 separately for context. Early history differences can propagate into the primary window.

## Data and reuse

The [specification](../../configs/experiments/history_anchors.json) pins the [Experiment 02 parent](../../configs/experiments/phhs_followup.json). We shuffled the original DROID validation IDs (99 through 95599, stride 100) with Python seed 20261225. We excluded the four audited incomplete IDs, missing annotations, blank first instructions, fewer than 49 frames, missing camera triplets and all recording groups used in Experiments 01 or 02. The group key hashes building, collector ID and recording date. This is a session proxy, not evidence that the world model has never seen the recording.

Only **15 eligible episodes in 10 fresh groups** remained. Use all 15 with seeds 17, 29 and 43 for 405 full rollouts. Reuse 7099 for nine-step smoke checks and 35699 for twelve-step pilots, both with seed 17. These 18 checks do not enter the analysis. All 51 evaluation and check videos passed camera-path, frame-count and first-frame shape checks. The pinned digest covers 469 files including the prior fit inputs.

One PHHS selector is fitted for all four learned conditions. Use the same 100 training episodes, 200 windows and 2,400 shuffled updates as Experiment 02. Import only the 200 verified JSON teacher-loss tables from the completed run. Check its pinned status, exit, input manifest, fit configuration, weights, table digests and per-window feature identity before using the scores. No previous selector checkpoint is imported. Compare the refitted selector hash with the earlier hash after fitting. A difference would limit cross-run interpretation. Replaying the optimizer does not guarantee bitwise equality.

Disable replay prefix caching so each condition pays its own inference cost. The controller tracks 2,400 optimizer updates and 423 rollouts, for 2,823 units of unequal duration. Estimate 12–14 hours from the prior uncached timings. Two PyTorch threads, one BF16 GPU, 24,000 MiB minimum free, 5% maximum utilization at launch, 22,000 MiB peak reserved guard, 20 GiB free disk reserve and 18 hours at unit boundaries.

## Analysis plan

Compute per-rollout MSE across cameras and novel frames, average the three seeds per episode and then average episodes within a group. Weight all ten groups equally. For each group, contrast two anchors minus zero anchors, averaging the four matched rule and endpoint combinations equally. Negative differences favor anchors. Use paired percentile bootstrap intervals over groups with 10,000 draws and seed 20261225. Report wins, median, leave-one-group-out sensitivity, seed sensitivity and the individual group contrasts. Require complete matched cells and disclose any exclusions.

Secondary contrasts are repeat minus past, PHHS minus spaced within each condition, and anchored PHHS excluding current minus the historical baseline. Check interactions, per-camera differences, PSNR, SSIM, LPIPS, temporal errors, selection ages, latency and memory. Verify initial counts, chronological packing, exact current inclusion, matched reference hashes and no future selection. Interpret this as a small development study of recorded-pose video replay. Do not infer autonomous task performance.

## Run record

Submitted once on December 24, 2026 at 21:01:38 UTC (December 25 at 02:31 IST). The monitor confirmed detached tmux and PID 23628. The worker verified 469 inputs against digest `1aba021ef2f56835d68dd1623ba2ef56b58e71ac9df233d64179aec9f139ac4c` and began baseline smoke replay. The log showed active diffusion at the 208-second check. Recorded HEAD `f55b3db97c67e85f78de4254938fad869953f01c`, command, output location, GPU thresholds and all 44 scoped source hashes matched the approved run. GPU 0 showed 47,903 MiB free and 0% utilization at admission. Runtime packages recorded Python 3.11.0, torch 2.7.1+cu128, diffusers 0.34.0 and transformers 4.57.6.

Review `73368adfca39c3b27c1e` was superseded after committing the new configuration changed its classification to a missing remote file. The user separately approved the revised review `6f366f9eb231ae78e8ca`, creation of that missing file and the GPU run below. The repeat preview matched. Verification `d6c8762b21918909f476` found zero differences. Local tests passed (104 passed, one CUDA-only skip), along with shell syntax checks.

The launch line is a historical record. Use the last command for live status.

```bash
python3 -m scripts.experiments.history_batch --anchor-study
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 anchors-20261225a -- python -B -m scripts.experiments.history_batch --anchor-study --execute --source-id dcd11acef691a49b9ba74d81e4b5cc3508cd9523e8829d9e9e32c8fe81ec1d56
scripts/check_history.sh --batch anchors-20261225a --details
```

Evidence root is `logs/lakshay-btp/anchors-20261225a/`. The process exited 0 after 42,135 seconds with 2,823/2,823 units complete. Terminal status SHA-256 was `48ed42fad91bc28b648991f41f03856cd4c4de87451e91c9d755e4832e98ed25`. Local checks matched the recorded source and input digests, all 28 job catalogs and downloaded rollout metrics. The CPU audit `anchors-audit-20261226a` exited 0 after matching all 4,860 full archive checksums to their catalogs. All 540 episode, seed and step combinations had identical ground-truth array hashes across arms. History indices were chronological and causal. The eight variants matched the planned initial and current counts after accounting for padding. This verifies the recorded comparisons without claiming numerical reproducibility on rerun.
