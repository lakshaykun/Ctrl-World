# Experiment 03 — Does an initial view prevent drift?

**Running at startup check · `anchors-20261225a`.** No completed result yet. This manual history batch follows [Experiment 02](02_phhs_followup.md), where PHHS had 2.11% higher late-frame MSE than fixed history. Fixed history kept two copies of the initial observation and never repeated the latest generated endpoint. Both details could matter when predicted images accumulate errors.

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

Evidence root is `logs/lakshay-btp/anchors-20261225a/`. Reconcile run.json, exit-code, inputs, job catalogs and outputs before drawing conclusions.
