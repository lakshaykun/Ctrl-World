# Experiment 05 — How much visually dissimilar history helps?

**Completed · exit 0 · 1,175/1,175 rollouts.** [Specification](../../configs/experiments/history_clip.json).
The frozen checkpoint was trained with six slots. Changing K also changes temporal
positions and compute. Use the matched recent control at every K to distinguish
the effect of the ranking rule from the effect of sequence length.

## Results

**K=7 gave the lowest observed CLIP MSE.** It beat recent seven in 7 of 10
recording groups and reduced mean error by 3.76%. Against fixed history
(MSE 754.36), it improved 8 of 10 groups, but the estimated difference
of −11.02 had a 95% interval of [−29.88, +12.29]. Keep fixed as the default.
K=12 was only 3.00 points behind K=7 (K=7 minus K=12 interval
[−34.18, +28.12]). The sweep does not identify a unique optimum.

All rows score frames 13–48. Negative differences favor CLIP. The last two
columns measure mean pairwise cosine dissimilarity within selected sets.

| K | CLIP MSE | Recent MSE | CLIP minus recent [95% interval] | CLIP diversity | Recent diversity |
|---:|---:|---:|---:|---:|---:|
| 1 | 2346.28 | 2298.77 | +47.51 [+9.06, +84.04] | — | — |
| 2 | 2182.47 | 2201.26 | -18.80 [-42.84, +3.39] | 0.0742 | 0.0174 |
| 3 | 1816.50 | 1893.81 | -77.32 [-125.13, -38.57] | 0.0501 | 0.0371 |
| 4 | 1463.54 | 1509.13 | -45.58 [-68.41, -21.58] | 0.0489 | 0.0419 |
| 5 | 863.67 | 898.84 | -35.17 [-67.23, +8.36] | 0.0527 | 0.0587 |
| 6 | 768.43 | 803.86 | -35.43 [-59.01, -1.51] | 0.0549 | 0.0616 |
| 7 | 743.34 | 772.40 | -29.07 [-50.95, -9.19] | 0.0568 | 0.0649 |
| 8 | 818.35 | 759.78 | +58.57 [+17.13, +107.38] | 0.0630 | 0.0681 |
| 9 | 794.62 | 752.94 | +41.67 [-7.64, +103.56] | 0.0609 | 0.0688 |
| 10 | 759.49 | 755.64 | +3.85 [-19.94, +29.99] | 0.0630 | 0.0696 |
| 11 | 750.76 | 767.38 | -16.62 [-38.94, +7.15] | 0.0663 | 0.0707 |
| 12 | 746.34 | 776.48 | -30.14 [-76.82, +12.03] | 0.0714 | 0.0731 |

Error dropped sharply for both selectors near the six-slot training length.
At K=8, CLIP increased error relative to recent by 58.57. The effect depends
on K. At K=7, CLIP chose older frames (21.83 versus 4.00 frames on average)
and included the initial frame in 66.3% of reads versus 0% for recent.
Its selected sets had lower pairwise diversity. Age and access to the real
initial observation could explain part of the improvement. A follow-up
should match those factors before attributing a gain to diversity.

| Policy | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Fixed | 20.887 | 0.7716 | 0.1516 |
| CLIP K=7 | 20.922 | 0.7739 | 0.1513 |
| Recent K=7 | 20.711 | 0.7655 | 0.1593 |

[Per-rollout results](05_rollouts.csv) cover 1,125 evaluation units.
Age is measured in frames and initial is the fraction of reads containing
frame zero. All metrics use the same post-warm-up window.

## Protocol

Reuse the Experiment 03 validation cohort (also used in 04), 15 episodes from
10 recording groups, seeds 17, 29 and 43. Keep the original checkpoint, five-pose
plan, text, 50 denoising steps and diffusion seed schedule unchanged. No training.
Run fixed history plus CLIP and most recent for every K from 1 through 12.
The separate smoke and pilot recordings must complete before full evaluation.
The 25 conditions give 1,125 evaluation rollouts and 50 checks.

Start with three fixed interactions. Verify identical generated warm-up latents
and reference frames against fixed replay. At t = 12, 16, …, 44, rank timestamps
0 through t−1 against t. Frame 0 is the observed initial latent. Use every
generated frame 1–4 from each past prediction block, excluding its overlapping
frame 0. The last generated frame is the current observation. No reference
images enter retrieval. Subsequent histories can diverge across arms.

Decode each packed [1,4,72,40] latent as three independent views with the
frozen VAE. Apply the SVD image processor to RGB in [0,1] without rescaling,
then project with its frozen CLIP vision encoder. Normalize each D-vector
and concatenate in camera order, dividing by √3. This makes 1 minus the dot
product equal to mean camera cosine dissimilarity. Cache per rollout.
Take the K largest distances, breaking ties by earlier time. Feed the original
latents [1,K,4,72,40] and aligned poses in chronological order, followed by
the plan in the [1,K+5,7] action tensor. No padding after warm-up.
At t=12 both K=12 rules must select all past timestamps.

## Interpretation

Primary outcome is RGB MSE on new frames 13–48 across all three cameras.
Average within recording group across seeds and episodes, then equally across
groups. Read clip_summary.json for CLIP minus recent at each K (negative favors
CLIP), CLIP minus fixed, and CLIP minus CLIP K=6. Intervals are pointwise
paired recording bootstrap percentiles from 10,000 draws, seed 20261227.
Treat any best K as exploratory given multiple comparisons and cohort reuse.
Inspect pairwise CLIP dissimilarity (undefined at K=1) alongside error.
Distant frames may be redundant, stale or corrupted by generation. Camera
cropping may hide small objects. Variable lengths require GPU validation.

## Manual BTP record

Preview with `python3 -m scripts.experiments.history_batch --clip-study`.
Use `--sources` for the exact guarded runtime list. Input digest and five
weight hashes are inherited from Experiment 03. Check the runner record,
exit status, settings, input and source hashes, job catalogs and downloaded
metrics before interpreting results. The proposed command requires separate
sync and GPU approvals under [remote workflow](../remote.md).

```bash
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 clip-droid-20261227a -- python -B -m scripts.experiments.history_batch --clip-study --execute --source-id 9e8018a555b502062c78bbde709f7673e8b404ec6196a0b12beed275194031d0
```

One BF16 GPU, two PyTorch threads, 22,000 MiB reserved memory guard,
20 GiB disk reserve and 48 hours checked at unit boundaries. Experiment 04
suggests roughly 33 hours and 58 GiB by rollout count alone. Longer contexts
and CLIP inference may increase costs. No automatic retry.

CPU preflight `clip-inputs-20261227a` exited 0 using the existing anchor
configuration. It verified 469 inputs with aggregate SHA-256
`1aba021ef2f56835d68dd1623ba2ef56b58e71ac9df233d64179aec9f139ac4c`
and five pinned weights. Runtime preview `acb4d068bae29a59ef64` found six
changes across 45 sources and no conflicts. GPU authorization is recorded below.

The operator approved sync `acb4d068bae29a59ef64`. The repeated preview
matched and the guarded apply completed. Verification `2be106812606554da152`
found zero changes across 45 sources. Local checks passed with 42 project
tests, 45 evaluation tests, 24 workflow tests and shell syntax checks.
One additional project test requires CUDA and was skipped locally.

The operator separately approved the exact GPU command above. At dispatch
GPU 0 had 48,178 MiB free and 0% utilization. The batch reported RUNNING
with PID 44673 and no exit code. Check with
`scripts/check_history.sh --batch clip-droid-20261227a`.
The report is `logs/lakshay-btp/clip-droid-20261227a/artifacts/clip_summary.json`.

### Terminal evidence

Batch `clip-droid-20261227a` exited 0 in 126,070 seconds (33.55 rollouts/hour
including checks). Peak PyTorch reserved memory was 8,082 MiB. The runner
recorded Python 3.11.0, PyTorch 2.7.1+cu128, Diffusers 0.34.0, Transformers
4.57.6 and NumPy 2.2.6. Settings recorded BF16, 320×192 per camera, guidance
1.0, 7 fps and 50 denoising steps.

Terminal status SHA-256 was
`ca011ecffbee578183800baffcd044c693a568d647754b464eceaffba12abe38`.
Local checks reconciled the exit record, scoped source hashes, configuration,
input manifest, 75 catalog hashes and all 1,175 metrics files. Reference and
warm-up hashes agreed across arms. Selected times matched the logged rankings
or recent rule and diffusion seeds matched the schedule. Local aggregation
reproduced the reported summary within numerical tolerance. This manual
analysis used recorded frame metrics and did not re-score raw NPZ archives.
