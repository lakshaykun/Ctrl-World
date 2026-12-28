# Experiment 06 — Does pairwise diversity help at K=7?

**Synced and approved. GPU launch pending.** [Specification](../../configs/experiments/history_diversity.json).
This exploratory screen uses the [Experiment 05](05_clip_history.md) cohort
and its best observed K. Keep all 15 episodes from ten recording groups and
use only the first registered seed (17) for speed. This cannot measure
between-seed variation or establish performance on fresh recordings.

## Seven policies

At t = 12, 16, …, 44 select seven distinct timestamps from 0 through t−1.
Use Experiment 05's three-camera CLIP embeddings and chronological packing,
[1,7,4,72,40] history and [1,12,7] poses. Keep the checkpoint, 50 denoising
steps, seed schedule and prediction horizon unchanged.

| Policy | Selection |
|---|---|
| clip_7 | Seven farthest from current by cosine distance, reused |
| recent_7 | Latest seven, reused |
| similar | Seven nearest to current, earlier timestamp breaks ties |
| diverse | Exact maximum sum of the 21 within-set cosine distances via branch and bound |
| uniform | Seven evenly spaced times including 0 and t−1, rounded to nearest integer |
| sample | Uniform sample without replacement using a private RNG seeded with 17000 + interaction index |
| anchored | Frame 0 plus the latest six |

Primary comparison is diverse minus clip_7 MSE on frames 13–48. Report
each arm against clip_7 and recent_7 with 10,000 paired recording bootstrap
draws (seed 20261228), equal recording weights and pointwise 95% intervals.
Inspect pairwise distance, frame age and inclusion of frame zero before
interpreting any gain. Selection affects subsequent generated candidates.
Anchored versus recent isolates one replacement. Other comparisons can
also change age, access to frame zero and exposure to generation errors.

## Speed and integrity

Read only the 30 matching control metrics from batch clip-droid-20261227a
after checking exit 0, pinned status, catalog and metric hashes. Locally
recomputed seed-17 control MSE is 716.38 for clip_7 and 758.35 for recent_7.
These values differ from the three-seed averages. Reject any full rollout
with different reference or warm-up hashes.

Run five smoke checks (four interactions), five pilots (12) and 75 evaluation
rollouts (12). Cache the first three fixed interactions per episode using
exact input hashes. Preserve all generated latents, including intermediate
frames, and the original NPZ bytes. Never share post-warm-up predictions.
This requires 776 new diffusion calls including checks, versus 1,260 for
seven uncached evaluation arms alone at one seed. Prior K=7 throughput
was about 34 rollouts/hour with 8,082 MiB peak reserved memory. Estimate
about two hours on an idle GPU. Keep single-rollout inference for paired
comparability. Guard at 22,000 MiB reserved, 20 GiB free disk and four hours
at unit boundaries. Use two PyTorch threads and one BF16 GPU.

## Manual launch record

Preview with `python3 -m scripts.experiments.history_batch --diversity-study`.
Use `--sources` for the guarded list. Review c8d8f213f447296cc1e7 covers
46 files with five changes. Obtain separate source and run approvals,
repeat checks and confirm idle GPU, input hashes and fresh output before launch.

```bash
scripts/remote_run.sh --tmux --approved-expensive --gpu 0 24000 5 diversity-droid-20261228a -- python -B -m scripts.experiments.history_batch --diversity-study --execute --source-id 01aa89b117cecf6081fa7b480d39d4410fd255bf12420c6074c32c5c1f832e60
```

Check exit status, run.json, settings, source and input manifests, catalogs,
cache hits and diversity_summary.json under the batch before reporting results.

The operator approved sync c8d8f213f447296cc1e7 and separately authorized
the exact launch above. CPU preflight diversity-inputs-20261228a exited 0
with the same 469 input hashes and five pinned weights as Experiment 05.
The first sync attempt stopped during preflight. After preflight the repeated
preview matched, guarded apply succeeded and verification d5b67437487721870d01
found zero differences across 46 sources. Two other workloads were using
GPU 0 at verification. Approval alone does not establish dispatch.
