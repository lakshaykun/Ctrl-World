# Experiment 07 — Context-Aware DeepSets Memory-Set Scorer

## Objective

Train a scorer that evaluates a complete six-memory set rather than scoring each candidate independently. This addresses a limitation identified in Experiment 06: teacher preferences arise from replacing one memory inside a particular six-memory context.

## Input data

- Dataset: `retrieval_data/teacher_pilot_500/analysis/contextual_set_pairs.npz`
- Teacher comparisons: 2,000
- Unique episodes: 500
- Ties excluded: 0
- Preferred set shape: `(2000, 6, 27)`
- Less-preferred set shape: `(2000, 6, 27)`

Each comparison contains two six-memory sets: the original anchor set and its one-memory-swapped counterpart. The preferred set is determined by lower frozen-Ctrl-World future latent MSE.

## Model

DeepSets-style permutation-invariant scorer:

1. Shared per-memory encoder: `27 → 128 → 128`, with ReLU activations.
2. Aggregate the six encoded memories using both mean pooling and max pooling.
3. Concatenate pooled vectors: `128 + 128 = 256`.
4. Set-level scorer: `256 → 128 → 64 → 1`.

The model receives `(batch, 6, 27)` and outputs one score per complete memory set.

## Training configuration

| Setting | Value |
|---|---:|
| Train/validation split | 80% / 20% by episode |
| Training comparisons | 1,600 |
| Validation comparisons | 400 |
| Training episodes | 400 |
| Validation episodes | 100 |
| Episode overlap | 0 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Batch size | 128 |
| Maximum epochs | 60 |
| Early-stopping patience | 10 |
| Pairwise margin | 0.2 |
| Random seed | 42 |
| Device | CUDA |

Feature-wise normalization statistics were fitted using training examples only.

## Results

Best checkpoint selected at epoch 12 using validation ranking hinge loss.

| Metric | Held-out result |
|---|---:|
| Pairwise accuracy | 0.5500 (55.00%) |
| Mean score difference | 0.015483 |
| Median score difference | 0.001971 |
| Margin satisfaction | 0.0550 (5.50%) |
| Ranking hinge loss | 0.189882 |

Training loss decreased from 0.19964 at epoch 1 to 0.16848 at epoch 22. Validation hinge loss reached its minimum at epoch 12 (0.189882) and did not improve afterwards. Early stopping occurred after ten epochs without validation-loss improvement.

## Preliminary comparison with Experiment 06

| Model | Held-out pair accuracy | Held-out hinge loss |
|---|---:|---:|
| Candidate-only MLP (Experiment 06) | 50.75% | 0.191580 |
| Context-aware DeepSets (Experiment 07) | 55.00% | 0.189882 |
| Difference | +4.25 percentage points | -0.001698 |

Both runs used seed 42, an 80/20 episode-level split, and the same 2,000 teacher comparisons. The split procedure uses sorted episode IDs and the same seed, so the intended episode partition is the same. The validation examples also correspond in source order. A dedicated paired comparison script should verify exact row alignment and calculate an episode-clustered bootstrap confidence interval before treating the difference as statistically reliable.

The contextual model has a better observed validation accuracy and hinge loss, but the margin satisfaction remains low (5.5%). The result is promising but preliminary.

## Interpretation and limitations

1. Contextual set input improves the observed held-out preference metrics over the candidate-only baseline.
2. The improvement is modest and must be assessed with uncertainty estimates that account for multiple comparisons from the same episode.
3. The model is permutation-invariant. It aggregates the six encoded memories but does not explicitly model all pairwise or temporal interactions between memories.
4. The dataset contains 2,000 comparisons from 500 episodes; comparisons from the same episode are correlated.
5. These metrics measure teacher-preference prediction only. They do not measure Ctrl-World future-prediction quality.
6. The teacher pilot uses ground-truth historical latent candidates. Transfer to autoregressive rollouts containing generated history remains untested.

## Artifacts

- Contextual pairs: `retrieval_data/teacher_pilot_500/analysis/contextual_set_pairs.npz`
- Checkpoint: `retrieval_data/teacher_pilot_500/contextual_scorer/best_contextual_set_scorer.pt`
- Report: `retrieval_data/teacher_pilot_500/contextual_scorer/training_report.json`
- Training script: `training/train_contextual_set_scorer.py`

Repository training script SHA observed on `main`: `375608585bf8d62a2b710be49a121fd8965c48c1`.

## Next step

Before designing a larger architecture, perform a paired evaluation of the Experiment 06 and Experiment 07 checkpoints on the exact same held-out comparisons. Report the episode-clustered bootstrap confidence interval for the difference in pairwise accuracy. If the improvement is credible, proceed to an actual retrieval evaluation against fixed temporal, V1 and V2 selection on held-out validation episodes. Do not claim world-model improvement from preference accuracy alone.
