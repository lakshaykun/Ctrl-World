# 03 — Frozen Ctrl-World Teacher-Label Experiments

## Objective
Generate pairwise preferences by measuring how one-memory replacements affect future prediction error from a frozen Ctrl-World checkpoint. The checkpoint is not updated.

## Recorded inference setup
- Dataset: `dataset_example/droid`, dataset name `droid`
- Checkpoint: `checkpoints/ctrl-world/checkpoint-10000.pt`
- SVD: `checkpoints/svd`
- CLIP: `checkpoints/clip`
- Dataset metadata: `dataset_meta_info`
- Device in recorded commands: `cuda:0`
- Inference steps: 50
- Historical memories: 6
- Future frames: 5
- Guidance scale: 1.0
- Dtype: bfloat16
- Pipeline output: latent
- Error: latent MSE over three camera views and five target frames

The available remote hardware was reported as an NVIDIA RTX A6000 and 64 GB system RAM. This report does not independently verify the GPU used for each recorded run.

## Procedure
Script: `retrieval/generate_teacher_pilot.py`

For each selected window, the script loads annotation states and three camera latent tensors, reads 24 candidates, selects six approximately evenly spaced anchor positions, constructs current latent separately, and forms an action/state sequence from six historical states plus five future target states. It generates one initial diffusion noise tensor, runs the anchor set, then performs one-memory replacements. For each replacement, it also replaces the corresponding historical state/action conditioning, sorts memories chronologically and reuses the same noise, current latent, instruction, future actions and targets. Predictions are compared with the same ground-truth future latents.

## Pilot A — 4 windows / 8 comparisons
The initial smoke test completed after correcting current image conditioning to shape `(1,4,72,40)`.

| Outcome | Count |
|---|---:|
| Improved over anchor | 3 |
| Worsened | 5 |
| Ties | 0 |
| Total | 8 |

This validated the inference path on a tiny sample; it is not enough for statistical conclusions.

## Pilot B — 50 windows / 100 comparisons
Configuration: 50 windows, 2 swaps/window, 50 inference steps, seed 42, same frozen checkpoint.

| Measurement | Result |
|---|---:|
| Improved | 41 |
| Worsened | 59 |
| Ties | 0 |
| Mean baseline-minus-swapped MSE | -0.0009328388795256615 |
| Median baseline-minus-swapped MSE | -0.00015328079462051392 |
| Mean absolute delta | 0.001612260676920414 |
| Improved fraction | 0.41 |
| Worsened fraction | 0.59 |

Random replacements more often worsened prediction than improved it relative to the temporal anchor. The 41% figure is not retrieval accuracy and does not establish learned-method superiority.

## Pilot C — 500 windows / 2,000 comparisons
Configuration: 500 windows, 4 swaps/window, 50 inference steps, seed 42, same frozen checkpoint.

Output:
- `retrieval_data/teacher_pilot_500/teacher_pairs_pilot.json`
- `retrieval_data/teacher_pilot_500/analysis/window_consistency.json`
- `retrieval_data/teacher_pilot_500/analysis/teacher_pair_features.npz`

Analysis command:
```bash
python -m retrieval.analyze_teacher_pairs \
  --teacher-json retrieval_data/teacher_pilot_500/teacher_pairs_pilot.json \
  --feature-dir retrieval_data/features \
  --split train \
  --output-dir retrieval_data/teacher_pilot_500/analysis
```

Results:

| Measurement | Result |
|---|---:|
| Windows | 500 |
| Comparisons | 2,000 |
| Improved | 828 |
| Worsened | 1,172 |
| Ties | 0 |
| Mean baseline-minus-swapped MSE | -0.00042504358664155006 |
| Median baseline-minus-swapped MSE | -0.00015872344374656677 |
| Mean absolute delta | 0.0014347653929144145 |
| Pairwise feature rows | 2,000 |

### Per-window consistency

| Category | Windows | Percentage |
|---|---:|---:|
| Both swaps improved | 23 | 4.6% |
| Both swaps worsened | 75 | 15.0% |
| Mixed outcomes | 402 | 80.4% |
| Total | 500 | 100% |

The 80.4% mixed-window rate indicates that different replacements often had different effects within the same fixed anchor context. This motivates studying context-dependent memory selection, but does not prove a candidate-wise scorer can model memory interactions.

## Comparison: 50 vs 500 windows

| Measurement | 50-window | 500-window |
|---|---:|---:|
| Comparisons | 100 | 2,000 |
| Improved fraction | 41.0% | 41.4% |
| Worsened fraction | 59.0% | 58.6% |
| Mean delta | -0.000933 | -0.000425 |
| Median delta | -0.000153 | -0.000159 |

The proportions are descriptively similar. This is not a formal significance test. Pair comparisons are clustered within windows and should not be treated as 2,000 independent samples.

## Analysis outputs
`retrieval/analyze_teacher_pairs.py` created:
- `preferred_features`: 27-D preferred candidate features.
- `less_preferred_features`: 27-D less-preferred candidate features.
- `metadata_json`: comparison/window metadata.

The 500-window analysis reported 2,000 pairwise rows and zero ties excluded.

## What the evidence supports — and does not
Supported observations:
- Memory replacement can change frozen Ctrl-World future latent prediction error.
- Random replacements worsened prediction more often than improved it relative to the temporal anchor.
- 80.4% of the 500 windows had mixed outcomes across four swaps.

Not established:
- V3 beats fixed temporal, V1 or V2 retrieval.
- The 27-D features are sufficient.
- The scorer will transfer to autoregressive rollout histories containing generated frames.
- The sample represents all DROID tasks/scenes.
