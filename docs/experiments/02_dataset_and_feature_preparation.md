# 02 — Dataset and Feature Preparation

## Dataset and paths
Processed DROID dataset: `dataset_example/droid`

- Annotation files: `dataset_example/droid/annotation/`
- Normalization metadata: `dataset_meta_info/droid/stat.json`
- Manifests: `retrieval_data/manifests/`
- Candidate features: `retrieval_data/features/`

The experiments use the processed latent timeline. Raw DROID arrays may have a different temporal sampling rate; raw 15 Hz arrays must not be mixed directly with the processed 5 Hz latent timeline without explicit resampling.

## Instruction filtering
The extraction records the instruction from `traj_data["tasks"][0]`. Empty-instruction episodes were excluded from the initial text-conditioned manifest; their individual causes were not established and no instruction text was fabricated.

| Split | Episodes seen | Empty | Non-empty |
|---|---:|---:|---:|
| Train | 15,371 | 3,361 | 12,010 |
| Validation | 952 | 197 | 755 |
| Total | 16,323 | 3,558 | 12,765 |

## Tensor checks
Two example episodes were explicitly inspected:
- Train episode 1: instruction `Put the blue block in the green bowl`; each of three camera latent tensors had shape `(89, 4, 24, 40)`.
- Validation episode 10099: instruction `Put the yellow block into the  bowl`; each camera latent tensor had shape `(63, 4, 24, 40)`.

Three camera views are concatenated vertically for model input, giving `(T, 4, 72, 40)`. These checks cover the two inspected examples, not every latent file. The teacher generator validates latent tensors as it loads episodes.

## Stage 1 — Manifest generation
Script: `retrieval/build_retrieval_manifest.py`

Each window has 24 historical candidates and five future targets. Candidate indices are strictly before the current frame; target indices begin at the current frame and are contiguous. Train and validation are episode-disjoint.

| Split | Episodes seen | Valid episodes | Windows | Empty skipped |
|---|---:|---:|---:|---:|
| Train | 15,371 | 12,010 | 183,937 | 3,361 |
| Validation | 952 | 755 | 11,720 | 197 |

Audit script: `retrieval/audit_retrieval_manifest.py`

Recorded audit passed:
- 183,937 train windows; 11,720 validation windows.
- 11,834 unique train episodes; 748 unique validation episodes.
- Zero train/validation episode overlap.
- No duplicate windows.
- Candidate and target temporal/index constraints passed.

The manifest audit validates JSONL structure and temporal/index constraints; it does not validate every latent tensor's numerical contents.

## Stage 2 — Feature extraction
Script: `retrieval/build_retrieval_features.py`

CPU-only feature generation reads annotations and state statistics. It does not instantiate Ctrl-World or use target visual latents as scorer inputs. Each window produces `(24, 27)` features.

| Split | Windows | Shards |
|---|---:|---:|
| Train | 183,937 | 90 |
| Validation | 11,720 | 6 |
| Total | 195,657 | 96 |

Recorded full audit:
- All 96 shards passed structural checks.
- Feature shapes were `(n,24,27)` and values finite.
- Candidate indices were chronological and before current.
- Targets began at current and were contiguous.
- Train/validation episode overlap was zero.
- Target visual latents were not used as features.

## Output layout
```text
retrieval_data/
├── manifests/
│   ├── train.jsonl
│   └── val.jsonl
└── features/
    ├── feature_summary.json
    ├── train/
    └── val/
```

Feature shards include episode IDs, annotation paths, current indices, candidate indices and target indices.

## Critical join rule
Teacher `window_index` is local to the selected pilot subset, not a global feature-shard row index. Join using `(episode_id, annotation_file, current_index)` and verify candidate frame indices before accepting a feature row.
