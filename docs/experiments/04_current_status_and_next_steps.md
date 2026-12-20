# 04 — Current Status, Reproducibility, and Next Steps

## Current status

| Component | Status | Evidence |
|---|---|---|
| DROID instruction statistics | Complete | Train/validation counts recorded |
| Manifest construction and audit | Complete | 183,937 train / 11,720 validation windows; no episode overlap |
| Feature extraction and audit | Complete | 195,657 windows across 96 shards |
| Frozen teacher smoke test | Complete | 4 windows / 8 comparisons |
| 50-window pilot | Complete | 100 comparisons |
| 500-window experiment | Complete | 2,000 comparisons |
| Teacher-feature join | Complete | 2,000 pairwise rows |
| Learned scorer training | Not started | — |
| Held-out baseline comparison | Not started | — |
| Autoregressive rollout evaluation | Not started | — |

## Recorded 500-window generation command
```bash
CUDA_VISIBLE_DEVICES=0 python -m retrieval.generate_teacher_pilot \
  --dataset-root dataset_example/droid \
  --manifest retrieval_data/manifests/train.jsonl \
  --output-dir retrieval_data/teacher_pilot_500 \
  --ckpt-path checkpoints/ctrl-world/checkpoint-10000.pt \
  --svd-model-path checkpoints/svd \
  --clip-model-path checkpoints/clip \
  --dataset-meta-info-path dataset_meta_info \
  --num-windows 500 \
  --swaps-per-window 4 \
  --num-inference-steps 50 \
  --seed 42
```

## Reproducibility notes
- The script selects windows deterministically by spreading indices across eligible manifest records using `numpy.linspace`.
- Random selection controls incoming candidate and outgoing anchor slot choices.
- One initial noise tensor is generated per window and reused for the baseline and all swaps within that window.
- The checkpoint remains frozen.
- Preserve exact repository commit, command, environment/package versions, checkpoint checksum, GPU model, run logs and JSON outputs for a complete paper record.
- The remote machine was reported to have an NVIDIA RTX A6000 and 64 GB RAM; record `nvidia-smi` output for the specific run if hardware provenance is required.

## Important implementation details
- Current visual latent is passed separately from six historical memory latents.
- The action/state sequence contains six selected historical states followed by five future states.
- Replacing a memory also replaces its corresponding historical state/action conditioning.
- Selected memories are sorted chronologically.
- Teacher comparisons use ground-truth precomputed historical candidates and ground-truth future targets.
- The pilot is an offline controlled experiment, not yet an autoregressive rollout experiment.
- Teacher `window_index` is local to the pilot subset. Join features by `(episode_id, annotation_file, current_index)` and verify candidate frame indices.

## Next steps

### A. Validate pair data
1. Confirm 500 unique window identities and four comparisons per window.
2. Check candidate positions/frame indices against feature shards.
3. Inspect per-window delta distributions and outliers.
4. Check for duplicate or contradictory comparisons.

### B. Split by episode
Partition by `episode_id`, never by pair row. All windows from one episode must remain in one partition to prevent leakage. The 500-window pilot is preliminary; more labels may be needed for generalization.

### C. Train the first scorer
Proposed first MLP: `27 -> 128 -> 64 -> 1`, using pairwise ranking loss. Previously discussed AdamW / learning rate `1e-4` / batch size 256 / 20 epochs / margin 0.2 are provisional starting values, not validated settings.

### D. Compare retrieval methods
On held-out episodes and with identical current observations, actions, targets, noise and frozen checkpoint, compare:
- Fixed temporal selection.
- V1 heuristic.
- V2 heuristic.
- V3 learned selection.

Report measured latent prediction MSE and other metrics only after running the experiments. Training-pair accuracy alone is not evidence of world-model improvement.

### E. Test autoregressive transfer
The offline pilot uses ground-truth precomputed historical candidates. Actual autoregressive rollout can include generated frames in its history buffer. Test transfer to this setting before claiming rollout benefits.

## Potential extensions
- Set-aware scoring that jointly processes the six selected memories.
- Temporal coverage and redundancy features.
- Visual latent descriptors available at retrieval time, without future-target leakage.
- More robust preferences using repeated noise seeds or multiple anchor contexts.
- Separate evaluation with ground-truth-history and generated-history memory.

## Cautious interim research statement
> We implemented an offline teacher-label pipeline that evaluates contextual one-memory replacements using a frozen Ctrl-World checkpoint. On 500 DROID windows, we generated 2,000 pairwise comparisons. Random replacements worsened latent prediction error in 58.6% of comparisons and improved it in 41.4%. Across windows, 80.4% exhibited mixed outcomes among their four swaps, suggesting that memory usefulness can depend on the surrounding selected-memory context. These findings motivate learning a retrieval policy, but learned retrieval has not yet been trained or shown to outperform existing selection strategies.

Do not claim V3 improves Ctrl-World until a held-out comparison demonstrates that result.
