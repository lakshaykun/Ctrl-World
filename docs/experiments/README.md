# Ctrl-World V3 Memory Retrieval — Experiment Documentation

**Repository:** https://github.com/lakshaykun/Ctrl-World  
**Documentation date:** 2026-12-09  
**Status at the original documentation date:** Retrieval manifest, features, frozen teacher-label pilots and analysis completed; scorer training not started.

## Purpose
This documentation records the experiments conducted toward a proposed V3 extension: learned, action-conditioned retrieval of historical memory frames. The original Ctrl-World checkpoint remains frozen during teacher-label generation.

## Documents
1. `01_research_direction_and_method.md` — research motivation and teacher-label method.
2. `02_dataset_and_feature_preparation.md` — DROID data, manifest construction, features and audits.
3. `03_teacher_label_experiments.md` — 4-, 50- and 500-window teacher experiments and results.
4. `04_current_status_and_next_steps.md` — status, reproducibility and next steps.

## Status
| Stage | Work | Status |
|---|---|---|
| 1 | Retrieval manifest generation and audit | Complete |
| 2 | Candidate feature extraction and audit | Complete |
| 3 | Frozen Ctrl-World contextual memory-swap labels | Pilot complete |
| 3 | Analysis and feature joining for 500-window run | Complete |
| 4 | Learned retrieval scorer training | Not started |
| 5 | Held-out comparison against fixed/V1/V2 | Not started |
| 6 | Autoregressive rollout evaluation | Not started |

## Important interpretation
Teacher labels are contextual one-memory-swap preferences. They measure whether replacing one memory in a fixed six-memory anchor set changes frozen Ctrl-World's future latent prediction error. They are not context-free candidate quality scores. Swaps from the same window share a baseline and are correlated. Current results motivate further study; they do not establish that learned retrieval outperforms temporal selection or V1/V2.

## Subsequent scorer work

The status above is historical. Continue with [candidate training](05_pairwise_candidate_scorer_training.md) and [context-aware training](06_context_aware_deepsets_training.md). Use the [run ledger](../EXPERIMENTS.md) for new work.
