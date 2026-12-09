# Ctrl-World V3: Retrieval Experiment Design Notes

**Status:** Proposed design only --- not implemented or experimentally
validated.\
**Parent inspection record:**
`CTRL_WORLD_DATASET_AND_REPOSITORY_INSPECTION.md`

## 1. Research objective

Investigate whether learning to retrieve historical memory frames
improves Ctrl-World future-frame prediction compared with:

-   Original fixed-index memory selection (Baseline).
-   V1 hand-designed pose/action/recency scoring.
-   V2 action-first heuristic retrieval with temporal
    coverage/diversity.
-   V3 learned retrieval (proposed).

The initial experiment should isolate the effect of memory selection.
Keep the Ctrl-World world-model checkpoint frozen and train only the
retrieval scorer.

## 2. Hypothesis

A learned retrieval scorer can select historical frames that are more
useful for predicting the upcoming future than fixed temporal indices or
manually designed relevance scores.

The central research question is not whether a learned scorer can
imitate V2. It is whether the scorer can identify memories that improve
the frozen world model's prediction quality.

## 3. Proposed retrieval interface

At a current timestep `t`:

-   Historical candidate memories: frames strictly before `t`.
-   Current observation latent at `t`: provided separately to
    Ctrl-World.
-   Upcoming robot state/action sequence: available as conditioning
    information, subject to exact rollout alignment.
-   Future target latents: used only to construct training supervision;
    never supplied as input to the retrieval scorer.

Proposed first-pass sizes (hyperparameters, not established optimal
values):

  Parameter                         Initial proposal
  --------------------------- ----------------------
  Candidate pool                24 historical frames
  Selected history budget                   6 frames
  Future prediction horizon                 5 frames
  Window stride                          2 timesteps
  Minimum history                       24 timesteps
  Initial scorer                                 MLP
  Hidden dimensions                          128, 64
  Optimizer                                    AdamW
  Learning rate                               `1e-4`
  Batch size                                     256
  Epochs                                          20
  Pairwise ranking margin                        0.2

These settings should be treated as a starting configuration for a
pilot, not final experimental choices.

## 4. Candidate feature ideas

Start with low-cost structured features:

-   Candidate pose relative to current pose.
-   Candidate pose distance to upcoming future robot states/actions.
-   Temporal lag / recency.
-   Motion or pose-change features.
-   Candidate temporal position within the history.

A later ablation can add compact pooled visual latent descriptors. Avoid
feeding the full latent tensor into the initial MLP until the
structured-feature baseline is established.

## 5. Supervision proposal: world-model utility

Use the frozen Ctrl-World model to estimate which candidate memories
improve future prediction.

A possible teacher-label procedure:

1.  Select a training window and its candidate pool.
2.  Evaluate candidate memory selections using the frozen world model.
3.  Compare predicted future latents with the true future latents.
4.  Use controlled candidate replacement or leave-one-out comparisons to
    estimate candidate utility.
5.  Form pairwise preferences between more useful and less useful
    candidates.
6.  Train the retrieval scorer with a ranking objective.

A simple pairwise ranking loss is:

``` text
L_rank = max(0, margin - score(good_candidate) + score(bad_candidate))
```

Use identical diffusion noise/timestep/seeds and otherwise identical
model settings when comparing candidate sets, where the inference
implementation permits this. This reduces noise in the estimated utility
differences.

**Compute caution:** teacher-label generation may be expensive.
Benchmark a small pilot before scaling. Do not begin with the full
training corpus.

## 6. Leakage and split controls

-   Split by episode, never by overlapping windows.
-   Never allow a window to cross episode boundaries.
-   Candidate indices must be strictly earlier than the current
    timestep.
-   Future target latents may be used for supervision only; they must
    not enter retrieval features.
-   Keep validation episodes out of scorer training and teacher-label
    fitting.
-   Use identical evaluation episodes, model checkpoint, actions,
    windows, generation settings and randomization controls for
    Baseline/V1/V2/V3.
-   Record the exact episode IDs and window manifest used in each
    experiment.

The observed dataset contains 15,371 train annotations and 952
validation annotations. The exact episode split and overlap still need
explicit verification.

## 7. Empty-instruction policy

The current annotations contain:

-   12,010 training episodes with non-empty instructions.
-   755 validation episodes with non-empty instructions.
-   3,361 training episodes with empty instructions.
-   197 validation episodes with empty instructions.

For an initial language-conditioned teacher-label experiment, using
non-empty-instruction episodes is a reasonable controlled starting
point. Keep empty-instruction episodes separate for a later ablation
rather than inventing replacement language.

Before proceeding, verify empty strings against the original source
metadata and inspect the model's behavior for empty text conditioning.

## 8. Latent loading and storage

The training latent directory is reported as 64 GB. Do not duplicate
full latent tensors into every overlapping window.

Recommended architecture:

-   Store a lightweight JSONL manifest containing episode ID, current
    timestep, candidate indices, future indices and paths/metadata.
-   Load each episode's three camera latent tensors on demand.
-   Concatenate camera latents exactly as the existing repository loader
    does: `(T,4,72,40)`.
-   Consider a worker-local cache only after measuring I/O and memory
    usage.
-   Do not change the saved latent representation or re-encode videos
    for this experiment.

## 9. Proposed implementation stages

1.  Finish dataset integrity checks, including train/validation ID
    separation and broader latent tensor validation.
2.  Build a deterministic retrieval-window manifest.
3.  Implement an on-demand retrieval dataset/loader.
4.  Unit-test candidate/current/future indexing and camera
    concatenation.
5.  Build a small retrieval-feature baseline.
6.  Benchmark frozen-world-model teacher-label generation on a tiny
    pilot.
7.  Generate labels for a controlled subset.
8.  Train the retrieval scorer and monitor validation ranking quality.
9.  Integrate V3 into the replay rollout behind a strategy flag.
10. Compare Baseline/V1/V2/V3 using the same fixed evaluation protocol.

Suggested pilot progression: a few dozen episodes for debugging, around
100 for loader/throughput checks, then a few hundred to 1,000
teacher-label windows before deciding whether to scale. These are
proposed engineering checkpoints, not statistically justified dataset
sizes.

## 10. Repository integration cautions

The inspected replay script has a local hardcoded history-index list:

``` python
history_idx = [0, 0, -8, -6, -4, -2]
```

The config file separately contains:

``` python
history_idx = [0, 0, -12, -9, -6, -3]
```

Resolve this discrepancy before running comparisons. Verify the current
repository version again immediately before editing, because the default
branch may have changed since inspection.

The existing rollout passes six history latents to the model and
supplies the current observation separately. Keep that interface
unchanged for the initial V3 experiment.

## 11. Ablations to consider

-   V3-A: pose + action + temporal features.
-   V3-B: V3-A plus pooled visual latent descriptors.
-   Optional later ablation: include/exclude empty-instruction episodes
    under a clearly specified text-conditioning policy.
-   Compare fixed candidate pool and selected-memory budget while
    keeping the rest of the rollout identical.

## 12. What must be reported in the paper

-   Exact train/validation episode IDs and filtering rules.
-   Number of windows and candidate memories per split.
-   Feature definitions and normalization.
-   Teacher-label generation procedure and compute cost.
-   Ranking loss and scorer architecture.
-   Frozen checkpoint identity and inference configuration.
-   Retrieval strategy and selected indices for each method.
-   Evaluation metrics, fixed evaluation windows and random seeds.
-   Ablation results and failure cases.
-   Whether the gains come from retrieval quality rather than changed
    model weights or evaluation settings.
