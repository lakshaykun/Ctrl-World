# 01 — Research Direction and Method

## Research question
Can selecting historical memory frames based on their usefulness for future prediction improve an action-conditioned generative world model such as Ctrl-World?

The proposed extension is learned action-conditioned memory retrieval. The initial experiments isolate memory selection while keeping the Ctrl-World checkpoint frozen.

## Baseline context
Ctrl-World is an action-conditioned generative world model for robot manipulation. The replay path used here conditions on a current visual latent, text instruction, action/state sequence, and historical visual memory latents with corresponding historical state/action conditioning. The experiments use six historical memories and predict five future latent frames per inference call.

## Retrieval variants in the project framing
- **Fixed/temporal baseline:** predetermined historical indices.
- **V1:** hand-designed scoring based on pose, action and recency.
- **V2:** action-first heuristic with temporal coverage/diversity.
- **V3 (proposed):** learn a candidate-memory scorer using the effect of memory choices on frozen Ctrl-World future-prediction quality.

These are working experimental labels. Exact V1/V2 implementation details and benchmark results must be recorded from their code and runs before comparative claims are made.

## Teacher-label method
For each manifest window:
1. Select a deterministic, temporally spread six-memory anchor set.
2. Construct a comparison set by replacing one selected memory with an unselected candidate.
3. Keep the current visual latent, instruction, future action/state sequence, five ground-truth future targets, initial diffusion noise, checkpoint and inference settings fixed.
4. Replace the corresponding historical state/action conditioning along with the memory latent.
5. Keep selected memories in chronological order.
6. Run frozen Ctrl-World and compare latent predictions against the same five future target latents.

Define `delta = baseline_latent_MSE - swapped_latent_MSE`.

- `delta > 0`: incoming candidate preferred in this context.
- `delta < 0`: outgoing anchor candidate preferred in this context.
- Near-zero delta: tie, according to the analysis tolerance.

The label is a pairwise preference for one replacement under one particular six-memory context.

## Candidate feature representation
Each of 24 candidate memories has a 27-D feature vector:

| Indices | Dim. | Feature |
|---|---:|---|
| `[0:7]` | 7 | Candidate state normalized with repository `state_01` / `state_99` |
| `[7:14]` | 7 | Current state normalized with the same bounds |
| `[14:21]` | 7 | Candidate-minus-current state in normalized coordinates |
| `[21:26]` | 5 | Candidate distance to each of five action-conditioned future states |
| `[26:27]` | 1 | Candidate age, oldest 0 to newest 1 |

Normalization uses repository percentile bounds and clips normalized states to `[-1,1]`. State differences use direct subtraction; no Euler-angle wrapping is assumed. Target visual latents are not retrieval input features; they are used to evaluate frozen model predictions during label generation.

## Proposed scorer
The first proposed MLP is `27 -> 128 -> 64 -> 1`, trained with pairwise ranking loss. Previously discussed starting settings were AdamW, learning rate `1e-4`, batch size 256, 20 epochs and margin 0.2. These are unvalidated starting points, not established optimal hyperparameters. The scorer has not yet been trained.

## Limitations
1. Labels are context-dependent and relative to an anchor set.
2. Multiple swaps from one window are correlated.
3. The anchor set is deterministic and temporally spread.
4. Pilot candidates are ground-truth precomputed latents; autoregressive rollout history can contain generated frames.
5. A candidate-wise MLP may not capture interactions among the six selected memories.
6. No evidence yet shows V3 outperforming fixed temporal, V1 or V2 retrieval.
