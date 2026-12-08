# Ctrl-World Dynamic Memory Experiments

**Status:** Updated from the repository implementation and committed evaluation artifacts (25 November 2026). This revision corrects the previous baseline/V1 result-label mix-up.

## 1. Research question

Does selecting historical memories dynamically, rather than using Ctrl-World's fixed temporal memory selection, change the quality and action relevance of generated robot observations?

The experiments compare:
- **Baseline:** ordinary replay using the default fixed historical-memory selection.
- **V1:** `models/dynamic_memory.py` — relevance scoring from current pose, upcoming action states and recency, followed by greedy pose-diversity selection.
- **V2:** `models/dynamic_memory_v2.py` — retain the newest memory, reserve slots for action-relevant states, then fill remaining slots with temporal coverage and pose diversity.

These are inference-time selection heuristics. Neither V1 nor V2 trains the world model or changes checkpoint weights.

## 2. Implementation details

### Baseline

The baseline is the ordinary replay output under `synthetic_traj/Rollouts_replay_droid_subset/`. It uses the replay configuration's predefined history indices. The evaluation artifacts do not store selected indices per sample, so the exact index list should be taken from the configuration used for that rollout, not inferred from evaluation CSVs.

### V1 — relevance-scored dynamic selection

Implementation: `models/dynamic_memory.py`, function `select_dynamic_memories`.

For each historical candidate, it computes:
- **Pose relevance:** candidates close to the current pose receive a higher score.
- **Action relevance:** candidates close to any upcoming action-state vector receive a higher score. This is a geometric proxy in pose/state space, not semantic understanding of an action.
- **Recency:** newer candidates receive larger scores.

The weighted score is:

`score = (0.45 × pose_score + 0.40 × action_score + 0.15 × recency_score) / (0.45 + 0.40 + 0.15)`

Selection starts by mandatorily retaining the newest memory. It greedily adds candidates using the relevance score with a penalty for pose duplicates below the configured diversity threshold. The chosen indices are sorted chronologically before the latents and poses are returned.

Default function parameters:
- Memory budget: 6
- Pose weight: 0.45
- Action weight: 0.40
- Recency weight: 0.15
- Diversity threshold: 0.08
- Newest memory: mandatory

### V2 — action-first selection with temporal diversity

Implementation: `models/dynamic_memory_v2.py`, function `select_dynamic_memories_v2`.

The implemented selection stages are:
1. Keep the newest memory as the current-state anchor.
2. Reserve up to two additional slots for memories near upcoming action states, using an action/recency score.
3. Fill the remaining slots with temporal-bin coverage and pose-space diversity.
4. Return selected memories in chronological order.

Default function parameters:
- Memory budget: 6
- Action weight: 0.70
- Recency weight: 0.15
- Current-pose weight: 0.15
- Action slots: 2
- Temporal bins: 4
- Diversity weight: 0.20

V2 is also a heuristic and does not update model weights.

## 3. Evaluation data and protocol

The committed evaluation artifacts establish the following:
- Four DROID subset trajectories: **1799, 18599, 199 and 899**.
- **12 interaction windows per trajectory**, giving **48 NPZ samples per run**.
- All 48 samples were valid in each of the three committed runs.
- The evaluator was run with all metric groups, CUDA device `cuda:0`, frame stride 1, LPIPS AlexNet, the local DROID detector and IoU tracker.
- The annotation root was `dataset_example/droid_subset`.
- The committed summaries report 720 real and 720 generated frames for FID.
- FVD is unavailable in all three runs: no eligible 64-frame clips could be reconstructed after source-frame deduplication and segmentation.

The presentation's broader description of 952 episodes is not the dataset size used for these committed comparisons. These results are from the four-trajectory DROID subset and must not be described as a 952-episode evaluation.

### Artifact-to-method mapping

| Method | Rollout/evaluation directory | Evaluation run |
|---|---|---|
| Baseline | `eval/results/droid_subset/` | `run_20261125T034215Z` |
| V1 | `eval/results/droid_subset_dynamic_memory_1/` | `run_20261125T175556Z` |
| V2 | `eval/results/droid_subset_dynamic_memory_v2/` | `run_20261125T190721Z` |

**Important correction:** the previous version assigned values from `droid_subset_dynamic_memory_1` to Baseline and values from `droid_subset` to V1. That was reversed. The table and interpretation below follow the committed run-directory mapping.

## 4. Results

The values below are the unweighted means of the four rows in each run's `metrics_per_trajectory.csv` (one row per trajectory). They are not means over all frames or all 48 interaction samples. Lower is better for LPIPS, hallucination, physical-violation and cross-view feature error; higher is better for the other listed metrics.

| Metric | Baseline | V1 | V2 | Best of these runs |
|---|---:|---:|---:|---|
| PSNR ↑ | **23.2045** | 22.9574 | 23.1212 | Baseline |
| SSIM ↑ | **0.83978** | 0.83391 | 0.83674 | Baseline |
| LPIPS ↓ | **0.10080** | 0.10807 | 0.10578 | Baseline |
| Temporal consistency score ↑ | 0.99390 | 0.97656 | **0.99653** | V2 |
| Action–image-motion correlation ↑ | 0.33742 | **0.39254** | 0.34067 | V1 |
| Object persistence ↑ | **0.44276** | 0.39400 | 0.35688 | Baseline |
| Object hallucination rate ↓ | 0.53263 | **0.49864** | 0.58294 | V1 |
| Hallucination severity ↓ | 0.11151 | **0.10933** | 0.11713 | V1 |
| Physical-violation candidate rate ↓ | 0.13889 | **0.13264** | 0.19444 | V1 |
| Cross-view feature consistency error ↓ | 0.03579 | 0.03720 | **0.03412** | V2 |

### Interpretation

- **Baseline** has the strongest PSNR, SSIM, LPIPS and object persistence among these runs. It is a strong reference and should not be described as uniformly inferior.
- **V1** has the highest action–image-motion correlation in this comparison, and the lowest reported hallucination rate, hallucination severity and physical-violation candidate rate. It does not improve the listed visual-fidelity or temporal score over baseline.
- **V2** has the highest temporal-consistency score and lowest cross-view feature-consistency error. It has the weakest object persistence and the highest hallucination and physical-violation candidate rates in this comparison.
- No method dominates every metric. The evidence suggests trade-offs between frame fidelity, temporal smoothness, action-linked image motion, object continuity and image-space diagnostics.

These are preliminary descriptive results from a small subset. They do not establish statistical significance or generalization.

## 5. Metric interpretation and caveats

- **PSNR / SSIM:** pixel-level fidelity and structural similarity between generated and reference frames; higher is better.
- **LPIPS:** learned perceptual distance; lower is better.
- **Temporal consistency score:** custom object-track/image-space diagnostic from the evaluation code; it is not a standard video benchmark metric.
- **Action–image-motion correlation:** Pearson correlation between recorded translation-step magnitude and predicted image-space Farneback flow magnitude. It is descriptive, not proof of causal action response; camera/background motion can affect it.
- **Object persistence:** fraction of reference detections matched to generated detections at IoU ≥ 0.5. It depends on the detector and tracker.
- **Object hallucination rate:** fraction of generated detections unmatched to a reference detection. This is detector disagreement, not proof that an object was hallucinated.
- **Hallucination severity:** unmatched generated-box area normalized by image area and frame count.
- **Physical-violation candidate rate:** fraction of frames with at least one pair of detected boxes whose 2D IoU is ≥ 0.05. It is an image-space overlap proxy, not proof of 3D collision or penetration.
- **Cross-view feature consistency error:** absolute difference between reference and generated cross-camera cosine similarity using pooled ResNet-50 ImageNet features. It is not a measure of 3D geometric consistency.

Detector-based metrics can be affected by missed detections, false detections, occlusion and viewpoint. A missing/unavailable metric is not a zero score.

## 6. Limitations

1. Only four trajectories and 48 interaction samples per method are represented.
2. The metrics are not all independent: object, hallucination and physical diagnostics rely on the same local detector/tracker.
3. Some action/object diagnostics have limited valid observations; inspect valid/invalid counts in the CSVs.
4. FVD is unavailable in the committed runs, so no FVD comparison can be claimed.
5. The committed evaluation summaries do not provide a statistical significance test.
6. Trajectory-level variation is substantial; the four-row mean can hide task-specific behavior.
7. The evaluation artifacts do not by themselves prove that the selector caused every observed difference; confirm the rollout code path and selected indices for reproducibility.

## 7. Next experiments

1. Verify the exact selector function invoked in each rollout and save selected memory indices for every interaction.
2. Re-run all methods on a larger set of trajectories with identical initial frames, actions, generation settings and evaluation settings.
3. Report paired per-trajectory differences and confidence intervals rather than only aggregate means.
4. Add ablations: remove action relevance, remove recency, remove pose diversity, and vary V2 action-slot count.
5. Inspect videos and failure cases where action correlation, object persistence or physical candidate rate changes.
6. Investigate detector sensitivity before treating object/hallucination/physical proxies as definitive.
7. Attempt FVD only after ensuring the saved source-frame metadata and clip lengths permit valid clip reconstruction.

## 8. Current experiment status

| Stage | Implementation | Status in repository |
|---|---|---|
| Baseline | Default fixed-memory replay | Evaluated |
| V1 | Pose/action/recency scoring + greedy pose diversity | Implemented; evaluation artifacts committed |
| V2 | Action-first slots + temporal-bin/pose diversity fill | Implemented; evaluation artifacts committed |
| V3 | A more principled multi-objective or learned selector | Not implemented |

## Source files

- `models/dynamic_memory.py`
- `models/dynamic_memory_v2.py`
- `config.py`, `config_eval.py`
- `scripts/rollout_replay_traj.py`
- `eval/readme.md`
- `eval/results/droid_subset/run_20261125T034215Z/`
- `eval/results/droid_subset_dynamic_memory_1/run_20261125T175556Z/`
- `eval/results/droid_subset_dynamic_memory_v2/run_20261125T190721Z/`
