# Ctrl-World Dynamic Memory Experiments

**Status:** Updated using the complete DROID validation-set rollout and evaluation artifacts currently committed in the repository. The earlier four-trajectory DROID-subset results are retained only as historical pilot results; they are not the headline comparison in this document.

## 1. Research question

Does dynamically selecting historical memories, instead of using Ctrl-World's fixed temporal memory indices, affect generated-observation fidelity, temporal consistency, action-linked motion, object continuity, hallucination diagnostics and cross-view consistency?

The comparison has three inference-time conditions:
- **Baseline:** original fixed-memory replay.
- **Dynamic Memory V1:** relevance-scored selection using current-pose relevance, upcoming-action relevance and recency, with greedy pose-space diversity.
- **Dynamic Memory V2:** newest-memory anchor, action-first reserved slots, then temporal-bin coverage and pose-space diversity.

These are inference-time memory-selection heuristics. They do not train the world model or modify checkpoint weights.

## 2. Implementations

### Baseline

The complete-validation baseline uses the original fixed history indices in `inference/replay_dynamic_memory.py`:

`[0, 0, -8, -6, -4, -2]`

The same replay script contains the baseline branch and both dynamic-memory branches.

### Dynamic Memory V1

Implementation: `models/memory/dynamic_memory_v1.py`, function `select_dynamic_memories`.

For each candidate memory, the selector computes:
- **Pose relevance:** normalized pose-space proximity to the current pose.
- **Action relevance:** proximity to any upcoming action-state pose. This is a geometric proxy in state/pose space, not semantic action understanding.
- **Recency:** linearly increasing score for newer entries.

The default weighted relevance score is:

`(0.45 × pose_score + 0.40 × action_score + 0.15 × recency_score) / (0.45 + 0.40 + 0.15)`

The newest memory is mandatory. Remaining memories are selected greedily using the relevance score, with a duplicate penalty based on normalized pose distance and `diversity_threshold=0.08`. The selected indices are sorted chronologically before conditioning the model.

Default parameters:
- Memory budget: 6
- Pose weight: 0.45
- Action weight: 0.40
- Recency weight: 0.15
- Diversity threshold: 0.08
- Duplicate penalty coefficient in implementation: 0.10
- Newest memory: mandatory

### Dynamic Memory V2

Implementation: `models/memory/dynamic_memory_v2.py`, function `select_dynamic_memories_v2`.

Selection proceeds as follows:
1. Always retain the newest memory as the current-state anchor.
2. Reserve up to two additional slots for memories nearest to upcoming action states, ranked primarily by action score, with relevance and recency as tie-breakers.
3. Fill remaining slots by preferring uncovered temporal bins, then scoring pose-space diversity together with relevance.
4. Sort selected indices chronologically before returning them.

Default parameters:
- Memory budget: 6
- Action weight: 0.70
- Recency weight: 0.15
- Current-pose weight: 0.15
- Action slots: 2
- Temporal bins: 4
- Diversity weight: 0.20

### How the complete-validation rollout selects the method

In `inference/replay_dynamic_memory.py`:
- `args.dynamic_memory_v2` invokes `select_dynamic_memories_v2`.
- Otherwise, `args.dynamic_memory` invokes `select_dynamic_memories`.
- If neither flag is enabled, the script uses the fixed baseline indices `[0, 0, -8, -6, -4, -2]`.

The rollout prints the selected dynamic-memory indices. This confirms that the new replay script has explicit branches for all three methods. The old `inference/replay_baseline.py` is not the script to use when explaining the complete-validation dynamic-memory comparison; it still contains the fixed-index implementation.

## 3. Complete DROID validation-set evaluation

The current committed runs are:

| Method | Evaluation directory | Run ID |
|---|---|---|
| Baseline | `eval/results/droid/` | `run_20261125T034605Z` |
| Dynamic Memory V1 | `eval/results/droid_dynamic_memory_v1/` | `run_20261130T090550Z` |
| Dynamic Memory V2 | `eval/results/droid_dynamic_memory_v2/` | `run_20261130T090942Z` |

All three summaries report:
- **11,424 discovered interaction samples per method**
- **11,424 valid samples and 0 invalid samples per method**
- **952 trajectory IDs**, with 12 interaction windows per trajectory
- Ground-truth and prediction arrays with 3 camera views and 5 frames per interaction
- **171,360 real frames and 171,360 generated frames** used for FID
- Annotation root: `dataset_example/droid`
- Evaluator: all metric groups, CUDA `cuda:0`, frame stride 1, LPIPS AlexNet, local DROID detector and IoU tracker

The 952 trajectory IDs are the full validation set represented in these committed evaluation artifacts. This is different from the earlier pilot comparison on four DROID-subset trajectories.

### Metric availability

The summaries mark the major metric groups as available: pixel/SSIM, LPIPS, temporal, action, gripper transition, objects, physical candidates, FID, per-camera, cross-view object agreement and cross-view feature consistency.

However, **group availability does not mean every individual sample has a value for every metric**:
- Gripper-transition agreement has 10,666 unavailable entries in each run. The evaluator reports raw/video alignment failures; the expected relation is `raw_length == 3 * video_length - 2`, while examples have raw length 188 and video length 63.
- Physical-candidate metrics are unavailable for some samples when one or more cameras have no generated object detections.
- A small number of object metrics are unavailable for individual samples.
- FVD is unavailable in all three runs because no eligible 64-frame clips were reconstructed. Do not report FVD as zero.

## 4. Complete-validation results

The following values are the **unweighted arithmetic means of the 952 trajectory-level values** in each run's `metrics_per_trajectory.csv`. Every trajectory has 12 interaction samples in the file. These are trajectory-macro averages, not a pooled average over every pixel or frame.

Lower is better for LPIPS, FID, hallucination rate/severity, physical-violation candidate rate and cross-view feature error. Higher is better for PSNR, SSIM, temporal consistency, action–image-motion correlation and object persistence.

| Metric | Baseline | Dynamic V1 | Dynamic V2 | Best value |
|---|---:|---:|---:|---|
| PSNR ↑ | **23.3656** | 23.2700 | 23.2606 | Baseline |
| SSIM ↑ | **0.80419** | 0.80128 | 0.80218 | Baseline |
| LPIPS ↓ | **0.12532** | 0.12757 | 0.12700 | Baseline |
| Temporal consistency score ↑ | 0.99425 | 0.99479 | **0.99492** | V2 |
| Action–image-motion correlation ↑ | **0.52960** | 0.52611 | 0.52393 | Baseline |
| Object persistence ↑ | **0.49048** | 0.48702 | 0.48986 | Baseline |
| Object hallucination rate ↓ | **0.49600** | 0.49633 | 0.49708 | Baseline |
| Hallucination severity ↓ | **0.11743** | 0.11872 | 0.11989 | Baseline |
| Physical-violation candidate rate ↓ | **0.23211** | 0.23509 | 0.23472 | Baseline |
| Cross-view feature consistency error ↓ | **0.04264** | 0.04282 | 0.04271 | Baseline |

### FID

FID is computed at dataset level using TorchMetrics Inception-v3 features (2048 dimensions), with 171,360 real and 171,360 generated frames in each run.

| Method | FID ↓ |
|---|---:|
| Baseline | **2.63255** |
| Dynamic Memory V1 | 2.90502 |
| Dynamic Memory V2 | 2.83679 |

FVD is unavailable in these runs; no FVD comparison can be made.

## 5. Interpretation of the complete-validation results

1. **Baseline is strongest on most reported metrics.** It has the best PSNR, SSIM, LPIPS, action–image-motion correlation, object persistence, object hallucination rate, hallucination severity, physical-violation candidate rate and cross-view feature consistency error. It also has the lowest FID.
2. **V1 does not outperform baseline on the reported aggregate metrics.** Its temporal consistency score is slightly higher than baseline, but its other listed metrics are slightly worse.
3. **V2 has the highest temporal-consistency score**, but the difference is small: 0.99492 versus 0.99425 for baseline. Its other listed metrics are also slightly worse than baseline.
4. **The observed differences are small.** For example, the PSNR difference between baseline and V1 is about 0.096 dB, and the SSIM difference is about 0.0029. These should not be presented as large improvements.
5. **The complete-validation results do not support claiming that dynamic memory improves overall generation quality.** The current evidence instead shows that the implemented dynamic selectors are competitive with, but do not surpass, the fixed-memory baseline on these aggregate metrics.

The pilot four-trajectory subset results should not be used as the headline result now that the complete validation set has been evaluated. Small-subset trends did not carry over to the full validation set.

## 6. Metric definitions and caveats

- **PSNR / SSIM:** pixel-level fidelity and structural similarity between generated and reference frames; higher is better.
- **LPIPS:** learned perceptual distance; lower is better.
- **Temporal consistency score:** custom object-track/image-space diagnostic implemented by this evaluator; it is not a standard video benchmark metric.
- **Action–image-motion correlation:** correlation between recorded translation-step magnitude and generated image-space motion magnitude. It is descriptive and does not prove causal action response; camera and background motion can influence it.
- **Object persistence:** reference/generated detection matching diagnostic using the evaluator's detector and tracker.
- **Object hallucination rate:** fraction of generated detections unmatched to a reference detection. This measures detector disagreement, not confirmed semantic hallucination.
- **Hallucination severity:** area-based severity of unmatched generated detections, normalized by image area and frame count.
- **Physical-violation candidate rate:** image-space overlap proxy based on detected boxes. It is not proof of 3D collision or physical penetration.
- **Cross-view feature consistency error:** difference between reference and generated cross-camera feature-similarity diagnostics. It is not a direct measurement of 3D geometric consistency.
- **FID:** dataset-level frame-feature distribution distance; lower is better. It does not measure temporal coherence.
- **FVD:** unavailable for these runs; do not interpret a missing value as zero.

Detector-derived metrics are sensitive to missed detections, false detections, occlusion and viewpoint. Interpret them as proxies rather than ground-truth physical or semantic judgments.

## 7. Limitations

1. The complete-validation set is much stronger evidence than the four-trajectory pilot, but it is still one validation split and one set of rollout/evaluation settings.
2. No statistical significance test or confidence interval is included in the committed summaries. Small differences should be treated as descriptive.
3. Detector-dependent object and physical diagnostics can be affected by detector failures.
4. Gripper-transition agreement is unavailable for many samples because of raw/video alignment failures.
5. FVD is unavailable because eligible 64-frame clips could not be reconstructed.
6. FID measures frame distributions and does not establish temporal consistency.
7. The three runs use the same nominal evaluator settings and sample counts, but reproducibility should also preserve checkpoint identity, selector flags, configuration, random state and selected-memory-index logs.

## 8. Recommended next experiments

1. **Paired statistical analysis:** calculate per-trajectory paired differences (V1 − baseline and V2 − baseline), bootstrap confidence intervals and effect sizes for every key metric.
2. **Task/category breakdown:** compare methods by task or trajectory subgroup to see whether dynamic selection helps particular motion patterns even when the overall mean does not improve.
3. **Memory-selection diagnostics:** save and analyze selected indices, pose distances, action relevance and temporal coverage across the validation set.
4. **Ablations:** remove action relevance, recency, pose diversity and temporal-bin coverage one at a time.
5. **Failure-case review:** inspect matched videos for trajectories where V1/V2 differ most from baseline.
6. **Metric reliability:** investigate raw/video alignment for gripper transitions and detector misses affecting physical/object metrics.
7. **FVD pipeline:** fix or adapt clip reconstruction so valid clips can be formed before making video-distribution claims.

## 9. Current status

| Method | Implementation | Complete-validation evaluation |
|---|---|---|
| Baseline | Fixed indices `[0, 0, -8, -6, -4, -2]` | Completed: 11,424/11,424 valid |
| Dynamic Memory V1 | Pose/action/recency relevance + greedy pose diversity | Completed: 11,424/11,424 valid |
| Dynamic Memory V2 | Action-first slots + temporal-bin and pose diversity fill | Completed: 11,424/11,424 valid |
| V3 | Learned or more principled multi-objective selector | Not implemented |

## Source files and artifacts

- `models/memory/dynamic_memory_v1.py`
- `models/memory/dynamic_memory_v2.py`
- `inference/replay_dynamic_memory.py`
- `inference/replay_baseline.py` (older fixed-memory replay path)
- `eval/results/droid/run_20261125T034605Z/`
- `eval/results/droid_dynamic_memory_v1/run_20261130T090550Z/`
- `eval/results/droid_dynamic_memory_v2/run_20261130T090942Z/`
- `eval/results/droid_subset/` and the two `droid_subset_dynamic_memory*` runs (older pilot comparison only)
