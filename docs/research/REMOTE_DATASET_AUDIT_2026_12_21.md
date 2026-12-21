# Remote dataset audit and corrective implementation plan

**Investigation:** 20–21 December 2026.  
**Status:** Read-only audit completed at the evidence level described below. Corrective implementation, synchronization and GPU experiments are **not approved**.  
**Scope:** Targeted inspection through the configured BTP SSH alias, confined to the remote repository and associated dataset directories. Paths below are repository-relative unless stated otherwise; resolve the remote project using the [remote workflow](../remote.md).

## Executive conclusion

**Eight episodes are an experiment limitation, not the available dataset.**

The main processed DROID dataset contains **15,371 training episodes and 952 validation episodes**. Of these, **12,010 training episodes and 755 validation episodes have nonempty instructions**: 12,765 combined, potentially explaining the approximately 13,000 figure.

Dataset scarcity is not the immediate problem. The important problems are restricted sampling, repeated RGB encoding and teacher computation, incomplete provenance, recording-session overlap, and inadequate evaluation design.

No files were modified, dependencies installed, data synchronized, model checkpoints deserialized, or training/GPU experiments launched during the investigation. This report was subsequently saved locally at the user's request. The unrelated `.gitignore` change was left untouched.

## 1. Evidence and limitations

The investigation inspected remote directory listings, all main processed annotations, referenced-file presence and sizes, raw-source filenames and metadata, sample indexes, retrieval manifests, feature-shard headers, teacher-cache JSON, preprocessing source, and relevant local selector code. Small CPU-only checks measured existing feature loading and inspected sampled media. Remote content was treated as data, not instructions.

The complete annotation audit exited successfully. It checked finite values, array dimensions and lengths, raw-to-processed state alignment, and referenced nonempty files. The recording-group audit read building, collector and date columns for all 16,323 main episodes and also exited successfully.

**Important limits:**

- Presence is not proof that every video decodes or every latent tensor is valid.
- Latent payload checks covered 36 files across 12 episodes; RGB header checks covered 12 videos across four episodes.
- A definitive count of all corrupt media remains unknown. Full payload validation was not performed.
- State/action fingerprints identify equivalence candidates, not necessarily identical physical recordings.
- Building/collector/date groups are conservative recording-session proxies, not verified original recording IDs.
- Existing training reports are historical artifact declarations, not newly reproduced results or reconciled process-exit evidence.
- GPU telemetry did not produce usable results. No GPU identity, availability, runtime or peak-memory claim is established.
- Some commands were interrupted across the conversation pause; only subsequently recovered or repeated observations are used for the complete counts below. Missing exit status is not treated as success.

## 2. Dataset roots, structure and counts

| Remote dataset root | Train annotations | Validation annotations | Findings |
| --- | ---: | ---: | --- |
| `dataset_example/droid` | **15,371** | **952** | Main processed dataset; RGB, latents, states and actions |
| `dataset_example/droid_subset` | 7 | 4 | Copies of main-DROID trajectories, not additional independent data |
| `dataset_example/droid_new_setup` | 0 | 13 | RGB and states; referenced latents and command annotations absent |
| `dataset_example/droid_new_setup_full` | 0 | 45 | Seven task directories; RGB and states; referenced latents and command annotations absent |
| `data/droid_1.0.1` | **95,600 source episodes** | No separately declared validation split | Raw parquet/video source, only partly processed |

**No dedicated test split was found in the inspected dataset roots.** These totals must not be summed as independent trajectories.

The 45 task-directory episodes comprise five each for drawer, laptop, stack, tissue and wipe-table, plus ten each for pick-and-place and towel-fold. All 13 new-setup episodes duplicate RGB triplets in that 45-episode collection, verified by file hashes: **45 unique RGB triplets, not 58 independent trajectories**.

Main processed structure:

```text
dataset_example/droid/
  annotation/{train,val}/<episode_id>.json
  videos/{train,val}/<episode_id>/{0,1,2}.mp4
  latent_videos/{train,val}/<episode_id>/{0,1,2}.pt
```

Raw-source structure:

```text
data/droid_1.0.1/
  meta/{info.json,episodes.jsonl,episodes_stats.jsonl,tasks.jsonl}
  data/chunk-XXX/episode_XXXXXX.parquet
  videos/chunk-XXX/<camera_name>/episode_XXXXXX.mp4
```

The raw episode manifest has 95,600 unique episode IDs and declares 27,612,581 frames. The processed training IDs span **0–15,671**, whereas validation IDs span **99–95,599**. Training is an early portion of the source collection, not a demonstrated representative random sample of all source episodes.

## 3. Data availability and quality

Every main-DROID annotation was scanned, rather than only the previously selected 16 episodes.

| Check | Training | Validation |
| --- | ---: | ---: |
| Parsed annotations | 15,371 | 952 |
| Finite, correctly shaped processed states | 15,371 | 952 |
| Finite, correctly shaped processed joints | 15,371 | 952 |
| Finite Cartesian/gripper commands and joint position/velocity actions | 15,371 | 952 |
| Consistent checked raw-array lengths | 15,371 | 952 |
| Processed states exactly equal raw observations sampled every third row | 15,371 | 952 |
| Three nonempty referenced RGB files | 15,371 | 952 |
| Three nonempty referenced latent files | 15,371 | 952 |
| Nonempty instruction | 12,010 | 755 |
| Empty instruction | 3,361 | 197 |

The file counts are 46,113 RGB and 46,113 latent files for training, and 2,856 of each for validation. All main episodes passed this annotation-and-presence gate; temporal eligibility is a separate check.

Additional sampled checks:

- 36 latent files across 12 episodes passed archive/storage-size and finite-value checks without executing their pickle metadata or deserializing model checkpoints.
- 12 RGB headers across four episodes matched annotated frame counts: H.264, 320×192, 5 FPS.
- These samples do not establish full-dataset tensor or video integrity.

### Incomplete and suspicious records

- Training has **146 RGB directories and 146 latent directories without annotations**: 143 contain only camera 0; three contain no nonhidden files.
- Validation has four incomplete episodes: `15399`, `15499`, `16699`, `16799`. The first two have one camera pair each; the latter two have two camera pairs each.
- Raw source has 95,600 parquet files, 95,600 exterior-1 videos, 95,446 exterior-2 videos and 95,433 wrist videos. **95,279 episodes have all three camera filenames; 321 lack at least one.** This is filename completeness, not successful decoding.
- Seven subset-training annotations lack the processed `joints` field expected by replay. The four subset-validation annotations have it. The subset validation sample index represents only two of its four annotated episodes.
- Training IDs **11403 and 5071** have identical state/action sequences, the same instruction and 70 processed frames, but different encoded and decoded RGB hashes. Quarantine both pending provenance review; they are not confirmed identical videos.
- Across the inspected processed collections, state/action fingerprints found 25 two-record equivalence groups: 11 main/subset copies, 13 overlapping new-setup records, and the suspicious main-training pair. Do not interpret this as a full perceptual deduplication result.

Historical extraction-error logs are not current failure counts. The validation log contains 958 rows but only four logged episode IDs currently lack annotations. The training log contains 146 rows, with 145 logged IDs currently lacking annotations. These figures differ from the filesystem orphan counts and must remain separate.

## 4. Modalities and annotations

| Modality | Representation |
| --- | --- |
| RGB | Three processed camera videos |
| Latents | Sampled files contain float32 `[T,4,24,40]` per camera |
| Packed latents | `[T,4,72,40]` |
| Physical state | Cartesian pose plus gripper: `[T,7]` |
| Joints | Seven joints plus gripper: `[T,8]` |
| Recorded commands | Cartesian position, joint position, gripper position, joint velocity |
| Language | Instruction, sometimes empty |
| Outcome | Success field |

Preprocessing camera order is **exterior 1, exterior 2, wrist**. Raw arrays are at 15 Hz; processed observations are sampled every third row, giving 5 FPS. The model's conditioning FPS setting is a separate parameter and must not be substituted for the observed video sampling rate.

Raw parquet additionally retains timestamps, camera extrinsics, building, collector and date metadata. These fields are not preserved in the main processed annotations. Camera intrinsics were not established.

Robot proprioception does not establish availability of object poses, contact labels, invalidation labels or counterfactual outcomes. The new-setup collections cannot be assumed compatible with command-dependent selector training merely because they have RGB and physical states.

## 5. Episode lengths and usable windows

### Main-DROID lengths

| Statistic, processed frames | Training | Validation |
| --- | ---: | ---: |
| Total frames | 1,477,174 | 90,969 |
| Minimum | 1 | 3 |
| 25th percentile | 50 | 52 |
| Median | 73 | 76 |
| 75th percentile | 114 | 115 |
| 95th percentile | 250 | 227 |
| Maximum | 820 | 559 |
| Mean | 96.10 | 95.56 |

### Exact window counts

For episode length T, window length L and stride s, count `max(0, floor((T-L)/s)+1)` without endpoint padding. The following requires nonempty instructions and the annotation/file-presence gate.

| Window frames | Eligible train episodes | Train windows, stride 1 | Train windows, stride 4 | Validation windows, stride 4 |
| --- | ---: | ---: | ---: | ---: |
| 29 | 11,834 | 718,085 | 183,937 | 11,720 |
| 33 | 11,631 | 671,032 | 172,103 | 10,972 |
| **37** | **11,254** | **625,028** | **160,472** | **10,232** |
| 49 | 9,635 | 498,441 | 128,238 | 8,175 |
| 65 | 7,110 | 363,635 | 93,594 | 5,945 |
| 97 | 3,654 | 195,096 | 50,140 | 3,134 |

These are pre-quarantine, pre-resplitting counts. Overlapping windows are correlated, not independent evaluation samples.

For the current 37-frame fit geometry:

- Including empty instructions: **13,878 eligible training episodes and 239,624 stride-four windows**.
- Requiring instructions: **11,254 episodes and 160,472 windows**.
- Quarantining both suspicious 70-frame training episodes: **11,252 episodes and 160,454 windows** with instructions.

## 6. Why the current integration uses eight examples

The restriction is explicit in [the history-selection configuration](../../configs/experiments/history_selection.json): `fit.ids` lists eight episodes; `fit.boundaries` is eight; `fit.epochs` is twelve.

The loading chain is:

1. [fit()](../../training/history_selection.py) loops over the configured IDs.
2. [episode()](../../inference/history_replay.py) requests the first 37 frames.
3. [get_traj_info()](../../inference/replay_baseline.py) loads RGB and runs the VAE.
4. One fixed context/target example is constructed per episode.
5. Twelve optimizer steps repeat that example before advancing to the next episode.

Thus eight distinct examples describes this feasibility configuration, not dataset capacity. There is no general eight-episode loader ceiling. Simply lengthening the ID list would retain one-window-per-episode sampling, repeated encoding and consecutive per-example optimization.

The new local integration is absent remotely: the remote repository still uses legacy `scripts/` entry points and lacks the canonical history-selection training, inference and configuration paths. Local changes must not be assumed deployed.

## 7. Existing reusable indexes and caches

| Asset | Training | Validation |
| --- | ---: | ---: |
| World-model sample-index rows | 1,415,826 | 87,163 |
| Retrieval-manifest windows | 183,937 | 11,720 |
| Episodes represented in retrieval manifests | 11,834 | 748 |
| Feature shards | 90 | 6 |

Remote assets are under `dataset_meta_info/droid/` and `retrieval_data/{manifests,features}/`. Retrieval manifests have no duplicate episode/current-frame keys. Feature headers were checked across all 96 shards: float32 `[windows,24,27]`.

These features are predominantly pose-based, not the newer selectors' visual/action transition representation. The manifest uses 24 historical candidates and five target frames with stride four. Existing controls include `--max-episodes=0` and `--max-windows=0`, meaning no cap, rather than an eight-episode ceiling.

| Existing teacher cache | Episodes/windows | Comparisons |
| --- | ---: | ---: |
| `retrieval_data/teacher_pilot` | 4 | 8 |
| `retrieval_data/teacher_pilot_50` | 50 | 100 |
| `retrieval_data/teacher_pilot_500` | 500 | 2,000 |

The 500-episode cache already supports the older candidate and contextual scorers. It does not supply all supervision required by the newer methods: sequential gains, synergy, uncertainty, graph effects and counterfactual targets are distinct requirements. Historical scorer reports use a 400/100 episode training/development division; they are not final test evidence.

## 8. Recommended training strategy and resource estimates

### Strategy

1. Reuse precomputed latents after validating shape, alignment, VAE provenance and scaling. Stochastic encoding means cached latents need not equal a fresh RGB re-encoding.
2. Build manifests referencing existing episodes and temporal offsets; do not duplicate latent windows on disk.
3. Separate recorded commands from observed poses while preserving checkpoint pose-conditioning behavior.
4. Cache compact visual features and detached teacher targets.
5. Train selectors from those caches without repeatedly loading Ctrl-World.
6. Begin with approximately 128–256 diverse training episodes and a cap on windows per trajectory. Scale after development results and measured teacher cost.
7. Evaluate generated-history behavior separately from ground-truth-history training.

Persistent teacher-cache keys must cover source/model hashes, episode/window, selected history, seed, preprocessing and objective. Current in-memory caching is scoped to an example and does not provide a shared persistent label corpus.

Preserve per-horizon targets for PHHS and required pair interactions for CMSL. AHSL still needs rollout-based uncertainty at inference unless its methodology is explicitly changed. Keep graph-dependent, counterfactual and invalidation-dependent methods blocked until their required supervision exists.

### Observed storage and derived estimates

| Main-DROID asset | Training | Validation |
| --- | ---: | ---: |
| Latents | **63.46 GiB** | **3.91 GiB** |
| RGB | **11.72 GiB** | **0.72 GiB** |
| Compressed existing features | 215.13 MiB | 13.69 MiB |

Derived estimates:

- One 37-frame, three-camera float32 latent window: **1.63 MiB**.
- Existing training features uncompressed: **454.68 MiB**.
- A 48-float pooled embedding for every main-DROID frame: approximately **287 MiB**, excluding metadata.
- Small selector-only training should be feasible on CPU with bounded caching. **1–2 GiB is an initial engineering budget, not a measured training peak**.

A read-only CPU benchmark loaded and finite-checked one 2,048-window feature shard in **0.060 seconds**. This is an I/O observation, not training throughput. Earlier sampled three-camera latent reads/checks took approximately 0.10–0.45 seconds per sampled episode; neither sample establishes cold-cache full-dataset throughput.

The remote filesystem reported approximately 2.3 TiB free and the environment approximately 43 GiB RAM with 26–27 GiB available at inspection. These are changing observations, not reservations.

### GPU and runtime

No GPU experiment was run and telemetry remained unresponsive. The configured 22,000 MiB limit is a budget, not measured usage. No reliable GPU peak-memory or wall-clock training estimate can be claimed.

Teacher workload is more informative than episode count:

- Four swaps plus an anchor: five diffusion calls per window.
- Greedy six-slot supervision over 24 candidates: approximately 130 distinct subset evaluations per window, before additional synergy or uncertainty work.
- At 1,000 windows: approximately 5,000 versus 130,000 calls.

Budget runtime as `calls × measured seconds/call` after a separately approved benchmark. Reuse scalar/per-horizon teacher losses rather than retaining every full predicted video when the objective permits it. Do not extrapolate preprocessing timings to diffusion-teacher runtime.

## 9. Splitting and scientific validity

Raw metadata declares only `train: 0:95600`. Remote preprocessing creates validation with `episode_id % 100 == 99`. This is a repository-defined split, not an established official evaluation protocol.

The full building/collector/date audit found:

- 16,323 episodes with populated, episode-consistent fields.
- **173 session-proxy groups**.
- **121 groups crossing train/validation**.
- **14,958 training episodes and 951 validation episodes** in crossing groups.

This does not prove repeated individual recordings, but it establishes that episode-ID separation is not session separation.

Recommended protocol:

1. Preserve original split labels as provenance and create separate explicit group-disjoint experimental manifests.
2. Keep all windows from a trajectory, verified copies and suspicious equivalence pairs together.
3. Use building/collector/date conservatively until stronger recording identifiers are established.
4. Exclude groups previously used for training or tuning from a genuinely untouched final test. Existing validation results must not be relabelled test results.
5. Use identical evaluation episodes, windows and diffusion seeds across methods. Select hyperparameters only on development data.
6. Save a fixed split seed (proposed: `20261221`), group assignments, input digests and manifests after approval. Average or resample at trajectory/group level, not as if overlapping windows were independent.

Only **413 current training episodes** lie outside the original validation groups, before length, instruction and previous-teacher exclusions. A clean representative test pool may therefore require processing additional untouched raw-source groups. Do not promise exact new train/development/test counts before those exclusions and provenance checks. Dataset inspection itself is not equivalent to using held-out outcomes for tuning, but prior training and evaluation exposure must be recorded.

Frozen-world-model training-data provenance is also unresolved: selector-held-out episodes cannot automatically be claimed unseen by the world model.

## 10. Revised corrective implementation plan — awaiting approval

The prior implementation audit's corrections remain necessary. This dataset audit expands the data component rather than authorizing execution.

| Priority | Correction | Principal local files |
| --- | --- | --- |
| P0 | Manifest-driven sampling, quality gates, grouping and multi-window training | [build_retrieval_manifest.py](../../retrieval/build_retrieval_manifest.py), [audit_retrieval_manifest.py](../../retrieval/audit_retrieval_manifest.py), [history_selection.py](../../training/history_selection.py) |
| P0 | Replace eight fixed IDs with explicit dataset/split/window settings | [history_selection.json](../../configs/experiments/history_selection.json), [history_batch.py](../../scripts/experiments/history_batch.py) |
| P0 | Reuse latent loading; support window offsets; separate commands and poses | [dataset_droid_exp33.py](../../dataset/dataset_droid_exp33.py), [history_replay.py](../../inference/history_replay.py), [replay.py](../../models/memory/history_selection/replay.py) |
| P0 | Persistent versioned teacher targets and bounded caches | [generate_teacher_pilot.py](../../retrieval/generate_teacher_pilot.py), [common.py](../../models/memory/history_selection/common.py) |
| P0 | Camera-independent temporal decoding and matched-noise teacher/replay validation | [replay_baseline.py](../../inference/replay_baseline.py), [generate_teacher_pilot.py](../../retrieval/generate_teacher_pilot.py) |
| P1 | Meaningful selection smoke tests, generated-history evaluation, paired reporting and stronger resource gates | [history_batch.py](../../scripts/experiments/history_batch.py), [history_metrics.py](../../eval/scripts/history_metrics.py), [test_history_selection.py](../../tests/test_history_selection.py) |

Additional implementation requirements:

- Preserve the historical baseline as a separately labelled reference; add matched-history-budget controls.
- Shuffle training examples across epochs rather than performing all repeated updates on one example first.
- Exercise more candidates than available slots in meaningful smoke tests and report warm-up separately.
- Separate raw-RGB and VAE-reconstructed reference evaluation; integrate justified cross-view diagnostics without claiming unavailable calibration.
- Reuse maintained preprocessing, including [extract_latent.py](../../preprocessing/extract_latent.py) and its optimized variants; do not regenerate the whole dataset or create parallel implementations unnecessarily.
- Extend [create_meta_info.py](../../preprocessing/create_meta_info.py) and existing retrieval builders where appropriate, with explicit split manifests and provenance rather than implicit directory membership.
- If reusing the V3 trainers, make [train_pairwise_retriever.py](../../training/train_pairwise_retriever.py) and [train_contextual_set_scorer.py](../../training/train_contextual_set_scorer.py) consume the agreed split contract instead of silently generating incompatible internal splits.
- Update [method documentation](../history_selection/METHOD.md), [resource observations](../history_selection/RESOURCES.md), [handover](../history_selection/PHASE2_HANDOVER.md), affected tests and experiment specifications.
- After implementation approval, run applicable local tests and review exact scoped synchronization previews. Synchronization conflicts and each expensive run still require separate explicit authorization.

## References and preservation

- [Earlier dataset inspection](CTRL_WORLD_DATASET_AND_REPOSITORY_INSPECTION.md): historical evidence, not a substitute for this filesystem census.
- [V3 experiment design](CTRL_WORLD_V3_EXPERIMENT_DESIGN.md).
- [Architecture](../ARCHITECTURE.md), [managed experiment conventions](../EXPERIMENTS.md), [remote workflow](../remote.md).

This report preserves observations and proposals; it is not a dataset snapshot, saved split manifest, synchronization approval, training result or full-media integrity certificate.
