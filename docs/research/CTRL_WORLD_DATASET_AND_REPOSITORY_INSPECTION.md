> Paths below use the current layout. Commit identifiers refer to the original inspection.

# Ctrl-World: Dataset and Repository Inspection Notes

**Purpose:** Preserve verified inspection findings so future
implementation and research discussions can reuse them without repeating
the same checks.

**Project repository:** https://github.com/lakshaykun/Ctrl-World\
**Inspection date:** 2026-12-09\
**Dataset root used in the reported checks:** `dataset_example/droid`

> Scope note: This document separates directly observed command output
> and repository code from design proposals. It is not a claim that the
> proposed V3 method has been implemented or evaluated.

------------------------------------------------------------------------

## 1. Dataset layout observed

The dataset uses the following repository-compatible structure:

``` text
dataset_example/droid/
├── annotation/
│   ├── train/
│   │   └── <episode_id>.json
│   └── val/
│       └── <episode_id>.json
├── latent_videos/
│   ├── train/
│   │   └── <episode_id>/
│   │       ├── 0.pt
│   │       ├── 1.pt
│   │       └── 2.pt
│   └── val/
│       └── <episode_id>/
│           ├── 0.pt
│           ├── 1.pt
│           └── 2.pt
└── videos/
    └── ...
```

The reported filesystem checks found:

  -----------------------------------------------------------------------
  Check                                                   Observed result
  ------------------------------ ----------------------------------------
  Training annotation JSON files                                   15,371

  Validation annotation JSON                                          952
  files                          

  Latent files shown for initial   Three per episode (camera IDs 0, 1, 2)
  sample                         

  Training latent directory size                                    64 GB
  -----------------------------------------------------------------------

The three-camera file existence check was explicitly run for training
episode `0`, and all three files existed.

## 2. Annotation and temporal alignment

The sample training annotation `annotation/train/0.json` reported:

  Field                        Observed value
  -------------------------- ----------------
  `episode_id`                              0
  `video_length`                           56
  `len(states)`                            56
  State dimension                           7
  `len(joints)`                            56
  Joint dimension                           8
  Instruction (`texts[0]`)       Empty string

The original raw arrays stored in the same annotation had length 167:

-   `observation.state.cartesian_position`
-   `action.cartesian_position`
-   `action.joint_position`
-   `action.gripper_position`

The repository extraction code downsamples observations by `rgb_skip=3`,
producing a 5 FPS sequence from the original 15 Hz stream. In
`preprocessing/extract_latent.py`, states and joints are selected with `[::rgb_skip]`,
and their lengths are checked against the processed video frame count.

**Observed conclusion:** the sample's downsampled states, joints and
latent-video timeline are aligned at 56 steps. Do not directly mix the
167-step raw arrays with the 56-step latent timeline without explicitly
resampling.

## 3. Instruction audit

A full annotation audit reported:

  ------------------------------------------------------------------------
  Split        Total episodes          Empty      Non-empty          Empty
                                instructions   instructions     percentage
  ------------ -------------- -------------- -------------- --------------
  Train                15,371          3,361         12,010         21.87%

  Validation              952            197            755         20.69%

  **Total**        **16,323**      **3,558**     **12,765**     **21.81%**
  ------------------------------------------------------------------------

Examples of non-empty training instructions included:

-   Episode 1: `Put the blue block in the green bowl`
-   Episode 10: `Put the purple plush toy in the white bowl.`
-   Episode 10000:
    `Remove the straw from the orange bowl and put it on the table`

Examples of non-empty validation instructions included:

-   Episode 10099: `Put the yellow block into the  bowl`
-   Episode 10199: `Move the curtain to the right`

The source extraction code obtains the instruction using:

``` python
instruction = traj_data["tasks"][0]
```

and saves it in the annotation as:

``` python
"texts": [instruction]
```

The existing dataset loader reads `label['texts'][0]` for text
conditioning.

**Interpretation:** the empty string is preserved by the extraction
code. The available inspection supports the conclusion that the saved
annotation has an empty task string. It does not, by itself, prove why
the original source metadata had that value; confirming the original
source metadata would require inspecting the original metadata file.

**Important:** do not invent replacement instructions. Do not silently
treat empty language labels as valid natural-language prompts.

## 4. Latent tensor inspection

Two representative episodes were loaded with
`torch.load(..., map_location="cpu", weights_only=True)`.

  -------------------------------------------------------------------------------------
  Split /      Instruction     Video length Each camera tensor  dtype       Finite
  episode                                   shape                           values
  ------------ ------------- -------------- ------------------- ----------- -----------
  Train / 1    Non-empty                 89 `(89, 4, 24, 40)`   `float32`   Yes

  Validation / Non-empty                 63 `(63, 4, 24, 40)`   `float32`   Yes
  10099                                                                     
  -------------------------------------------------------------------------------------

All three camera tensors in both sampled episodes had the reported
shape, dtype, finite values and frame count.

The repository dataset loader concatenates the three camera latent
tensors along the height axis:

``` python
latent[:, :, 0:24] = camera_0
latent[:, :, 24:48] = camera_1
latent[:, :, 48:72] = camera_2
```

The resulting per-frame multi-view latent shape is:

``` text
(4, 72, 40)
```

For an episode of length `T`, the combined tensor has shape
`(T, 4, 72, 40)`.

**Scope limitation:** only two episodes were explicitly loaded and
shape-checked. The full audit checked annotation consistency and
referenced latent-file existence, but did not load every tensor to
verify every tensor's shape, dtype or finite values.

## 5. Repository files inspected

The following files were fetched from the repository default branch
during inspection.

  ----------------------------------------------------------------------------------------------------------------------
  File                                  Blob SHA observed                            Relevant behavior
  ------------------------------------- -------------------------------------------- -----------------------------------
  `preprocessing/extract_latent.py`   `7d810cebd0703bfbab3e19723e78e31109707808`   Reads DROID metadata and parquet
                                                                                     data; extracts three camera videos
                                                                                     and VAE latents; downsamples states
                                                                                     and joints by `rgb_skip`; writes
                                                                                     annotation JSON.

  `dataset/dataset_droid_exp33.py`      `61e36b8586414fe4efbef506021c1e9e31586152`   Loads three pre-encoded camera
                                                                                     latents, concatenates them to
                                                                                     `(T,4,72,40)` per frame, loads text
                                                                                     and state/action conditioning.

  `configs/world_model.py`                           `90ef91ea98bb21a4fed57486c58dfeb623422c95`   Defines `num_frames=5`,
                                                                                     `num_history=6`, `action_dim=7`,
                                                                                     `down_sample=3`, and default
                                                                                     `history_idx=[0,0,-12,-9,-6,-3]`.

  `models/memory/dynamic_memory_v1.py`            `d0a854f4e7ce380a6c327f67369e5afefbb80d81`   V1 heuristic dynamic memory
                                                                                     selection.

  `models/memory/dynamic_memory_v2.py`         `cb5b28124aa7414eb7058b68cc3b952971d9be77`   V2 action-first heuristic with
                                                                                     temporal coverage/diversity.

  `inference/replay_baseline.py`      `90ef91ea98bb21a4fed57486c58dfeb623422c95`   Replay rollout and world-model
                                                                                     conditioning; see discrepancy note
                                                                                     below.
  ----------------------------------------------------------------------------------------------------------------------

### Repository behavior relevant to V1/V2/V3

-   V1 and V2 are heuristic selectors; they do not train or update
    world-model weights.
-   The V1 selector combines pose relevance, upcoming-action relevance
    and recency, then applies a diversity penalty. It preserves the
    newest history candidate and returns selected memories in
    chronological order.
-   V2 uses action-first reserved slots, temporal bins and pose
    diversity, while retaining the newest memory.
-   The rollout code fetched during inspection contains a local
    hardcoded history index list:

``` python
history_idx = [0, 0, -8, -6, -4, -2]
```

-   `configs/world_model.py` separately defines:

``` python
history_idx = [0, 0, -12, -9, -6, -3]
```

**Important discrepancy:** the rollout's local hardcoded indices
override the apparent config default in the inspected code path.
Reconcile this deliberately before making comparisons. Do not assume
changing `config.history_idx` alone changes the replay selector.

The rollout constructs six historical latent conditions and passes the
current latent separately to the world-model call. Preserve this
conditioning interface when integrating another retrieval method unless
the model architecture is intentionally changed.

## 6. Dataset audit command outcomes

The user ran the following checks from the repository root:

``` bash
DATASET_ROOT="dataset_example/droid"

find "$DATASET_ROOT/annotation/train" -maxdepth 1 -name "*.json" | wc -l
find "$DATASET_ROOT/annotation/val" -maxdepth 1 -name "*.json" | wc -l
find "$DATASET_ROOT/latent_videos/train" -name "*.pt" | head -10
du -sh "$DATASET_ROOT/latent_videos/train"
```

Reported results:

``` text
TRAIN EPISODES: 15371
VALIDATION EPISODES: 952
TRAIN LATENT DIRECTORY SIZE: 64G
```

The annotation consistency audit reported no counts for the following
issue categories, meaning none were detected by that script:

-   State/video length mismatch
-   Joint/video length mismatch
-   Invalid state dimension (not 7)
-   Invalid joint dimension (not 8)
-   Missing latent files referenced by annotations
-   Invalid annotation JSON

The audit was a filesystem/annotation check. It did not establish that
every latent tensor is loadable or has the same shape.

## 7. Reproduction commands

### Count episodes and latent storage

``` bash
DATASET_ROOT="dataset_example/droid"
find "$DATASET_ROOT/annotation/train" -maxdepth 1 -name "*.json" | wc -l
find "$DATASET_ROOT/annotation/val" -maxdepth 1 -name "*.json" | wc -l
du -sh "$DATASET_ROOT/latent_videos/train"
```

### Count empty instructions by split

``` bash
python - <<'PY'
import json, glob

root = "dataset_example/droid"

for split in ["train", "val"]:
    files = glob.glob(f"{root}/annotation/{split}/*.json")
    empty = 0

    for path in files:
        with open(path) as f:
            a = json.load(f)

        texts = a.get("texts", [])
        instruction = texts[0] if texts else ""

        if not isinstance(instruction, str) or not instruction.strip():
            empty += 1

    print(
        f"{split}: {len(files)} total, {empty} empty, "
        f"{len(files)-empty} non-empty"
    )
PY
```

### Inspect a representative latent episode

``` bash
python - <<'PY'
import torch, json, os

root = "dataset_example/droid"

for split, episode in [("train", 1), ("val", 10099)]:
    with open(f"{root}/annotation/{split}/{episode}.json") as f:
        ann = json.load(f)

    print(f"\n{split} episode {episode}")
    print("instruction:", repr(ann["texts"][0]))
    print("video length:", ann["video_length"])

    for cam in range(3):
        path = os.path.join(root, ann["latent_videos"][cam]["latent_video_path"])
        latent = torch.load(path, map_location="cpu", weights_only=True)
        print(
            cam,
            tuple(latent.shape),
            latent.dtype,
            bool(torch.isfinite(latent).all()),
        )
PY
```

------------------------------------------------------------------------

## 8. Confirmed facts vs. unresolved checks

### Confirmed by reported output or inspected code

-   There are 15,371 training annotations and 952 validation
    annotations.
-   There are 3,361 empty-instruction training annotations and 197
    empty-instruction validation annotations.
-   The sample annotation has aligned state/joint lengths and 7D/8D
    dimensions.
-   The sampled raw observation/action arrays have 167 entries, while
    the downsampled video/state timeline has 56 entries.
-   Two sampled episodes have three finite `float32` latent tensors with
    shape `(T,4,24,40)`.
-   The dataset loader concatenates camera latents into `(T,4,72,40)`.
-   The model interface uses six history memories and a separate current
    latent in the inspected rollout.
-   V1/V2 are heuristic retrieval methods, not learned retrieval
    networks.

### Still to verify before large-scale training

1.  Inspect the original DROID metadata for episodes with empty
    `tasks[0]`; the saved annotation alone cannot establish the upstream
    cause.
2.  Verify latent tensor shapes, lengths, dtype and finite values across
    all episodes or a sufficiently large systematic sample.
3.  Verify train/validation episode IDs do not overlap.
4.  Verify the extraction split convention and whether the existing
    15,371/952 files exactly match it.
5.  Inspect the exact current rollout/model APIs before implementing V3
    integration.
6.  Verify how text conditioning behaves for empty strings in the actual
    model implementation.
7.  Verify the temporal meaning of each future index and the precise
    rollout evaluation window before generating teacher labels.

------------------------------------------------------------------------

## 9. Suggested next step

Use this document as the inspection baseline. Before implementation,
create a separate experiment-design note describing the V3 hypothesis,
retrieval candidate definition, teacher-label method, leakage controls,
ablations and evaluation protocol. Keep observations and design
decisions separate so later research writing can distinguish evidence
from proposals.
