# Where code belongs

Run from the checkout root. Keep package initializers light: importing a namespace should not construct models or open datasets.

| Location | Responsibility |
| --- | --- |
| configs/ | World-model and policy settings; experiments/ is for portable run specifications |
| preprocessing/ | DROID benchmark, latent extraction variants and split metadata generation |
| dataset/ | Runtime DROID loader; not a store for downloaded episodes |
| models/ | Control-World, video pipelines, UNet and action adapter |
| models/memory/ | V1 and V2 selectors used by dynamic replay |
| inference/ | Baseline and dynamic replay, keyboard and policy interaction |
| retrieval/ | Manifest → audit → features → teacher → pair analysis → contextual examples |
| training/ | World-model training and the two independent scorer trainers |
| eval/scripts/ | Offline metrics, VLM success and paired scorer comparison; legacy/ is historical |
| scripts/experiments/ | Shell orchestration; scripts/ also holds laptop-only workflow tools |
| tests/, eval/tests/ | Structural and evaluation regressions respectively |

Training reads processed episodes and metadata. Replay uses a configured checkpoint to produce trajectories; offline evaluation consumes the resulting NPZ files, not the trainer. Teacher generation imports the dynamic replay agent. V3 compares learned scorers offline: it is not a new rollout mode. Scorer definitions remain in their original training and comparison implementations.

See [resource conventions](EXPERIMENTS.md), [provenance](UPSTREAM_AND_CONTRIBUTIONS.md) and the [path map](MIGRATION.md).

## Execution boundaries

- **Training:** DROID sample manifests and statistics select aligned latent, state and action sequences. The trainer constructs the Control-World model and conditions the spatiotemporal UNet on observations and actions. Accelerate handles training; the trainer owns its checkpoint and validation outputs.
- **Rollout:** replay or policy code selects history, prepares conditioning and invokes the diffusion pipeline. Baseline replay uses fixed history. Dynamic replay selects V1 or V2 only with the corresponding flag. The policy path can also require OpenPI and the bundled action adapter.
- **Evaluation:** NPZ discovery and validation precede per-sample metrics, aggregation and reporting. Annotation-dependent diagnostics require matching source data. VLM success is separate. See the [metric contracts](../eval/README.md).
- **Experiment records:** the laptop recorder uses the guarded source selector, never imports the model and never executes experiments. The independent WSL runner records actual remote versions and hashes. Compare both records before interpreting results.

## Deliberate non-consolidation

The candidate network maps 27 features through 128 and 64 hidden units to one score. The contextual network encodes six 27-D vectors per example and concatenates mean and max pooling. Trainers expose dimensions; the comparison code fixes dimensions and lacks the trainer's explicit set-shape check. Preserve both until saved state keys, normalization and predictions are tested together. Repeated normalization, rollout forward logic, latent file checks and atomic writes also remain separate: device, history ordering and restart semantics need fixtures before extraction.

The inherited adapter module includes training code but is also imported for Dynamics. Both configs point at the bundled weight; moving it would break resource resolution without real load tests. Preserve existing public names, including CrtlWorld and wm_args. Inherited absolute resource defaults, debug comments and apparently unused imports are cleanup candidates, not proof of dead code. The shared requirements cover several workflows; do not prune packages based on one CLI.
