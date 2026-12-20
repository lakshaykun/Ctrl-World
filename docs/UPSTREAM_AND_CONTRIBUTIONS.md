# Provenance

Local history points to 99fb206 as the likely [Control-World](https://github.com/Robert-gyj/Ctrl-World) boundary: the next commit (50a2071) starts the identifiable thesis changes. This is not a verified upstream release or a comparison with current GitHub. At audit time main and origin/main pointed at e372460; no separate upstream remote or local tags were present.

Before migration, 339 tracked paths at the inferred baseline became 533 (194 additions, seven committed modifications, no deletions). Additions included 56 synthetic replay files and 74 evaluation result entries, not just implementations.

- **Inherited:** core pipelines, UNet, world model, action adapter and weight, DROID loader, keyboard and policy rollouts, policy configuration, examples and metadata. Some now have new paths/imports.
- **Modified before migration (current paths):** configs/world_model.py, preprocessing/extract_latent.py, preprocessing/create_meta_info.py, inference/replay_baseline.py, training/train_wm.py (local edits only at the time of migration), README.md, requirements.txt and .gitignore. Baseline replay therefore means the project's baseline, not pristine upstream.
- **BTP:** optimized extractors, DROID benchmark, dynamic replay and selectors, evaluation framework, V3 retrieval and scorer experiments, launchers and research records.
- **Shared infrastructure:** local guarded workflow, structural tests and development guides.

Use Git history to trace renames before comparing with git show 99fb206:<historical-path>. Preserve original attribution and license.

## Evidence and limits

Reproduce the committed comparison with `git diff --name-status 99fb206 e372460`. The eighth change counted in the earlier working-tree audit was the trainer, not another committed difference. Core model code is inherited; import moves do not make its mathematics a thesis contribution. The bundled adapter weight was already present at the inferred boundary. Its training history and the exact correspondence of that boundary to an upstream release are unverified.

Experimental components include the V3 frozen-teacher pilot, candidate-only and contextual scorer training, and paired comparison. They depend on the modified replay pipeline and original model, but scorer preference accuracy is not rollout quality. Earlier evaluators in eval/scripts/legacy and extractor variants remain independently runnable research implementations, not recommended defaults. Historical hypotheses and archived notes do not establish successful experiments.
