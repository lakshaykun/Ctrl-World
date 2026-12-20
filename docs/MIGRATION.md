# Clean-break migration

The working tree based on e372460 now uses a single location for each implementation. Update external jobs and notebooks before running them. Run Python from the checkout root with `python -m package.module`; use `accelerate launch --module training.train_wm` for distributed training. Keep each program's own CLI arguments and use fresh output paths.

| Purpose | Canonical modules |
| --- | --- |
| Settings | configs.world_model, configs.policy_eval |
| Memory selectors | models.memory.dynamic_memory_v1, models.memory.dynamic_memory_v2 |
| DROID preparation | preprocessing.build_droid_benchmark, preprocessing.create_meta_info |
| Latents | preprocessing.extract_latent, preprocessing.extract_latent_optimized, preprocessing.extract_latent_optimized_v2 |
| World model and scorer training | training.train_wm, training.train_pairwise_retriever, training.train_contextual_set_scorer |
| Replay | inference.replay_baseline, inference.replay_dynamic_memory |
| Interactive rollouts | inference.rollout_keyboard, inference.rollout_interact_pi, inference.rollout_interact_pi_eval |
| Retrieval inputs | retrieval.build_retrieval_manifest, retrieval.audit_retrieval_manifest, retrieval.build_retrieval_features |
| Supervision | retrieval.generate_teacher_pilot, retrieval.analyze_teacher_pairs, retrieval.build_contextual_set_pairs |
| Scorer comparison | eval.scripts.compare_retriever_models |
| Historical evaluators | eval.scripts.legacy.ctrl_world_replay_auto_eval, eval.scripts.legacy.evaluate_video_metrics |

The two compound launchers are `bash scripts/experiments/run_inference_eval_v1.sh` and `bash scripts/experiments/run_inference_eval_v2.sh`. Offline evaluation remains `python -m eval.scripts.run_evaluation`. Teacher generation imports the dynamic replay agent directly. Research records use current paths; historical identifiers and results retain their original meaning.

Implementation moves preserve model and training logic, CLI defaults, checkpoint formats and data locations. No historical artifacts have been relocated. See [provenance](UPSTREAM_AND_CONTRIBUTIONS.md) and [validation commands](DEVELOPMENT.md).

The local inventory excludes deleted tracked paths and permits the DROID loader and its package initializer within dataset trees. Review imported dependencies alongside each entry point. Local inventory does not prove remote parity; deployment never removes old remote files. Follow the [remote workflow](remote.md) separately.

## Initial clean-break verification (before experiment tooling)

All 28 canonical files were present once in the 72-file local inventory. All 70 Python sources compiled. Five structural tests, 19 offline workflow tests and 45 evaluation tests passed (evaluation used temporary scikit-image and lazy-loader packages). All 450 historical artifact hashes matched. Eight moved modules passed live import and CLI help checks; 18 require torch, mediapy, accelerate or openpi, unavailable locally. No GPU execution, real checkpoint loading or remote operation was performed.

## Research workflow finalisation

Added explicit package initializers for the dataset, adapter and test suites. The source inventory is derived from eligible working files, not a fixed list. It now includes the [pilot specification](../configs/experiments/pairwise_droid_pilot.json) and excludes the local [recorder](../scripts/record_experiment.py), fetched results and benchmark outputs. Use the [ledger procedure](EXPERIMENTS.md) for future runs. Existing research implementations, weight locations and historical outputs remain unchanged in behavior.

The loader no longer imports unused OmegaConf (not in the pinned requirements), and the trainer imports CrtlWorld once. These import-only edits do not alter computation. Inherited absolute defaults still require review before running on a new machine.
