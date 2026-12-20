# Reproducible runs

Choose a descriptive method, dataset and split, then a fresh run ID, e.g. outputs/dynamic_memory_v2_droid_val/20261220T080000Z/. Record the exact command, source revision and local changes, configuration, seed, input versions, checkpoint identities, split, metrics and exit status. Keep rollouts, evaluation, logs and newly trained checkpoints under that run where supported. Never reuse a run directory except for an intentional supported resume.

Use each program's actual CLI: world-model training accepts --output_dir, scorer trainers use --output-dir, and offline evaluation uses --output_dir. The compound launchers honor BTP_OUTPUT_DIR for rollouts and evaluation and BTP_RUN_DIR for logs. Remote runs follow [remote.md](remote.md), not local naming defaults.

Existing defaults have not been redirected. Preserve dataset_example/, dataset_meta_info/, synthetic_traj/, model_ckpt/, eval/results/, eval/weights/, logs/ and remote-results/. Keep pretrained resources in checkpoints/ and generated retrieval inputs in retrieval_data/. The bundled action-adapter weight stays in its original location. Historical records in [experiments](experiments/README.md) use canonical command paths; see [migration](MIGRATION.md).

## Laptop run ledger

Use Python 3.11+ at the repository root. This is a recorder, **not a launcher**. Review the [example](../configs/experiments/pairwise_droid_pilot.json) against the executable's help. The source snapshot captures defaults, including model and policy settings in configs/. The specification records the method, dataset, seed and explicit training or evaluation overrides; machine resource locations belong in approved CLI arguments. Record separate training and evaluation runs when their inputs or source revisions differ.

For example, with a prepared teacher feature file:

```bash
pairs=retrieval_data/teacher_pilot_500/analysis/teacher_pair_features.npz
version=$(sha256sum "$pairs" | cut -d' ' -f1)
id=$(date -u +%Y%m%dT%H%M%SZ)
run=$(python3 scripts/record_experiment.py start pairwise_droid_pilot "$id" --input-version "$version")
```

Stop if any step fails. Identifiers start with a letter or digit, then letters, digits, underscores or hyphens (64 characters total). Use immutable dataset releases or hashes; include model and split versions in the specification when applicable. Never include credentials. Start reserves outputs/experiment/run_id exclusively and writes:

- config.json: selected run specification; metadata.json: initial status, UTC start, commit, input version, seed, architecture, selected laptop dependency versions and per-file hashes.
- source.zip: reviewed default inventory contents, including local edits. It excludes data, weights, laptop helpers and explicitly selected extras outside that inventory. Record those extras' approved hashes separately. The commit alone cannot reproduce a dirty checkout.

For an authorized local run only, apply the options yourself. This example uses the trainer defaults recorded in source for omitted options:

```bash
test -n "$run" && test -f "$run/metadata.json" || exit 1
python -m training.train_pairwise_retriever --pairs "$pairs" --seed 42 --device cpu \
  --output-dir "$run/checkpoints" > "$run/training.log" 2>&1
code=$?
if [ "$code" -eq 0 ]; then
  python3 scripts/record_experiment.py finish pairwise_droid_pilot "$id" --exit-code "$code" \
    --training-metrics checkpoints/training_report.json --checkpoint checkpoints/best_pairwise_scorer.pt --log training.log
else
  python3 scripts/record_experiment.py finish pairwise_droid_pilot "$id" --exit-code "$code" --log training.log
fi
```

Use --evaluation-metrics for a run-relative summary file. Store videos and trajectories under artifacts/, metrics under metrics/ where supported, and reusable intermediate inputs in versioned retrieval_data/ directories. Record actual nonsecret arguments in a run-local note when they differ from the portable specification. The recorder does not validate numerical results or enforce seed use.

completion.json is the authoritative terminal record; metadata.json remains the immutable start record. Missing completion means unknown, even after a crash. Finish only once, with an observed exit code and existing run-relative evidence paths. Never reuse partial directories. For remote work use the same fresh ID, follow the [WSL procedure](remote.md), and keep downloaded originals in remote-results/. Copy only requested, reviewed reports into the local run or record their locations in a run-local note. The remote run.json, not laptop_versions, describes the actual WSL environment.
