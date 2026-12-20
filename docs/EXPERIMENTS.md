# Experiment lifecycle

A **PASS** means the checked evidence agrees, not that a result is scientifically valid or bitwise reproducible. The shared machine is not a trusted attestation service. Never put credentials, private environment settings or absolute machine paths in a specification or CLI. Run commands below from the laptop checkout using Python 3.11+.

## Coverage

| Entry point | Evidence |
| --- | --- |
| `training.train_pairwise_retriever`, `training.train_contextual_set_scorer` | Managed CLI, one NPZ input, training configuration, observed seed calls, episode validation, final best checkpoint and report |
| `tests.synthetic_experiment` | Managed CPU-only proof of the same lifecycle using a tiny byte file, Python RNG and a non-model artifact |
| World-model training, inference, preprocessing, retrieval, standalone comparison, offline and VLM evaluation | Existing independent CLIs. Generic runner records command, packages, selected source hashes, logs and exit status. No managed PASS; record additional inputs, settings and results manually. |

The managed contract lives in [configs/experiment.py](../configs/experiment.py). Each scorer uses its actual parser there, with unchanged legacy defaults. The [example](../configs/experiments/pairwise_droid_pilot.json) separates research identity, architecture, optimizer/loss and evaluation protocol from CLI overrides, resource minima and dependency expectations. World-model settings remain in [world_model.py](../configs/world_model.py) and [policy_eval.py](../configs/policy_eval.py), not in scorer settings. Runtime GPU selection and location belong to the runner.

Use a descriptive method_dataset_split experiment name and a fresh UTC run ID. Names use 1–64 letters, digits, underscores or hyphens, starting with an alphanumeric. Use an explicit CPU or CUDA device, integer seed and project-relative input. Unknown flags, incompatible architecture, incorrect types and incompatible fixed settings are errors. Omitted optional flags use the shared parser defaults. Dependencies use installed distribution names and an exact version or `*` (presence only). The example uses historical AdamW weight decay **0.0001**, not 0.00001.

## 1. Record the run

Inspect the spec, Git status, tests and inventory. If the input exists locally the recorder independently hashes it. Otherwise supply a trusted 64-hex SHA-256 from the data producer; it is an expectation until matched remotely. A label alone never verifies missing data.

```bash
exp=pairwise_droid_pilot
id=$(date -u +%Y%m%dT%H%M%SZ)
pairs=retrieval_data/teacher_pilot_500/analysis/teacher_pair_features.npz
digest=$(sha256sum "$pairs" | cut -d' ' -f1)
python3 scripts/record_experiment.py start "$exp" "$id" --input-version "${digest:?}"
python3 scripts/record_experiment.py plan "$exp" "$id"
python3 scripts/record_experiment.py command "$exp" "$id"
```

Stop on errors. Use the printed source_id as SOURCE_ID below. The command is for review, not eval. The laptop creates outputs/experiment/run_id exclusively:

- config.json: **declared** settings. metadata.json: initialization time, HEAD, branch, eligible Git changes, per-file SHA-256, configuration and inventory identities, planned argv and selected laptop versions. It is written last; an incomplete directory is not a usable run. Use a new ID, never reset or reuse one.
- source.zip: eligible working bytes, not just committed files. Includes eligible untracked changes; missing paths are excluded. Does not archive Git internals, excluded laptop tools, weights, secrets, datasets or ignored outputs. Review content; pattern filters cannot detect every secret.
- dataset_manifest.json: logical name, local path, size, format, SHA-256 and file stamps, or UNVERIFIED. The shared dataset utility streams files in MiB blocks and supports sorted directory manifests over relative names, sizes and hashes. The current scorers require files, not directories. Remote preflight hashes independently; subsequent checks reuse unchanged size/time/device/inode stamps on the same host. This is not protection against hostile filesystem changes.
- dispatch.json: one-time binding to the guarded approval receipt when the runner submits. Submission does not establish execution. If interrupted, inspect the existing job before considering a new run. No automatic retries.

## 2. Review and deploy only after authorization

See [remote safety and approval](remote.md). First preview `scripts/sync.sh --snapshot "$SOURCE_ID"`. Obtain explicit approval of the exact ID and separate approval for **each** conflict. Repeat the identical preview. If anything changes, stop for fresh review. Only then use the same selection with `--apply REVIEW_ID` and one `--allow-conflict FILE` per authorized conflict. Repeat the preview and require zero differences. A zero-change approved apply can bind an already-identical destination. Snapshot mode requires the complete recorded inventory for managed runs. An ordinary scoped deployment alone does not authorize one.

## 3. Run the reviewed command

Check disk, RAM, GPU workloads, dependencies, input identity and fresh paths. Obtain **separate** approval of the exact workload and resources. Example CPU training command, not an authorization:

```bash
scripts/remote_run.sh --experiment "$exp" --tmux --approved-expensive "$id" -- \
  python -m training.train_pairwise_retriever --batch-size 256 --device cpu \
  --epochs 50 --learning-rate 0.0001 --margin 0.2 --pairs "$pairs" \
  --patience 8 --val-fraction 0.2 --weight-decay 0.0001 --seed 42 --output-dir '{output}'
```

Use the exact argument order printed by command. Before running, the laptop checks the archive, current source, HEAD, input and local receipt. WSL checks remote source identity, specification, expanded arguments, input digest, packages, resource minima and output freshness. A CUDA spec also requires approved GPU thresholds. The lock is cooperative and a GPU sample is not a reservation.

## 4. Inspect and retrieve

```bash
scripts/remote_logs.sh "$id"
scripts/remote_logs.sh "$id" --status
scripts/remote_logs.sh "$id" --fetch
scripts/fetch_results.sh --run "$id"
```

Retrieve only requested files. The last two commands print **different** fresh directories. Set EVIDENCE to the logs download and ARTIFACTS to the artifact download. Do not execute downloaded files. For large runs inspect metadata first; omitted artifact bytes cannot receive independent verification.

- run.json records **observed** remote paths, hostname, Python, OS/kernel, package versions, visible device, thresholds, launch arguments, hashes, review identity and resource samples. CUDA jobs distinguish the PyTorch build, installed runtime package, driver and loaded runtime version (integer from cudaRuntimeGetVersion). Laptop HEAD is not a remote Git revision.
- inputs.json records preflight file evidence. effective.json records **effective** parsed arguments, defaults, resolved paths, observed optimizer and loader settings, parameter shapes, precision, device, deterministic mode and seed instrumentation. Python/NumPy/CUDA/split seeds describe calls, not reconstructed RNG state. Torch and loader initial seeds are queried. No deterministic setting is forced.
- artifacts.json binds run, dataset, validation protocol and checkpoint digest to report values. Each artifact has a size, SHA-256, modification and observation times. The first checkpoint save is observed separately from later best-epoch updates. Small JSON/CSV values are recorded; large files, NPZ, video and model binaries are hashed without deserialization. The monitor never copies or replaces checkpoints.
- execution.json binds final input digest, manifest hashes, exit code, status and finish time. exit-code is independently required. Interrupted statuses include 129, 130, 137 and 143; missing status is never success. A rejected preflight or abrupt termination may leave partial evidence.

## 5. Reconcile read-only

```bash
python3 scripts/record_experiment.py verify "$exp" "$id" --evidence "$EVIDENCE" --artifacts "$ARTIFACTS"
( set -C; python3 scripts/record_experiment.py verify "$exp" "$id" --evidence "$EVIDENCE" \
    --artifacts "$ARTIFACTS" --json > "outputs/$exp/$id/verification_report.json" )
```

The verifier prints only; the shell creates the report without overwriting one. Exit 0 = PASS, 1 = FAIL, 2 = UNVERIFIED. Missing critical evidence prevents PASS. An absent optional operator note is NOT_APPLICABLE. Failures take precedence. Only the managed report can establish agreement; a supplied exit code alone cannot.

For local operator annotations use `python3 scripts/record_experiment.py finish "$exp" "$id" --exit-code "$code"` once with the observed process status, optionally supplying existing run-relative --training-metrics, --evaluation-metrics, --checkpoint or --log files. This creates completion.json with hashes; it does not override remote evidence. Legacy records remain historical and cannot be retroactively verified.

Keep historical datasets and results in place. New reusable retrieval inputs go in retrieval_data/, pretrained resources in checkpoints/, local runs in outputs/, and downloaded originals in remote-results/. For standalone comparisons explicitly select the actual pair files, both checkpoints and a new output; do not infer model identity from default paths. See [research records](experiments/README.md).
