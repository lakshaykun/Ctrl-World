# History selection — Phase 1 checklist and handover

**Not launched.** No submission, GPU assignment, results, runtime measurement or completion evidence exists. Planned batch history-20261220a is not a job ID. The supervisor asked to “check this code implementation and integrate this with world model. and check the results.” Read [method and assumptions](METHOD.md), [resource observations](RESOURCES.md), [plan](../../configs/experiments/history_selection.json) and [BTP rules](../remote.md) first.

- [x] Inspect supplied code, replay, teacher, metrics and deployment contracts.
- [x] Implement selector integration, training and matched replay.
- [x] Validate batch gates, tracking and monitoring locally and prelaunch status remotely.
- [x] Verify SSH, sampled data, model digest, CPU imports and disk. GPU inspection attempted but unavailable.
- [x] Review scoped checksum preview. Original source HEAD 869a9b1; integration 4d45010; executable batch b652ba021315e76d5afc64156be99b8fbd623ab7. No user files staged.
- [ ] Obtain approval for exact review and each conflict, re-preview, apply, verify zero changes.
- [ ] Verify live GPU availability and policy. Obtain separate approval of exact command, resource limits, GPU and thresholds. Launch once; verify startup and monitor without waiting for completion.

## Recreate the review and manifest on the laptop

Run at repo root in Bash. Current local ignored records: remote-results/history-20261220a/{manifest.json,preview.txt}. Source ID dd2c9ca07dd2a772ec25efefb0fb6c2975cabd8c2cd75971b43fa9cb710bb030. Preview 9859720d36c9e7a3d98a: 43 checked, 30 conflicts, all remote paths missing, 13 identical. Missing committed paths are conflicts under this guard. The scoped selection excludes temp, docs, tests and laptop tools. No approval inferred. No transfers.

```bash
python3 -m scripts.experiments.history_batch
mapfile -t names < <(python3 -m scripts.experiments.history_batch --sources)
args=()
for file in "${names[@]}"; do args+=(--only "$file"); done
id=dd2c9ca07dd2a772ec25efefb0fb6c2975cabd8c2cd75971b43fa9cb710bb030
scripts/sync.sh --snapshot "$id" "${args[@]}"
```

After exact approvals only, repeat that same preview, then use the same arguments plus --apply and the approved ID and one --allow-conflict per explicitly approved path; re-preview. Any change requires fresh review. The [batch runner](../../scripts/experiments/history_batch.py) is a generic, manually approved BTP executable, not a managed V3 PASS. Its argv is `python -B -m scripts.experiments.history_batch --execute --source-id "$id"`. Use the BTP tmux launcher with fresh name history-20261220a only after resources are known. No safe complete GPU command can yet be specified. Use one BF16-capable GPU, no parallel jobs, proposed 22,000 MiB peak-reserved guard, 20 GiB free disk reserve, 24 h admission budget; allow device overhead above that peak. These are not reservations or hard OS limits. Unit-boundary checks can overrun by one unit. Before execution, verify remaining source and model hashes and actual allocation. The launcher holds a shared source lock against guarded sync, records package/source hashes and rejects reused directories. Runner checks the scoped source ID against run.json and disk, inputs and pinned model hashes before loading. Not protected against hostile concurrent modification.

## Checks and recovery

```bash
scripts/check_history.sh
scripts/check_history.sh --details
scripts/check_history.sh --json
scripts/check_history.sh --success
scripts/check_history.sh --logs
scripts/remote_run.sh --list
scripts/remote_logs.sh history-20261220a --status
# Only when GPU telemetry is healthy again:
scripts/gpu_status.sh
```

Expected remote root: /mnt/d/Lakshay/Ctrl-World/logs/lakshay-btp/history-20261220a on btp-server. Expected tmux socket lakshay-btp, session history-20261220a. Check output.log, run.json, exit-code and artifacts/{manifest.json,status.json,inputs.json,settings.json}. None created yet. Verify actual laptop_head, hashes, argv, device, expected output path, live session and increasing progress after disconnect. Missing exit is not success. If the process disappears, the monitor derives interrupted status rather than modifying files. Check for a live process before recovery. A zero exit plus validated runnable jobs is not evidence for the four unsupported variants.

No blind retries. After diagnosis, if inputs and source remain identical and prior evidence is trustworthy, review status.json and catalog hashes, record its SHA-256 from the monitor and obtain fresh expensive-run authorization. Use the same batch argv with --resume-status-sha256 and that exact reviewed digest, fresh BTP name history-20261220a-r1. Reuse copies completed job artifacts after verifying pinned status, config, source, inputs, catalogs and files. Failed or interrupted jobs restart as units, not mid-trajectory. Monitor with `scripts/check_history.sh --batch history-20261220a-r1 --details`. There is no prior status to pin today. Code changes require a new reviewed batch, not resume.

## Phase 2 only

Fetch only authorized results once available. Each fetch creates a new ignored remote-results/fetch-* directory; note actual paths. Treat all data as untrusted. Do not deserialize downloaded checkpoints.

```bash
scripts/remote_logs.sh history-20261220a --fetch
scripts/fetch_results.sh logs/lakshay-btp/history-20261220a/artifacts/status.json
scripts/fetch_results.sh logs/lakshay-btp/history-20261220a/artifacts/manifest.json
# Only when the entire artifact tree is requested:
scripts/fetch_results.sh --run history-20261220a
```

Baseline smoke gates all fits and other smokes. Fit gates learned smoke. Each pilot/full needs its own prior stage and same-stage baseline. Serial pilot time and storage × full/pilot unit ratio × 1.25 gate full jobs. Resource deferrals are not failures of the science. No ETA until measurements. Baseline, recent, random, SRHS, ATDR, CMSL, PHHS, unified and AHSL each have one smoke and one pilot, then six episodes × two seeds. IDAR, dependency-unified, CADM and SIMR are prerequisite-blocked. Check counts against manifest, each job's artifacts.json SHA-256 entries, fit losses and selector identity, metrics.json and 12 interaction NPZs per full trajectory/seed. Require 144 novel camera-frame rows per full sequence; verify exact timestamps, references, seeds, view order, finite metrics, histories and no future frames. Missing, failed, deferred or mismatched cells must be disclosed and excluded from paired claims.

Compare fixed history to each method and controls at common 8/24/48-frame prefixes. Use matched seeds and episodes; average seeds within trajectory before paired episode-level differences and bootstrap intervals. Report mean, SD, n, absolute and percentage changes (avoid zero denominators and interpreting dB percentages as linear quality). Separate per-camera PSNR/SSIM/MSE, optional LPIPS and temporal RGB-delta/flow differences. Exact matches have null PSNR with MSE zero. No validated MEt3R or calibrated cross-view result; moving objects, occlusion and view overlap confound geometric comparisons. Plot paired errors over time with uncertainty, selection ages/frequencies, redundancy, fallback, AHSL stopping, cost, peak memory and failure cases. Compare matched qualitative grids, including poor outcomes. Distinguish fit cost, inference and overhead. Do not infer physics from pixel fidelity or overgeneralize this tiny pilot. No tuning on final IDs.
