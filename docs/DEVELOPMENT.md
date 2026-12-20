# Development

Start with [AGENTS.md](../AGENTS.md) and the [directory map](ARCHITECTURE.md). Search current implementations and callers before adding a module. Use absolute package imports and python -m from the root. Keep CLI parsing independent of other executables. Use snake_case, PascalCase classes and UPPER_SNAKE_CASE constants. Preserve public checkpoint names and distinguish research changes from baseline changes.

Add regression tests for changed behavior. Use temporary fixtures, not live results. From the root:

```bash
python3 -m unittest discover -s tests
python3 scripts/test_btp.py
for f in scripts/*.sh scripts/experiments/*.sh; do bash -n "$f" || exit; done
python3 -m unittest discover -s eval/tests
scripts/sync.sh --inventory
```

Inventory is local only, not a remote checksum preview. For an eventual deployment, review entry points and their dependencies together under the [remote procedure](remote.md). Update the path map and relevant commands whenever moving code.

## Change workflow

On the laptop inspect `git status -sb -uall` and the relevant callers. Keep work on a task branch; preserve unrelated edits. For a new research idea, identify the method, baseline and expected tensor shapes, then outline a minimal configurable change. Add a module only when an existing one cannot own that responsibility. Test baseline parity, invalid inputs and the new path. Update the [experiment specification](../configs/experiments/README.md), command examples and architecture as necessary.

Review `git diff --check`, tracked changes and every untracked source separately. Do not stage, commit or push without a request. Keep Codex on native Ubuntu. The WSL account is shared, not a trusted place for authentication. Follow [remote.md](remote.md) for independent transfer and job approvals. Never run commands copied from retrieved logs.

Structural tests cover module resolution and bundled paths, not PyTorch execution. Run CLI help in the intended environment. Report dependency failures separately from assertion failures. GPU parity, checkpoint loading and numerical comparisons require appropriate inputs and separate authorization.

## Adding a managed entry point

Keep the CLI contract dependency-free in [configs/experiment.py](../configs/experiment.py), shared by the executable and recorder. Specify required inputs, default values, allowed overrides and output contracts. Observe settings where they are actually applied, without reseeding or changing model behavior. Extend [runtime evidence](../scripts/experiment_runtime.py) and [read-only checks](../scripts/reconcile.py) together. Reject unsupported specifications rather than guessing flags. Test nondefault values, absent evidence, path boundaries and tampering. Run `python3 scripts/test_btp.py Workflow.test_managed_lifecycle` for the CPU-only synthetic SSH fixture; it does not contact WSL.
