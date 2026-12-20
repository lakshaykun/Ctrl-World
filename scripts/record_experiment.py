"""Laptop-only run ledger. Never execute the recorded workload."""
import argparse
import sys
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.experiment import validate
from scripts.experiment_runtime import (checked, dataset, digest_file, fingerprint, now,
                                        read, status, write_new)
from scripts import btp_sync


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Use letters, digits, underscores and hyphens for identifiers")
    return value


def run_path(experiment: str, run_id: str) -> Path:
    path = Path("outputs") / identifier(experiment) / identifier(run_id)
    if path.resolve() != path.absolute():
        raise ValueError("Run paths must not traverse symlinks")
    return path


def start(spec: str, run_id: str, input_version: str) -> Path:
    config = Path("configs/experiments") / (identifier(spec) + ".json")
    if (not btp_sync.allowed(str(config)) or config.resolve() != config.absolute()
            or not config.is_file() or config.stat().st_nlink != 1):
        raise ValueError("Expected a regular experiment specification")
    raw = config.read_bytes()
    if btp_sync.SECRET.search(raw):
        raise ValueError("Unsafe specification")
    settings = json.loads(raw)
    argv = validate(settings)
    version = identifier(input_version)
    path = run_path(settings["experiment"], run_id)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
    changes = subprocess.check_output(["git", "status", "--short", "-uall"], text=True).splitlines()
    changes = [line for line in changes if btp_sync.allowed(line[3:].split(" -> ")[-1])]
    data = dataset(Path(settings["options"]["--pairs"]), settings["dataset"])
    expected = version.lower() if re.fullmatch("[a-fA-F0-9]{64}", version) else None
    if expected and data.get("sha256") not in (None, expected):
        raise ValueError("Declared digest differs from local input")
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp)
        sources = btp_sync.snapshot(source, [])
        if sources.get(str(config)) != btp_sync.digest(raw):
            raise ValueError("Configuration changed or missing from inventory; use a fresh run")
        module = settings["module"].replace(".", "/") + ".py"
        if module not in sources:
            raise ValueError("Module missing from source inventory")
        path.mkdir(parents=True, mode=0o700)
        with zipfile.ZipFile(path / "source.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for name in sources:
                archive.write(source / name, name)
    versions = {"python": platform.python_version()}
    for name in ("torch", "numpy", "diffusers", "transformers", "accelerate", "scikit-image"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    write_new(path / "config.json", settings)
    write_new(path / "dataset_manifest.json", data)
    # Last file is the initialization commit point; partial directories are never reused.
    write_new(path / "metadata.json", dict(
        experiment=settings["experiment"], run_id=run_id, git_commit=revision,
        started_utc=now(), status="started", input_version=version,
        dataset=settings["dataset"], architecture=settings["architecture"], seed=settings["seed"],
        laptop_versions=versions, source_sha256=sources, source_id=fingerprint(sources),
        branch=branch or "DETACHED", eligible_changes=changes, spec=str(config),
        config_id=fingerprint(settings), config_sha256=btp_sync.digest(raw), argv=argv,
        dataset_manifest_id=fingerprint(data), expected_input_sha256=expected or data.get("sha256")))
    return path


def finish(experiment: str, run_id: str, exit_code: int, reports: dict) -> Path:
    path = run_path(experiment, run_id)
    if not (path / "metadata.json").is_file() or not 0 <= exit_code <= 255:
        raise ValueError("Expected an initialized run and observed exit code 0–255")
    evidence = {}
    for label, name in reports.items():
        if not name:
            continue
        file = path / name
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or file.resolve() != file.absolute() or not file.is_file()):
            raise ValueError(f"Expected an existing run-relative file for {label}")
        evidence[label] = name
        evidence[label + "_sha256"] = digest_file(file)
    write_new(path / "completion.json", dict(
        finished_utc=now(), exit_code=exit_code, status=status(exit_code), origin="operator",
        **evidence))
    return path


def verify_archive(path, meta, spec):
    with zipfile.ZipFile(checked(path / "source.zip")) as archive:
        if len(archive.namelist()) != len(meta["source_sha256"]):
            return False
        actual = {}
        for entry in archive.infolist():
            if entry.file_size > 2**21 or not btp_sync.allowed(entry.filename):
                return False
            actual[entry.filename] = hashlib.sha256(archive.read(entry)).hexdigest()
        return (actual == meta["source_sha256"] and fingerprint(actual) == meta["source_id"]
                and actual[meta["spec"]] == meta["config_sha256"]
                and json.loads(archive.read(meta["spec"])) == spec
                and fingerprint(spec) == meta["config_id"])


def plan(experiment, run_id, approved=False):
    path = run_path(experiment, run_id)
    meta, spec = read(path / "metadata.json"), read(path / "config.json")
    if (meta["run_id"] != run_id or spec["experiment"] != experiment
            or (path / "completion.json").exists() or not verify_archive(path, meta, spec)):
        raise ValueError("Incomplete, closed or altered run")
    if not meta["expected_input_sha256"]:
        raise ValueError("UNVERIFIED input: supply a trusted SHA-256 or provide the local input")
    with tempfile.TemporaryDirectory() as tmp:
        if btp_sync.snapshot(Path(tmp), []) != meta["source_sha256"]:
            raise ValueError("Source changed after recording")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != meta["git_commit"]:
        raise ValueError("HEAD changed after recording")
    original = read(path / "dataset_manifest.json")
    if fingerprint(original) != meta["dataset_manifest_id"]:
        raise ValueError("Dataset manifest altered")
    if original.get("sha256"):
        current = dataset(Path(spec["options"]["--pairs"]), spec["dataset"], original)
        if current.get("sha256") != meta["expected_input_sha256"]:
            raise ValueError("Local input changed after recording")
    review_id = None
    if approved:
        receipt = read(btp_sync.receipt_path(meta["source_id"]))
        review_id = receipt["review_id"]
        if receipt["source_id"] != meta["source_id"] or not re.fullmatch("[a-f0-9]{20}", review_id):
            raise ValueError("Approval receipt does not match source")
    result = dict(review_id=review_id, spec=meta["spec"], run_id=run_id, config_id=meta["config_id"],
                source_id=meta["source_id"], input_sha256=meta["expected_input_sha256"])
    if approved:
        write_new(path / "dispatch.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    begin = actions.add_parser("start")
    begin.add_argument("spec")
    begin.add_argument("run_id")
    begin.add_argument("--input-version", required=True)
    for name in ("plan", "command", "verify"):
        action = actions.add_parser(name)
        action.add_argument("experiment")
        action.add_argument("run_id")
        if name == "plan":
            action.add_argument("--dispatch", action="store_true")
        if name == "verify":
            action.add_argument("--evidence", type=Path, required=True)
            action.add_argument("--artifacts", type=Path)
            action.add_argument("--json", action="store_true")
    end = actions.add_parser("finish")
    end.add_argument("experiment")
    end.add_argument("run_id")
    end.add_argument("--exit-code", type=int, required=True)
    for label in ("training-metrics", "evaluation-metrics", "checkpoint", "log"):
        end.add_argument("--" + label)
    args = parser.parse_args()
    try:
        if args.action == "start":
            print(start(args.spec, args.run_id, args.input_version))
        elif args.action == "plan":
            print(json.dumps(plan(args.experiment, args.run_id, args.dispatch)))
        elif args.action == "command":
            import shlex
            print(shlex.join(validate(read(run_path(args.experiment, args.run_id) / "config.json"))))
        elif args.action == "verify":
            from scripts.reconcile import reconcile
            result = reconcile(run_path(args.experiment, args.run_id), args.evidence,
                               args.artifacts, verify_archive)
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                for key, item in result["checks"].items():
                    print(item["status"], key, item["reason"])
                print("Overall:", result["status"])
            if result["status"] != "PASS":
                raise SystemExit(1 if result["status"] == "FAIL" else 2)
        else:
            reports = {key: getattr(args, key) for key in
                       ("training_metrics", "evaluation_metrics", "checkpoint", "log")}
            print(finish(args.experiment, args.run_id, args.exit_code, reports))
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile, OSError, subprocess.CalledProcessError) as exc:
        if args.action == "verify":
            state = "UNVERIFIED" if isinstance(exc, (FileNotFoundError, KeyError)) else "FAIL"
            reason = f"Cannot validate evidence: {type(exc).__name__}"
            result = dict(status=state, checks={"evidence": dict(status=state, reason=reason)})
            print(json.dumps(result) if args.json else f"{state}: {reason}")
            raise SystemExit(2 if state == "UNVERIFIED" else 1)
        parser.error(str(exc))


if __name__ == "__main__":
    main()
