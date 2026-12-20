"""Laptop-only run ledger. Never execute the recorded workload."""
import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import zipfile

import btp_sync


def identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("Use letters, digits, underscores and hyphens for identifiers")
    return value


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_new(path: Path, data: dict) -> None:
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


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
    for key in ("experiment", "dataset", "architecture", "module"):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"Missing {key}")
    if type(settings.get("seed")) is not int or not isinstance(settings.get("options"), dict):
        raise ValueError("Expected an integer seed and an options object")
    version = identifier(input_version)
    path = run_path(settings["experiment"], run_id)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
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
    write_new(path / "metadata.json", dict(
        experiment=settings["experiment"], run_id=run_id, git_commit=revision,
        started_utc=now(), status="started", input_version=version,
        dataset=settings["dataset"], architecture=settings["architecture"], seed=settings["seed"],
        laptop_versions=versions, source_sha256=sources))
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
    write_new(path / "completion.json", dict(
        finished_utc=now(), exit_code=exit_code, status="failed" if exit_code else "completed",
        **evidence))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    begin = actions.add_parser("start")
    begin.add_argument("spec")
    begin.add_argument("run_id")
    begin.add_argument("--input-version", required=True)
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
        else:
            reports = {key: getattr(args, key) for key in
                       ("training_metrics", "evaluation_metrics", "checkpoint", "log")}
            print(finish(args.experiment, args.run_id, args.exit_code, reports))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
