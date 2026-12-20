"""Shared observation primitives. Never execute commands from experiment metadata."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from configs.experiment import CONTRACTS, PROBE, relative_name, validate


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_new(path, data):
    """Publish a complete JSON file atomically without replacing a prior run."""
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def checked(path):
    path = Path(path)
    if ".." in path.parts or path.resolve() != path.absolute():
        raise ValueError("Unsafe path or symlink")
    return path


def read(path):
    path = checked(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Expected a regular metadata file of at most 64 MiB")
    return json.loads(path.read_text())


def stamp(path):
    stat = checked(path).stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino]


def digest_file(path):
    digest = hashlib.sha256()
    with checked(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def leaves(root):
    for path in sorted(checked(root).iterdir()):
        checked(path)
        if path.is_dir():
            yield from leaves(path)
        elif path.is_file():
            yield path
        else:
            raise ValueError("Non-regular file")


def dataset(path, identity, previous=None):
    """Hash each input once. Only reuse same-host stamps within a run."""
    path = checked(path)
    record = dict(identifier=identity, path=str(path.absolute()), status="UNVERIFIED")
    if not path.exists():
        return record
    directory = path.is_dir()
    files = {}
    for item in leaves(path) if directory else [path]:
        name = relative_name(str(item.relative_to(path)) if directory else item.name)
        before = stamp(item)
        if not item.is_file():
            raise ValueError("Expected regular input")
        old = (previous or {}).get("files", {}).get(name, {})
        digest = old["sha256"] if old.get("stamp") == before else digest_file(item)
        if stamp(item) != before:
            raise ValueError("Input changed during hashing")
        files[name] = dict(size=before[0], sha256=digest, stamp=before, format=item.suffix)
    if not files:
        return record
    digest = (fingerprint({k: [v["size"], v["sha256"]] for k, v in files.items()})
              if directory else files[path.name]["sha256"])
    return dict(record, status="OBSERVED", sha256=digest, files=files,
                size=sum(v["size"] for v in files.values()), format="directory" if directory else path.suffix)


def checkpoint_saved(epoch):
    """Observe the first completed save; subsequent best-epoch updates stay native."""
    if os.environ.get("BTP_MANAGED"):
        path = Path(os.environ["BTP_RUN_DIR"]) / "first_save.json"
        if not path.exists():
            write_new(path, dict(epoch=epoch, observed_utc=now()))


def observe(args, architecture, seeds, **details):
    if not os.environ.get("BTP_MANAGED"):
        return
    run = Path(os.environ["BTP_RUN_DIR"])
    parsed = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    info = read(run / "run.json")
    overrides = [k[2:].replace("-", "_") for k in info["declared"]["options"]]
    defaults = {k: v for k, v in parsed.items() if k not in overrides + ["seed", "output_dir"]}
    write_new(run / "effective.json", dict(parsed=parsed, defaults=defaults, seeds=seeds,
              architecture=architecture, run_id=run.name,
              input_path=str(args.pairs.resolve()), output_path=str(args.output_dir.resolve()), **details))


def observe_scorer(args, model, optimizer, loader, torch, seeds, train_eps, val_eps):
    if not os.environ.get("BTP_MANAGED"):
        return
    group = optimizer.param_groups[0]
    param = next(model.parameters())
    seeds.update(split=args.seed, loader=loader.generator.initial_seed())
    observe(args, type(model).__name__, seeds, device=param.device.type, precision=str(param.dtype),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            parameters={k: list(v.shape) for k, v in model.named_parameters()},
            optimizer=type(optimizer).__name__, learning_rate=group["lr"], weight_decay=group["weight_decay"],
            optimizer_group={k: v for k, v in group.items() if k != "params"
                             and isinstance(v, (float, int, str, tuple, type(None)))},
            loss="ranking_hinge", evaluation="episode_holdout",
            split_sha256=fingerprint([sorted(map(str, train_eps)), sorted(map(str, val_eps))]),
            batch_size=loader.batch_size, workers=loader.num_workers, drop_last=loader.drop_last,
            sampler=type(loader.sampler).__name__)


def artifacts(root):
    result = {}
    for file in leaves(root):
        name = relative_name(str(file.relative_to(root)))
        before = stamp(file)
        if file.stat().st_nlink != 1:
            raise ValueError("Linked artifact")
        info = dict(size=before[0], modified_ns=before[1], sha256=digest_file(file),
                    format=file.suffix, observed_utc=now())
        # Never unpickle checkpoint or object-array contents.
        if file.suffix in {".json", ".csv"} and before[0] <= 2**21:
            if file.suffix == ".json":
                info["values"] = read(file)
            else:
                with file.open(newline="") as stream:
                    info["values"] = list(csv.DictReader(stream))
        if before != stamp(file):
            raise ValueError("Artifact changed during hashing")
        result[name] = info
    return result


def environment(info):
    info.update(os_release=platform.freedesktop_os_release().get("PRETTY_NAME"),
                kernel=platform.release(), disk_mib=shutil.disk_usage(".").free // 2**20,
                ram_mib=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024,
                torch=info["packages"].get("torch"), cuda_build=None, driver=None, gpu_model=None)
    if info["gpu"]:
        row = subprocess.check_output(["nvidia-smi", "-i", info["gpu"],
              "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True, timeout=10)
        info["gpu_model"], info["driver"] = row.strip().rsplit(", ", 1)


def preflight(plan, info):
    spec = read(Path(relative_name(plan["spec"])))
    argv = validate(spec)
    output = info["output_dir"]
    if (info["argv"] != argv[:-1] + [output] or info["run_id"] != plan["run_id"]
            or fingerprint(spec) != plan["config_id"]):
        raise ValueError("Run, configuration or execution arguments differ from snapshot")
    device = spec["options"].get("--device", "cpu")
    if device != ("cuda" if info["gpu"] else "cpu"):
        raise ValueError("Managed runs require an explicit matching device")
    for name, expected in requirements(spec).items():
        actual = info["packages"].get(name)
        if not actual or expected not in ("*", actual):
            raise ValueError(f"Missing or incompatible dependency: {name}")
    if spec["module"] != PROBE:
        import torch
        info["cuda_build"] = torch.version.cuda
        info["cuda_runtime_package"] = next(
            (v for k, v in info["packages"].items() if k.startswith("nvidia-cuda-runtime-")), None)
        if info["gpu"]:
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable")
            # Ask the loaded runtime, not the driver's supported CUDA ceiling.
            import ctypes
            runtime = ctypes.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
            version = ctypes.c_int()
            if runtime.cudaRuntimeGetVersion(ctypes.byref(version)) != 0:
                raise ValueError("Cannot determine CUDA runtime version")
            info["cuda_runtime"] = version.value
    for key, limit in spec.get("resources", {}).items():
        if info[key[4:]] < limit:
            raise ValueError(f"Insufficient {key}")
    data = dataset(Path(spec["options"]["--pairs"]), spec["dataset"])
    if data.get("format") == "directory":
        raise ValueError("This entry point expects a regular pairs file")
    write_new(Path(info["run_dir"]) / "inputs.json", data)
    if not data.get("sha256") or data["sha256"] != plan["input_sha256"]:
        raise ValueError("Missing or mismatched dataset")
    if any(checked(Path(output)).iterdir()):
        raise ValueError("Output directory no longer empty")
    info.update(plan=plan, dataset_sha256=data["sha256"], declared=spec, preflight_utc=now())


def requirements(spec):
    base = {} if spec["module"] == PROBE else {"torch": "*", "numpy": "*"}
    return base | spec.get("dependencies", {})


def status(code):
    return "completed" if code == 0 else "interrupted" if code in (129, 130, 137, 143) else "failed"


def finalize(run, code):
    run = checked(run)
    info = read(run / "run.json")
    before = read(run / "inputs.json")
    path = Path(relative_name(info["declared"]["options"]["--pairs"]))
    if str(path.absolute()) != before["path"]:
        raise ValueError("Input path changed")
    current = dataset(path, before["identifier"], before)
    effective = read(run / "effective.json") if (run / "effective.json").exists() else {}
    files = artifacts(run / "artifacts")
    _, checkpoint, metrics = CONTRACTS[info["declared"]["module"]]
    checkpoint_id = files.get(checkpoint, {}).get("sha256")
    if checkpoint in files:
        first = run / "first_save.json"
        files[checkpoint].update(first_save=read(first) if first.exists() else None,
                                 training_run=run.name, architecture=effective.get("architecture"),
                                 best_epoch=files.get(metrics, {}).get("values", {}).get("best_epoch"))
    if metrics in files:
        files[metrics].update(evaluation_run=run.name, checkpoint_sha256=checkpoint_id,
                              dataset_sha256=before["sha256"], evaluation=effective.get("evaluation"))
    write_new(run / "artifacts.json", dict(
        run_id=info["run_id"], architecture=effective.get("architecture"),
        evaluation=effective.get("evaluation"), dataset_sha256=before["sha256"],
        effective_sha256=fingerprint(effective), files=files))
    write_new(run / "execution.json", dict(run_id=info["run_id"], finished_utc=now(),
              run_sha256=digest_file(run / "run.json"), inputs_sha256=digest_file(run / "inputs.json"),
              status=status(code), exit_code=code, final_input_sha256=current.get("sha256"),
              manifest_sha256=digest_file(run / "artifacts.json")))
