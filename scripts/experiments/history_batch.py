"""Serial BTP job; plan mode is local, lightweight and read-only."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

SPEC = Path("configs/experiments/history_selection.json")
PHHS_SPEC = Path("configs/experiments/phhs_followup.json")
ANCHOR_SPEC = Path("configs/experiments/history_anchors.json")
EVICTION_SPEC = Path("configs/experiments/history_eviction.json")
CLIP_SPEC = Path("configs/experiments/history_clip.json")
DIVERSITY_SPEC = Path("configs/experiments/history_diversity.json")
DIVERSITY_ARMS = ("similar", "diverse", "uniform", "sample", "anchored")
CLIP_ARMS = {f"{rule}_{k}": (rule, k) for k in range(1, 13) for rule in ("clip", "recent")}
EVICTION_ARMS = {"fifo", "visual"}
ANCHOR_ARMS = {
    f"{rule}_{anchors}_{endpoint}": (rule, dict(anchors=anchors, repeat_current=endpoint == "repeat"))
    for rule in ("spaced", "phhs")
    for anchors in (0, 2)
    for endpoint in ("past", "repeat")
}
CONTROLS = {"baseline", "recent", "random", "spaced"}
STAGES = ("smoke", "pilot", "full")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sources(spec=SPEC):
    names = [str(spec), "scripts/__init__.py", "scripts/experiments/history_batch.py"]
    if spec == DIVERSITY_SPEC:
        return sorted([str(spec), *sources(CLIP_SPEC)])
    if spec in (EVICTION_SPEC, CLIP_SPEC):
        names.append(str(ANCHOR_SPEC))
    if spec in (ANCHOR_SPEC, EVICTION_SPEC, CLIP_SPEC):
        names.append(str(PHHS_SPEC))
    for package, modules in {
        "configs": "world_model",
        "models": "ctrl_world utils pipeline_ctrl_world pipeline_stable_video_diffusion unet_spatio_temporal_condition",
        "models/memory": "dynamic_memory_v1 dynamic_memory_v2",
        "models/memory/history_selection": "common ahsl atdr cadm cmsl idar phhs replay simr srhs unified world_training",
        "inference": "history_replay replay_baseline replay_dynamic_memory",
        "retrieval": "generate_teacher_pilot",
        "training": "history_selection",
        "eval": "",
        "eval/scripts": "history_metrics utils",
        "eval/scripts/metrics": "pixel_metrics temporal_metrics perceptual_metrics",
    }.items():
        names.extend(f"{package}/{m}.py" for m in ["__init__", *modules.split()])
    return sorted(names)


def source_id(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


def configuration(spec: Path) -> dict:
    cfg = json.loads(spec.read_text())
    if spec == DIVERSITY_SPEC:
        if digest(CLIP_SPEC) != cfg["clip_spec_sha256"]:
            raise ValueError("CLIP control specification changed")
        parent = configuration(CLIP_SPEC)
        full = dict(parent["full"], seeds=[cfg["seed"]])
        return {**parent, **cfg, "full": full, "methods": dict.fromkeys(DIVERSITY_ARMS, 0),
                "control_batch": parent["batch"], "smoke": dict(parent["smoke"], steps=4)}
    if spec == CLIP_SPEC:
        if digest(ANCHOR_SPEC) != cfg["clip_parent_sha256"]:
            raise ValueError("CLIP cohort specification changed")
        return {**configuration(ANCHOR_SPEC), **cfg,
                "methods": dict.fromkeys(["baseline", *CLIP_ARMS], 0)}
    if spec == EVICTION_SPEC:
        if digest(ANCHOR_SPEC) != cfg["anchor_spec_sha256"]:
            raise ValueError("eviction cohort specification changed")
        return {**configuration(ANCHOR_SPEC), **cfg}
    if spec != ANCHOR_SPEC:
        return cfg
    # Keep the fit, smoke, pilot and model settings identical to Experiment 02.
    parent = json.loads(PHHS_SPEC.read_text())
    if digest(PHHS_SPEC) != cfg["parent_spec_sha256"]:
        raise ValueError("PHHS parent specification changed")
    fresh = cfg["group_hashes"]
    if set(fresh.values()) & set(parent["group_hashes"].values()):
        raise ValueError("held-out group was already used in Experiment 02")
    if set(fresh) != set(cfg["full"]["ids"]):
        raise ValueError("missing fresh episode group")
    prior = {i: g for i, g in parent["group_hashes"].items()
             if i not in parent["full"]["ids"]}
    return {**parent, **cfg, "group_hashes": {**prior, **fresh}}


def plan(cfg):
    if cfg["dataset"] != "dataset_example/droid":
        raise ValueError("only the registered DROID replay is supported")
    study = "parent_spec_sha256" in cfg
    eviction = "anchor_spec_sha256" in cfg
    controls = CONTROLS | EVICTION_ARMS if eviction else CONTROLS
    clip = "clip_parent_sha256" in cfg
    diversity = "control_status_sha256" in cfg
    if diversity:
        if (cfg["k_values"] != [7] or tuple(cfg["methods"]) != DIVERSITY_ARMS
                or not cfg["cache_prefix"] or cfg["full"]["seeds"] != [17]):
            raise ValueError("require paired K=7 seed-17 screen")
    elif clip:
        if (cfg["k_values"] != list(range(1, 13)) or cfg["cache_prefix"]
                or set(cfg["methods"]) != {"baseline", *CLIP_ARMS}
                or min(cfg[k]["steps"] for k in STAGES) < 4):
            raise ValueError("require uncached paired CLIP sweep after 12 frames")
        controls = controls | CLIP_ARMS.keys()
    elif eviction:
        if (list(cfg["methods"]) != ["baseline", "fifo", "visual"]
                or cfg["cache_prefix"] or min(cfg[k]["steps"] for k in STAGES) < 9
                or not cfg["audit_ids"] or not set(cfg["audit_ids"]) <= set(cfg["fit"]["ids"])):
            raise ValueError("require ordered uncached eviction arms and training audit")
    elif study:
        if set(cfg["methods"]) != {"baseline", *ANCHOR_ARMS} or cfg["cache_prefix"]:
            raise ValueError("require baseline and eight uncached anchor conditions")
    elif (
        not cfg["methods"].keys()
        <= CONTROLS | {"srhs", "atdr", "phhs", "cmsl", "unified", "ahsl"}
        or "baseline" not in cfg["methods"]
    ):
        raise ValueError("unsupported method or missing baseline")
    for stage in STAGES:
        group = cfg[stage]
        if (
            not group["seeds"]
            or len(set(group["seeds"])) != len(group["seeds"])
            or not all(type(x) is int and x >= 0 for x in group["seeds"])
            or group["steps"] < 2
        ):
            raise ValueError("invalid seeds or horizon")
    if (
        cfg["fit"]["epochs"] < 1
        or cfg["fit"]["boundaries"] <= 6
        or cfg["fit"]["lr"] <= 0
    ):
        raise ValueError("invalid fit settings")
    fit = cfg["fit"]
    offsets = fit.get("offsets", [0])
    if not offsets or any(type(x) is not int or x < 0 for x in offsets):
        raise ValueError("need nonnegative frame offsets")
    width = 4 * (fit["boundaries"] + 1) + 1
    if any(b - a < width for a, b in zip(offsets, offsets[1:])):
        raise ValueError("training windows must be ordered and disjoint")
    if "offsets" in fit:
        groups = cfg["group_hashes"]
        selected = [i for stage in ("fit", *STAGES) for i in cfg[stage]["ids"]]
        if set(groups) != set(selected):
            raise ValueError("incomplete recording group manifest")
        counts = Counter(groups[i] for i in fit["ids"])
        held = [groups[i] for stage in STAGES for i in cfg[stage]["ids"]]
        if study:
            checks = [groups[i] for stage in ("smoke", "pilot") for i in cfg[stage]["ids"]]
            cohort = {groups[i] for i in cfg["full"]["ids"]}
            if set(checks) & cohort or len(cohort) != cfg["full_groups"]:
                raise ValueError("unexpected or overlapping evaluation groups")
            held = checks + sorted(cohort)
        if (len(set(held)) != len(held) or set(held).intersection(counts)
                or max(counts.values(), default=0) > cfg["train_group_cap"]):
            raise ValueError("overlapping or overrepresented recording group")
        if any(len(h) != 64 or set(h) - set("0123456789abcdef")
               for h in [*groups.values(), cfg["input_id"]]):
            raise ValueError("invalid group or input hash")
    jobs = {}
    seen = set()
    for stage in ("fit", *STAGES):
        group = cfg[stage]
        ids = group["ids"]
        if (
            not ids
            or seen.intersection(ids)
            or len(set(ids)) != len(ids)
            or not all(i.isdecimal() for i in ids)
        ):
            raise ValueError("invalid or overlapping episodes")
        seen.update(ids)
        if (eviction or clip) and stage == "fit":
            continue
        methods = {"phhs": 0} if study and stage == "fit" else cfg["methods"]
        for method, priority in methods.items():
            rule, _ = ANCHOR_ARMS.get(method, (method, None))
            if stage == "fit" and method in CONTROLS:
                continue
            deps = []
            if diversity:
                if stage != "smoke":
                    previous = STAGES[STAGES.index(stage) - 1]
                    deps = [previous + "-" + arm for arm in DIVERSITY_ARMS]
            elif stage == "fit":
                deps = ["smoke-baseline"]
            elif stage == "smoke" and method != "baseline":
                deps = ["smoke-baseline"]
                if rule not in controls:
                    deps.append("fit-" + rule)
            elif stage != "smoke":
                deps = [STAGES[STAGES.index(stage) - 1] + "-" + method]
                if method != "baseline":
                    deps.append(stage + "-baseline")
            if eviction and method == "baseline" and stage in ("pilot", "full"):
                deps.append(STAGES[STAGES.index(stage) - 1] + "-visual")
            if eviction and method == "visual":
                deps.append(stage + "-fifo")
            if clip and stage != "smoke" and method == "baseline":
                deps.extend(STAGES[STAGES.index(stage)-1] + "-" + arm for arm in CLIP_ARMS)
            key = stage + "-" + method
            jobs[key] = dict(
                method=method,
                stage=stage,
                priority=priority,
                dependencies=deps,
                state="PLANNED",
                done=0,
                total=len(ids) * (
                    len(offsets) * fit["epochs"]
                    if stage == "fit" and "offsets" in fit
                    else len(group.get("seeds", [0]))
                ),
                output=key,
                expected="selector.safetensors and losses"
                if stage == "fit"
                else "metrics.json and interaction NPZ per trajectory/seed",
            )
    for method, reason in cfg["blocked"].items():
        jobs["blocked-" + method] = dict(
            method=method,
            stage="prerequisite",
            priority=2 if method == "unified_dependency" else 0,
            dependencies=[],
            state="BLOCKED",
            error=reason,
            done=0,
            total=0,
        )
    return dict(batch=cfg["batch"], config=cfg, jobs=jobs, state="PLANNED")


def inputs(cfg):
    paths = [Path("dataset_meta_info/droid/stat.json")]
    root = Path(cfg["dataset"])
    for stage in ("fit", *STAGES):
        split = "train" if stage == "fit" else "val"
        for identity in cfg[stage]["ids"]:
            path = root / "annotation" / split / (identity + ".json")
            anno = json.loads(path.read_text())
            start = max(cfg[stage].get("offsets", [0]))
            if len(anno["videos"]) != 3 or int(anno["video_length"]) < start + 1 + 4 * (
                cfg[stage]["boundaries"] + 1 if stage == "fit" else cfg[stage]["steps"]
            ):
                raise ValueError(f"invalid episode {identity}")
            paths.append(path)
            for view in anno["videos"]:
                video = root / view["video_path"]
                if (
                    not video.resolve().is_relative_to(
                        (root / "videos" / split).resolve()
                    )
                    or video.suffix != ".mp4"
                ):
                    raise ValueError("invalid video path")
                paths.append(video)
    hashes = {str(p): digest(p) for p in paths}
    if "input_id" in cfg and source_id(hashes) != cfg["input_id"]:
        raise ValueError("selected annotations, video or statistics changed")
    for name, expected in cfg["weights"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"weight mismatch: {name}")
    return hashes


def verified_teacher_hashes(previous: Path, cfg: dict, inputs_now: dict) -> dict:
    """Accept only the pinned, completed training run and identical fit inputs."""
    status = previous / "status.json"
    raw = status.read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg["teacher_status_sha256"]:
        raise ValueError("teacher status digest mismatch")
    old = json.loads(raw)
    parent = old["config"]
    job = old["jobs"]["fit-phhs"]
    if (old["state"] != "COMPLETED" or job["state"] != "COMPLETED"
            or not job["validated"] or (previous.parent / "exit-code").read_text().strip() != "0"
            or any(parent[k] != cfg[k] for k in ("dataset", "fit", "weights"))):
        raise ValueError("incompatible PHHS teacher run")
    prior_inputs = json.loads((previous / "inputs.json").read_text())
    if source_id(prior_inputs) != old["input_id"] or any(
        inputs_now.get(k) != v for k, v in prior_inputs.items() if "/val/" not in k
    ):
        raise ValueError("teacher training inputs changed")
    windows = len(cfg["fit"]["ids"]) * len(cfg["fit"]["offsets"])
    if set(job["teacher_hashes"]) != {f"{i}.json" for i in range(windows)}:
        raise ValueError("incomplete teacher cache")
    return job["teacher_hashes"]


def feasible(pilot, job, seconds, free, cfg):
    ratio = job["total"] / pilot["total"] * cfg["full"]["steps"] / cfg["pilot"]["steps"]
    return (
        pilot["seconds"] * ratio * 1.25 <= seconds
        and pilot["bytes"] * ratio * 1.25 + cfg["reserve_gib"] * 2**30 < free
        and pilot["peak_mib"] <= cfg["peak_mib"]
    )


def schedule(state, execute, save, resources):
    jobs = state["jobs"]
    # Serial, baseline first. A failed method never unlocks its next stage.
    for stage in ("smoke", "fit", "smoke", "pilot", "full"):
        for key, job in jobs.items():
            if job["stage"] != stage or job["state"] != "PLANNED":
                continue
            parents = [jobs[d]["state"] for d in job["dependencies"]]
            if "PLANNED" in parents:
                continue
            if any(p != "COMPLETED" for p in parents):
                job.update(state="BLOCKED", error="prerequisite not completed")
            elif not resources(job):
                job.update(state="DEFERRED", error="resource budget")
            else:
                job.update(state="RUNNING", started=time.time())
                save()
                print("START", key, flush=True)
                try:
                    execute(key, job)
                    if job["done"] != job["total"] or not job.get("validated"):
                        raise ValueError("incomplete artifacts")
                    job.update(state="COMPLETED")
                except Exception as exc:
                    traceback.print_exc()
                    job.update(state="FAILED", error=str(exc)[:400])
                job.update(ended=time.time(), seconds=time.time() - job["started"])
                print(key, job["state"], flush=True)
            save()
    required = [j["state"] for j in jobs.values() if j["total"]]
    state["state"] = (
        "FAILED"
        if "FAILED" in required
        else "COMPLETED"
        if all(s == "COMPLETED" for s in required)
        else "BLOCKED"
    )
    state["ended"] = time.time()
    save()


def reuse(state, out, previous, expected):
    """Accept only pinned completed units from an explicitly reviewed prior run."""
    path = previous / "status.json"
    if (
        previous.resolve() != previous.absolute()
        or path.is_symlink()
        or digest(path) != expected
    ):
        raise ValueError("unverified resume status")
    old = json.loads(path.read_text())
    if (
        old["config"] != state["config"]
        or old["source_id"] != state["source_id"]
        or old["input_id"] != state["input_id"]
    ):
        raise ValueError("incompatible prior run")
    for key, job in state["jobs"].items():
        prior = old["jobs"][key]
        if key == "fit-phhs" and prior["state"] != "COMPLETED":
            # The pinned status binds the source, inputs and completed teacher windows.
            job["teacher_hashes"] = prior.get("teacher_hashes", {})
        if prior["state"] != "COMPLETED" or not prior["validated"]:
            continue
        root = previous / key
        catalog = root / "artifacts.json"
        if (
            catalog.resolve() != catalog.absolute()
            or digest(catalog) != prior["catalog_sha256"]
        ):
            raise ValueError("changed catalog")
        entries = json.loads(catalog.read_text())
        for name, sha in entries.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("unsafe catalog entry")
            artifact = root / name
            if (
                not artifact.resolve().is_relative_to(root)
                or artifact.resolve() != artifact.absolute()
                or digest(artifact) != sha
            ):
                raise ValueError("changed prior artifact")
            target = out / key / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError("duplicate artifact")
            shutil.copyfile(artifact, target)
        shutil.copyfile(catalog, out / key / "artifacts.json")
        job.update(prior, reused_from=old["batch"])


def diversity_controls(root: Path, cfg: dict) -> dict:
    """Read only pinned JSON metrics for the two existing seed-matched controls."""
    prior = root / cfg["control_batch"]
    base = prior / "artifacts"

    def checked(path, expected):
        if path.resolve() != path.absolute() or path.stat().st_size > 2**21:
            raise ValueError(f"unsafe control path: {path.name}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"changed control data: {path.name}")
        return json.loads(raw)

    status = checked(base / "status.json", cfg["control_status_sha256"])
    if ((prior / "exit-code").read_text().strip() != "0" or status["state"] != "COMPLETED"
            or status["config"] != configuration(CLIP_SPEC) or status["input_id"] != cfg["input_id"]):
        raise ValueError("incompatible or incomplete CLIP controls")
    controls = {}
    for arm in ("clip_7", "recent_7"):
        name = "full-" + arm
        folder = base / name
        catalog = checked(folder / "artifacts.json", status["jobs"][name]["catalog_sha256"])
        for identity in cfg["full"]["ids"]:
            rel = f"{identity}-17/metrics.json"
            data = checked(folder / rel, catalog[rel])
            if (data["method"], data["trajectory"], data["seed"]) != (arm, identity, 17):
                raise ValueError("mismatched control identity")
            controls[arm, identity] = data
    return controls


def run(state, out, expected_source, resume, spec=SPEC):
    cfg = state["config"]
    run_info = json.loads((out.parent / "run.json").read_text())
    hashes = {name: run_info["remote_sources"][name] for name in sources(spec)}
    if source_id(hashes) != expected_source or any(
        digest(Path(k)) != v for k, v in hashes.items()
    ):
        raise ValueError("source differs from approved snapshot")
    state["source_id"] = expected_source
    if resume:
        state["batch"] = cfg["batch"] + "-r1"
    if (
        not run_info["gpu"].isdigit()
        or run_info["run_id"] != state["batch"]
        or any(out.iterdir())
    ):
        raise ValueError("need fresh matching BTP run and one approved GPU")
    state.update(
        pid=os.getpid(),
        started=time.time(),
        state="RUNNING",
        gpu=run_info["gpu"],
        log=run_info["log"],
        root=str(out),
        commit=run_info["laptop_head"],
    )

    def save():
        state["updated"] = time.time()
        write(out / "status.json", state)

    write(out / "manifest.json", state)
    save()
    try:
        if shutil.disk_usage(out).free < cfg["reserve_gib"] * 2**30:
            raise ValueError("insufficient disk")
        diversity = spec == DIVERSITY_SPEC
        if diversity and resume:
            raise ValueError("shared warm-up screening requires a fresh batch")
        if diversity:
            controls = diversity_controls(out.parent.parent, cfg)
        hashes = inputs(cfg)
        write(out / "inputs.json", hashes)
        state["input_id"] = source_id(hashes)
        if resume:
            reuse(state, out, out.parent.parent / cfg["batch"] / "artifacts", resume)
        save()
        import torch
        from safetensors.torch import save_file, load_file
        from inference.history_replay import worker, replay
        from training.history_selection import fit

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 CUDA required")
        torch.set_num_threads(2)
        model = worker()
        write(
            out / "settings.json",
            {
                name: str(getattr(model.args, name))
                for name in (
                    "num_history",
                    "num_frames",
                    "width",
                    "height",
                    "dtype",
                    "fps",
                    "motion_bucket_id",
                    "guidance_scale",
                    "num_inference_steps",
                    "decode_chunk_size",
                    "skip_step",
                    "text_cond",
                    "pred_step",
                    "ckpt_path",
                    "val_dataset_dir",
                )
            },
        )
        selectors = {}
        prefix_cache = {} if cfg.get("cache_prefix") else None
        from models.memory.history_selection import METHODS

        for key, job in state["jobs"].items():
            if job["stage"] == "fit" and job["state"] == "COMPLETED":
                method = job["method"]
                net = METHODS[method](48, 7, 7)
                net.load_state_dict(
                    load_file(str(out / key / "selector.safetensors")), strict=True
                )
                selectors[method] = net.to(model.device).eval()

        def resources(job):
            free = shutil.disk_usage(out).free
            remaining = cfg["max_hours"] * 3600 - time.time() + state["started"]
            if free < cfg["reserve_gib"] * 2**30 or remaining <= 0:
                return False
            if job["stage"] == "full":
                pilot = state["jobs"]["pilot-" + job["method"]]
                ratio = (
                    job["total"]
                    / pilot["total"]
                    * cfg["full"]["steps"]
                    / cfg["pilot"]["steps"]
                )
                job.update(
                    projected_bytes=pilot["bytes"] * ratio,
                    projected_seconds=pilot["seconds"] * ratio,
                )
            return job["stage"] != "full" or feasible(
                state["jobs"]["pilot-" + job["method"]], job, remaining, free, cfg
            )

        def execute(key, job):
            dest = out / key
            dest.mkdir()
            method = job["method"]
            group = cfg[job["stage"]]
            torch.cuda.reset_peak_memory_stats()

            def progress(count):
                job.update(
                    done=count, peak_mib=torch.cuda.max_memory_reserved() / 2**20
                )
                save()
                if job["peak_mib"] > cfg["peak_mib"]:
                    raise RuntimeError("GPU budget exceeded")
                if not resources(dict(stage="unit")):
                    raise RuntimeError("time or disk budget exhausted")

            if spec == EVICTION_SPEC and key == "smoke-baseline":
                from inference.history_replay import audit_eviction

                for identity in cfg["audit_ids"]:
                    audit = audit_eviction(model, identity, cfg["audit_seed"])
                    write(dest / f"audit-{identity}.json", audit)
                    progress(0)

            if job["stage"] == "fit":
                options = {}
                if method == "phhs" and group.get("cache_teacher"):
                    teacher_dir = dest / "teacher"
                    teacher_dir.mkdir()
                    prior_batch = cfg["batch"]
                    if spec == ANCHOR_SPEC:
                        prior_batch = json.loads(PHHS_SPEC.read_text())["batch"]
                        previous = out.parent.parent / prior_batch / "artifacts"
                        job["teacher_hashes"] = verified_teacher_hashes(previous, cfg, hashes)
                        job["teacher_batch"] = prior_batch
                    pinned = job.setdefault("teacher_hashes", {})
                    for name, sha in pinned.items():
                        if not name.endswith(".json") or not name[:-5].isdecimal():
                            raise ValueError("invalid teacher cache filename")
                        src = out.parent.parent / prior_batch / "artifacts" / key / "teacher" / name
                        if (src.resolve() != src.absolute() or src.stat().st_size > 65536
                                or digest(src) != sha):
                            raise ValueError("unverified prior teacher window")
                        shutil.copyfile(src, teacher_dir / name)
                    job["reused_windows"] = len(pinned)
                    options.update(cache_dir=teacher_dir, cache_hashes=pinned)
                net, losses = fit(model, method, group, progress, **options)
                write(dest / "losses.json", losses)
                path = dest / "selector.safetensors"
                save_file(net.state_dict(), str(path))
                net.load_state_dict(load_file(str(path)), strict=True)
                selectors[method] = net
            else:
                for identity in group["ids"]:
                    for seed in group["seeds"]:
                        folder = dest / f"{identity}-{seed}"
                        folder.mkdir()
                        started = time.monotonic()
                        rule, matched = ANCHOR_ARMS.get(method, (method, None))
                        rule, clip_k = CLIP_ARMS.get(method, (rule, None))
                        if diversity:
                            clip_k = 7
                        data = replay(
                            model,
                            rule,
                            selectors.get(rule),
                            identity,
                            group["steps"],
                            seed,
                            folder,
                            matched=matched, clip_k=clip_k, verify_clip=spec in (CLIP_SPEC, DIVERSITY_SPEC),
                            prefix_cache=prefix_cache if job["stage"] == "full" or diversity else None,
                        )
                        if diversity:
                            if method != DIVERSITY_ARMS[0] and not all(
                                    h["prefix_cache_hit"] for h in data["history"][:3]):
                                raise ValueError("warm-up inputs differ across policies")
                            if job["stage"] == "full":
                                for arm in ("clip_7", "recent_7"):
                                    prior = controls[arm, identity]["history"]
                                    for i, read in enumerate(data["history"]):
                                        if (read["reference_hash"] != prior[i]["reference_hash"]
                                                or read.get("warmup_hash") != prior[i].get("warmup_hash")):
                                            raise ValueError("control reference or warm-up mismatch")
                        elif clip_k is not None:
                            fixed = out / (job["stage"] + "-baseline") / folder.name / "metrics.json"
                            prior = json.loads(fixed.read_text())["history"]
                            for i, read in enumerate(data["history"]):
                                if (read["reference_hash"] != prior[i]["reference_hash"]
                                        or (i < 3 and read["warmup_hash"] != prior[i]["warmup_hash"])):
                                    raise ValueError("CLIP reference or common warm-up diverged")
                        if spec == EVICTION_SPEC and method == "visual":
                            fifo = out / (job["stage"] + "-fifo") / folder.name / "metrics.json"
                            prior = json.loads(fifo.read_text())["history"]
                            if any(data["history"][i]["prefix"] != prior[i]["prefix"]
                                   for i in range(8)):
                                raise ValueError("eviction arms diverged before frame 33")
                        if prefix_cache is not None and job["stage"] == "full":
                            hits = sum(h["prefix_cache_hit"] for h in data["history"])
                            job["prefix_hits"] = job.get("prefix_hits", 0) + hits
                        data.update(
                            elapsed_s=time.monotonic() - started,
                            seed=seed,
                            trajectory=identity,
                            method=method,
                        )
                        write(folder / "metrics.json", data)
                        progress(job["done"] + 1)
            catalog = {
                str(p.relative_to(dest)): digest(p)
                for p in dest.rglob("*")
                if p.is_file()
            }
            write(dest / "artifacts.json", catalog)
            job.update(
                catalog_sha256=digest(dest / "artifacts.json"),
                validated=bool(catalog),
                bytes=sum((dest / p).stat().st_size for p in catalog),
            )

        schedule(state, execute, save, resources)
        if spec in (CLIP_SPEC, DIVERSITY_SPEC) and state["state"] == "COMPLETED":
            from eval.scripts.history_metrics import clip_summary

            if diversity:
                write(out / "diversity_summary.json", clip_summary(out, cfg, controls=controls))
            else:
                write(out / "clip_summary.json", clip_summary(out, cfg))
    except BaseException as exc:
        state.update(state="FAILED", error=str(exc)[:400], ended=time.time())
        for j in state["jobs"].values():
            if j["state"] in ("RUNNING", "PLANNED"):
                j["state"] = "INTERRUPTED" if j["state"] == "RUNNING" else "BLOCKED"
        save()
        raise
    if state["state"] != "COMPLETED":
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--source-id")
    parser.add_argument("--sources", action="store_true")
    parser.add_argument("--resume-status-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diversity-study", action="store_true",
                      help="Screen seven K=7 rules with pinned CLIP controls")
    mode.add_argument("--clip-study", action="store_true",
                      help="Pair CLIP dissimilarity and recent history at K=1..12")
    mode.add_argument("--eviction-study", action="store_true",
                      help="Compare bounded endpoint banks on the Experiment 03 cohort")
    mode.add_argument("--anchor-study", action="store_true",
                      help="Compare matched initial and current history slots")
    mode.add_argument("--phhs-followup", action="store_true",
                        help="Use the pinned multi-window PHHS experiment")
    args = parser.parse_args()
    spec = PHHS_SPEC if args.phhs_followup else SPEC
    if args.anchor_study:
        spec = ANCHOR_SPEC
    if args.eviction_study:
        spec = EVICTION_SPEC
    if args.clip_study:
        spec = CLIP_SPEC
    if args.diversity_study:
        spec = DIVERSITY_SPEC
    state = plan(configuration(spec))
    if args.sources:
        print(*sources(spec), sep="\n")
    elif args.execute:
        if not args.source_id:
            parser.error("need approved --source-id")
        run(
            state,
            Path(os.environ["BTP_OUTPUT_DIR"]),
            args.source_id,
            args.resume_status_sha256,
            spec,
        )
    else:
        print(json.dumps(state, indent=2))
