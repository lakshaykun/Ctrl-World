"""Read-only comparison of local records and untrusted, retrieved evidence."""
from pathlib import Path
import zipfile

from configs.experiment import CONTRACTS, PROBE, parser, validate
from scripts.experiment_runtime import (artifacts, checked, digest_file, fingerprint,
                                        read, requirements, status)


def reconcile(local, evidence, output, verify_archive):
    checks = {}

    def check(name, reason, fn):
        try:
            result = fn()
            state = "UNVERIFIED" if result is None else "PASS" if result else "FAIL"
        except (FileNotFoundError, KeyError):
            state = "UNVERIFIED"
        except (OSError, TypeError, ValueError, AttributeError, zipfile.BadZipFile):
            state = "FAIL"
        detail = {"PASS": "Matched", "FAIL": "Mismatch or invalid", "UNVERIFIED": "Incomplete"}
        checks[name] = {"status": state, "reason": f"{detail[state]}: {reason}"}

    def optional(path):
        return read(path) if path.exists() else {}

    meta = read(local / "metadata.json")
    spec = read(local / "config.json")
    argv = validate(spec)
    module = spec["module"]
    arch, checkpoint, metrics = CONTRACTS[module]
    probe = module == PROBE
    record = optional(evidence / "run.json")
    observed = optional(evidence / "effective.json")
    inputs = optional(evidence / "inputs.json")
    final = optional(evidence / "execution.json")
    manifest = optional(evidence / "artifacts.json")
    operator = optional(local / "completion.json")
    expected = meta["expected_input_sha256"]
    run_id = meta["run_id"]
    check("snapshot", "archive bytes, spec and recorded hashes",
          lambda: verify_archive(local, meta, spec) and meta["argv"] == argv
          and meta["seed"] == spec["seed"] and spec["experiment"] == local.parent.name
          and run_id == local.name and meta["dataset"] == spec["dataset"])
    check("source", "remote files, commit and snapshot identity",
          lambda: record["remote_sources"] == meta["source_sha256"]
          and record["laptop_head"] == meta["git_commit"]
          and record["plan"]["source_id"] == meta["source_id"]
          and record["plan"]["config_id"] == meta["config_id"])
    check("approval", "laptop dispatch, guarded review and observed plan",
          lambda: bool(record["plan"]["review_id"]) and record["plan"] == read(local / "dispatch.json")
          and record["declared"] == spec)
    check("command", "run identity and expanded argument vector",
          lambda: record["run_id"] == run_id == record["plan"]["run_id"]
          and record["argv"] == argv[:-1] + [record["output_dir"]]
          and record["output_dir"] == str(Path(record["run_dir"]) / "artifacts"))
    check("dependencies", "required package versions and execution runtime",
          lambda: bool(record["python"] and record["version"] and record["kernel"])
          and (not record["gpu"] or bool(record["gpu_model"] and record["driver"] and record["cuda_runtime"]))
          and all(record["packages"].get(k) and v in ("*", record["packages"][k])
                  for k, v in requirements(spec).items())
          and all(record[k[4:]] >= v for k, v in spec.get("resources", {}).items()))

    def dataset_matches():
        local_data = read(local / "dataset_manifest.json")
        if not expected:
            return None
        files = inputs["files"]
        digest = (fingerprint({k: [v["size"], v["sha256"]] for k, v in files.items()})
                  if inputs["format"] == "directory" else files[Path(inputs["path"]).name]["sha256"])
        return (fingerprint(local_data) == meta["dataset_manifest_id"]
                and local_data.get("sha256", expected) == expected
                and spec["dataset"] == inputs["identifier"]
                and inputs["path"] == str(Path(record["cwd"]) / spec["options"]["--pairs"])
                and digest == expected == inputs["sha256"] == record["dataset_sha256"]
                == record["plan"]["input_sha256"] == final["final_input_sha256"]
                == manifest["dataset_sha256"])

    check("dataset", "input identity, path, manifest and post-run digest", dataset_matches)

    def effective():
        parsed = parser(module).parse_args(argv[3:-1] + [record["output_dir"]])
        wanted = {k: str(v) if isinstance(v, Path) else v for k, v in vars(parsed).items()}
        return (observed["run_id"] == run_id and observed["parsed"] == wanted and observed["architecture"] == arch
                and observed["input_path"] == inputs["path"]
                and observed["output_path"] == record["output_dir"]
                and observed["device"] == wanted.get("device", "cpu")
                and observed["device"] == ("cuda" if record["gpu"] else "cpu")
                and (probe or (type(observed["deterministic"]) is bool
                     and observed["sampler"] == "RandomSampler" and not observed["drop_last"]
                     and observed["workers"] == 0 and observed["optimizer"] == "AdamW" and observed["loss"] == "ranking_hinge"
                     and observed["parameters"] and observed["precision"]
                     and all(observed[k] == wanted[k] for k in ("batch_size", "learning_rate", "weight_decay")))))

    check("effective", "parsed flags, defaults, device and measured model/optimizer settings", effective)

    def seeds():
        required = ["python"] if probe else ["python", "numpy", "torch", "split", "loader"]
        if record["gpu"]:
            required.append("cuda")
        return all(observed["seeds"][k] == spec["seed"] for k in required)

    check("randomness", "instrumented seed calls and generator observations", seeds)
    check("evaluation", "validation protocol and held-out split",
          lambda: observed["evaluation"] == manifest["evaluation"] ==
          ("synthetic" if probe else "episode_holdout") and (probe or bool(observed["split_sha256"])))

    def completion():
        code = int(checked(evidence / "exit-code").read_text())
        if code != 0:
            return False
        return (final["exit_code"] == code and final["status"] == status(code)
                and final["run_id"] == run_id and bool(final["finished_utc"])
                and (not operator or (operator["exit_code"] == code and operator["status"] == status(code))))

    check("completion", "observed zero exit, terminal record and any operator declaration", completion)
    check("manifest", "artifact manifest and effective record binding",
          lambda: digest_file(evidence / "artifacts.json") == final["manifest_sha256"]
          and digest_file(evidence / "run.json") == final["run_sha256"]
          and digest_file(evidence / "inputs.json") == final["inputs_sha256"]
          and manifest["run_id"] == run_id and manifest["architecture"] == arch
          and (manifest["effective_sha256"] == fingerprint(observed) if observed else None))
    if not (local / "completion.json").exists():
        checks["operator"] = dict(status="NOT_APPLICABLE", reason="no separate operator declaration")
    else:
        check("operator", "operator evidence hashes", lambda: all(
            not Path(relative).is_absolute() and digest_file(local / relative) == operator[key + "_sha256"]
            for key, relative in operator.items() if key in
            {"training_metrics", "evaluation_metrics", "checkpoint", "log"}
            ))

    output = output or evidence / "artifacts"
    actual = None
    if output.exists():
        try:
            actual = artifacts(output)
        except (ValueError, OSError):
            actual = {}  # malformed files and unsafe paths must never pass

    def matching(name):
        if actual is None:
            return None
        return (name in actual and name in manifest["files"] and actual[name]["size"] > 0
                and all(actual[name][k] == manifest["files"][name][k] for k in ("size", "sha256")))

    check("artifacts", "complete retrieved inventory and file contents",
          lambda: None if actual is None else
          set(actual) == set(manifest["files"]) and all(matching(name) for name in actual))
    check("checkpoint", "expected filename, nonempty bytes and SHA-256", lambda: matching(checkpoint)
          and manifest["files"][checkpoint]["training_run"] == run_id
          and manifest["files"][checkpoint]["architecture"] == arch
          and bool(manifest["files"][checkpoint]["first_save"]))
    check("metrics", "report bytes and recorded metric values",
          lambda: matching(metrics) and actual[metrics]["values"] == manifest["files"][metrics]["values"]
          and manifest["files"][metrics]["checkpoint_sha256"] == actual[checkpoint]["sha256"]
          and manifest["files"][metrics]["dataset_sha256"] == expected
          and manifest["files"][metrics]["evaluation_run"] == run_id
          and manifest["files"][metrics]["evaluation"] == observed["evaluation"]
          and bool(actual[metrics]["values"].get("length" if probe else "best_validation_metrics")))
    states = {v["status"] for v in checks.values()}
    overall = "FAIL" if "FAIL" in states else "UNVERIFIED" if "UNVERIFIED" in states else "PASS"
    return dict(run_id=run_id, status=overall, checks=checks,
                source_id=meta["source_id"], expected_input_sha256=expected,
                observed_exit=final.get("exit_code"), declared_seed=spec["seed"],
                observed_seed_calls=observed.get("seeds"), checkpoint=checkpoint, metrics=metrics)
