"""Dependency-free CLI contracts shared by the recorder and the executables."""
import argparse
import math
from pathlib import Path
import re

PAIR = "training.train_pairwise_retriever"
SET = "training.train_contextual_set_scorer"
PROBE = "tests.synthetic_experiment"
# Architecture, checkpoint and validation report produced by each entry point.
CONTRACTS = {
    PAIR: ("PairwiseScorer", "best_pairwise_scorer.pt", "training_report.json"),
    SET: ("SetScorer", "best_contextual_set_scorer.pt", "training_report.json"),
    PROBE: ("SeedProbe", "sample.bin", "metrics.json"),
}


def parser(module: str, description=None) -> argparse.ArgumentParser:
    if module not in CONTRACTS:
        raise ValueError(f"No managed CLI contract for {module}")
    p = argparse.ArgumentParser(description=description)
    contextual = module == SET
    base = Path("retrieval_data/teacher_pilot_500")
    if module == PROBE:
        p.add_argument("--pairs", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--seed", type=int, required=True)
        return p
    pairs = "contextual_set_pairs.npz" if contextual else "teacher_pair_features.npz"
    p.add_argument("--pairs", type=Path, default=base / "analysis" / pairs)
    p.add_argument("--output-dir", type=Path,
                   default=base / ("contextual_scorer" if contextual else "scorer"))
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60 if contextual else 50)
    p.add_argument("--batch-size", type=int, default=128 if contextual else 256)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=10 if contextual else 8)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p


def relative_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(
            r"[\w][\w.+-]*(/[\w+-][\w.+-]*)*", value, re.ASCII):
        raise ValueError("Expected a portable project-relative path")
    if re.search(r"secret|password|credential|creds|token|api.key|id_rsa|id_ed25519|\.pem$|\.key$|auth\.json", value, re.I):
        raise ValueError("Sensitive path not allowed")
    return value


def validate(spec: dict) -> list[str]:
    fields = {"experiment", "module", "architecture", "dataset", "seed", "options"}
    extra = {"description", "objective", "dependencies", "resources", "optimizer",
             "loss", "evaluation", "checkpoint", "metrics", "output"}
    if not isinstance(spec, dict) or fields - spec.keys():
        raise ValueError("Missing required experiment fields: " + ", ".join(sorted(fields)))
    unknown = spec.keys() - fields - extra
    if unknown:
        raise ValueError(f"Unsupported specification fields: {sorted(unknown)}")
    for key in ("experiment", "module", "architecture", "dataset", "description", "objective"):
        if key in spec and (not isinstance(spec[key], str) or not spec[key].strip()):
            raise ValueError(f"Invalid {key}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", spec["experiment"]):
        raise ValueError("Invalid experiment name")
    module = spec["module"]
    cli = parser(module)
    arch, checkpoint, metrics = CONTRACTS[module]
    fixed = dict(architecture=arch, checkpoint=checkpoint, metrics=metrics, output="{output}",
                 optimizer="AdamW", loss="ranking_hinge", evaluation="episode_holdout")
    if module == PROBE:
        fixed.update(optimizer=None, loss=None, evaluation="synthetic")
    for key, expected in fixed.items():
        if spec.get(key, expected) != expected:
            raise ValueError(f"{key} must be {expected} for {module}")
    if type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32:
        raise ValueError("Invalid integer seed")
    deps = spec.get("dependencies", {})
    if not isinstance(deps, dict) or any(not re.fullmatch(r"[\w.-]+", k) or
            not isinstance(v, str) or not re.fullmatch(r"[\w.+*-]+", v) for k, v in deps.items()):
        raise ValueError("Dependencies require package names and exact versions or *")
    resources = spec.get("resources", {})
    if not isinstance(resources, dict) or any(k not in {"min_disk_mib", "min_ram_mib"}
            or type(v) is not int or v < 0 for k, v in resources.items()):
        raise ValueError("Expected nonnegative min_disk_mib/min_ram_mib")
    options = spec["options"]
    if not isinstance(options, dict) or "--pairs" not in options:
        raise ValueError("options must include --pairs")
    relative_name(options["--pairs"])
    if module != PROBE and options.get("--device") not in ("cpu", "cuda"):
        raise ValueError("Managed scorers require explicit --device cpu or cuda")
    actions = {a.option_strings[0]: a for a in cli._actions if a.dest not in {"help", "seed", "output_dir"}}
    argv = ["python", "-m", module]
    for flag, value in sorted(options.items()):
        if flag not in actions:
            raise ValueError(f"Unsupported option {flag} for {module}")
        action = actions[flag]
        types = {Path: (str,), int: (int,), float: (int, float), None: (str,)}
        if type(value) not in types[action.type] or (action.choices and value not in action.choices):
            raise ValueError(f"Invalid value or type for {flag}")
        if action.type in (int, float) and (not math.isfinite(value) or value < 0
                or (flag not in {"--weight-decay", "--margin"} and value == 0)
                or (flag == "--val-fraction" and value >= 1)):
            raise ValueError(f"Out of range: {flag}")
        argv.extend([flag, str(value)])
    argv.extend(["--seed", str(spec["seed"]), "--output-dir", "{output}"])
    cli.parse_args(argv[3:])
    return argv
