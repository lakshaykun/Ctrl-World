#!/usr/bin/env python3
"""Paired evaluation of candidate-only and contextual scorers.

Uses each checkpoint's saved episode split and normalization statistics.
Checks row-level metadata alignment, evaluates both models on the same held-out
comparisons, and bootstraps whole episodes (not individual pairs) for a paired
95% confidence interval on contextual-minus-candidate pair accuracy.

This is preference prediction, not Ctrl-World future-prediction evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class CandidateScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(27, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


class SetScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory_encoder = nn.Sequential(
            nn.Linear(27, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.set_scorer = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        encoded = self.memory_encoder(x)
        pooled = torch.cat([encoded.mean(dim=1), encoded.max(dim=1).values], dim=-1)
        return self.set_scorer(pooled).squeeze(-1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-pairs", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/analysis/teacher_pair_features.npz"))
    p.add_argument("--contextual-pairs", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/analysis/contextual_set_pairs.npz"))
    p.add_argument("--candidate-checkpoint", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/scorer/best_pairwise_scorer.pt"))
    p.add_argument("--contextual-checkpoint", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/contextual_scorer/best_contextual_set_scorer.pt"))
    p.add_argument("--output", type=Path,
                   default=Path("retrieval_data/teacher_pilot_500/model_comparison/paired_comparison.json"))
    p.add_argument("--bootstrap-samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p.parse_args()


def load_npz(path, required):
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        missing = set(required) - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        return {k: z[k].copy() for k in required}


def main():
    args = parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples should be at least 100")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but CUDA is unavailable")
    device = torch.device(device_name)

    cand = load_npz(args.candidate_pairs, [
        "preferred_features", "less_preferred_features", "metadata_json"
    ])
    ctx = load_npz(args.contextual_pairs, [
        "preferred_set_features", "less_preferred_set_features", "metadata_json"
    ])
    cmeta = [json.loads(str(x)) for x in cand["metadata_json"].tolist()]
    xmeta = [json.loads(str(x)) for x in ctx["metadata_json"].tolist()]
    if len(cmeta) != len(xmeta):
        raise ValueError(f"Different pair counts: candidate={len(cmeta)}, contextual={len(xmeta)}")

    # Ensure both NPZ files describe the same teacher comparisons in the same order.
    # The two dataset builders use slightly different names for candidate
    # frame-index metadata. Normalize those names before checking row identity.
    def identity(row, contextual: bool):
        incoming_frame = (
            row.get("incoming_candidate_frame_index") if contextual
            else row.get("incoming_frame_index")
        )
        outgoing_frame = (
            row.get("outgoing_candidate_frame_index") if contextual
            else row.get("outgoing_frame_index")
        )
        required_values = [
            row.get("episode_id"), row.get("annotation_file"), row.get("current_index"),
            row.get("incoming_candidate_position"), row.get("outgoing_candidate_position"),
            incoming_frame, outgoing_frame,
        ]
        if any(value is None for value in required_values):
            raise ValueError(f"Metadata row is missing an identity field: {row}")
        return tuple(str(value) for value in required_values)

    for i, (a, b) in enumerate(zip(cmeta, xmeta)):
        if identity(a, contextual=False) != identity(b, contextual=True):
            raise ValueError(f"Metadata alignment mismatch at pair row {i}: "
                             f"{identity(a, False)} vs {identity(b, True)}")

    cp = torch.load(args.candidate_checkpoint, map_location=device, weights_only=False)
    xp = torch.load(args.contextual_checkpoint, map_location=device, weights_only=False)
    cval_eps = set(str(x) for x in cp["val_episode_ids"])
    xval_eps = set(str(x) for x in xp["val_episode_ids"])
    if cval_eps != xval_eps:
        raise ValueError("Candidate and contextual checkpoints use different validation episode sets")

    episode_ids = np.asarray([str(x["episode_id"]) for x in cmeta], dtype=object)
    val_mask = np.asarray([x in cval_eps for x in episode_ids], dtype=bool)
    if not val_mask.any():
        raise ValueError("No validation comparisons found using saved checkpoint episode IDs")

    c_pref = np.asarray(cand["preferred_features"], dtype=np.float32)
    c_less = np.asarray(cand["less_preferred_features"], dtype=np.float32)
    x_pref = np.asarray(ctx["preferred_set_features"], dtype=np.float32)
    x_less = np.asarray(ctx["less_preferred_set_features"], dtype=np.float32)
    n = len(cmeta)
    if c_pref.shape != (n, 27) or c_less.shape != (n, 27):
        raise ValueError("Candidate feature arrays must have shape (N,27)")
    if x_pref.shape != (n, 6, 27) or x_less.shape != (n, 6, 27):
        raise ValueError("Contextual feature arrays must have shape (N,6,27)")

    cm = np.asarray(cp["feature_mean"], dtype=np.float32)
    cs = np.asarray(cp["feature_std"], dtype=np.float32)
    xm = np.asarray(xp["feature_mean"], dtype=np.float32)
    xs = np.asarray(xp["feature_std"], dtype=np.float32)
    if any(v.shape != (27,) for v in (cm, cs, xm, xs)):
        raise ValueError("Unexpected checkpoint normalization-statistic shape")

    c_pref_n = (c_pref - cm) / cs
    c_less_n = (c_less - cm) / cs
    x_pref_n = (x_pref - xm[None, None, :]) / xs[None, None, :]
    x_less_n = (x_less - xm[None, None, :]) / xs[None, None, :]

    cmodel = CandidateScorer().to(device)
    cmodel.load_state_dict(cp["model_state_dict"])
    cmodel.eval()
    xmodel = SetScorer().to(device)
    xmodel.load_state_dict(xp["model_state_dict"])
    xmodel.eval()

    with torch.no_grad():
        c_diff = (
            cmodel(torch.from_numpy(c_pref_n[val_mask]).to(device))
            - cmodel(torch.from_numpy(c_less_n[val_mask]).to(device))
        ).cpu().numpy()
        x_diff = (
            xmodel(torch.from_numpy(x_pref_n[val_mask]).to(device))
            - xmodel(torch.from_numpy(x_less_n[val_mask]).to(device))
        ).cpu().numpy()

    c_correct = c_diff > 0
    x_correct = x_diff > 0
    val_eps_rows = episode_ids[val_mask]
    unique_eps = np.asarray(sorted(set(val_eps_rows.tolist())), dtype=object)

    # Episode-clustered paired bootstrap: resample episodes, retaining all
    # comparisons from each sampled episode, so within-episode dependence stays.
    per_episode = {}
    for ep in unique_eps:
        mask = val_eps_rows == ep
        per_episode[str(ep)] = (
            int(c_correct[mask].sum()),
            int(x_correct[mask].sum()),
            int(mask.sum()),
        )

    rng = np.random.default_rng(args.seed)
    boot_delta = np.empty(args.bootstrap_samples, dtype=np.float64)
    for b in range(args.bootstrap_samples):
        sampled = rng.choice(unique_eps, size=len(unique_eps), replace=True)
        c_num = x_num = denom = 0
        for ep in sampled:
            a, z, count = per_episode[str(ep)]
            c_num += a
            x_num += z
            denom += count
        boot_delta[b] = (x_num - c_num) / denom

    c_acc = float(c_correct.mean())
    x_acc = float(x_correct.mean())
    ci_low, ci_high = np.quantile(boot_delta, [0.025, 0.975]).tolist()

    report = {
        "validation_comparisons": int(val_mask.sum()),
        "validation_episodes": int(len(unique_eps)),
        "episode_split_match": True,
        "row_metadata_alignment": True,
        "candidate_only_pair_accuracy": c_acc,
        "contextual_set_pair_accuracy": x_acc,
        "absolute_difference_contextual_minus_candidate": x_acc - c_acc,
        "difference_percentage_points": 100.0 * (x_acc - c_acc),
        "episode_clustered_paired_bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "confidence_level": 0.95,
            "difference_ci_low": float(ci_low),
            "difference_ci_high": float(ci_high),
            "interpretation": (
                "The interval estimates uncertainty in the paired accuracy difference while "
                "resampling episodes as clusters. It does not establish future-prediction gains."
            ),
        },
        "candidate_checkpoint_best_epoch": int(cp["best_epoch"]),
        "contextual_checkpoint_best_epoch": int(xp["best_epoch"]),
        "note": (
            "Both models are evaluated on identical held-out teacher comparisons. "
            "This is preference-prediction evaluation only, not Ctrl-World prediction evaluation."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
