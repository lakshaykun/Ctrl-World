"""Score each novel frame once, including transitions across interactions."""

from functools import lru_cache
from importlib.util import find_spec
import hashlib
from pathlib import Path
import numpy as np
from eval.scripts.metrics.pixel_metrics import compute_pixel_metrics
from eval.scripts.metrics.temporal_metrics import compute_temporal_metrics


@lru_cache(maxsize=1)
def lpips_model():
    import torch
    from eval.scripts.metrics.perceptual_metrics import load_local_lpips

    package = find_spec("lpips")
    if not package:
        return None, "LPIPS not installed"
    weights = Path(package.origin).parent / "weights/v0.1/alex.pth"
    backbone = Path(torch.hub.get_dir()) / "checkpoints/alexnet-owt-7be5be79.pth"
    for path, expected in [
        (weights, "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"),
        (backbone, "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"),
    ]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                return None, "unverified LPIPS weights"
    return load_local_lpips("alex", weights, "cpu")


def evaluate(out: Path, steps: int, *, banks=None) -> dict:
    refs, preds = [], []
    for i in range(steps):
        with np.load(
            out / f"interaction_{i:03d}_start_{4 * i}.npz", allow_pickle=False
        ) as data:
            if not np.array_equal(data["frame_indices"], np.arange(4 * i, 4 * i + 5)):
                raise ValueError("incorrect timestamps")
            for name, store in (("ground_truth", refs), ("prediction", preds)):
                x = data[name]
                if x.shape != (3, 5, 192, 320, 3) or x.dtype != np.uint8:
                    raise ValueError("bad decoded output")
                store.append(x[:, 1:])
    gt, pred = np.concatenate(refs, 1), np.concatenate(preds, 1)
    if banks is not None:
        for read in banks[8:]:
            read["lpips_diversity"] = bank_diversity(pred, [t - 1 for t in read["times"]])
    rows = compute_pixel_metrics(gt, pred, out.name)
    if len(rows) != 12 * steps:
        raise ValueError("missing camera frames")
    for r in rows:
        r["time"] = r["frame_position"] + 1
        if r["mse"] == 0:
            r["psnr"] = None
    try:
        temporal = compute_temporal_metrics(gt, pred, out.name)
        reason = None
    except Exception as exc:
        temporal = []
        reason = str(exc)
    perceptual = []
    try:
        model, lpips_error = lpips_model()
        if model is not None:
            from eval.scripts.metrics.perceptual_metrics import compute_lpips

            perceptual = compute_lpips(model, gt, pred, out.name, batch_size=4)
            if not all(np.isfinite(r["lpips"]) for r in perceptual):
                raise ValueError("nonfinite LPIPS")
    except Exception as exc:
        perceptual = []
        lpips_error = str(exc)
    return dict(
        lpips=perceptual,
        lpips_error=lpips_error,
        frames=rows,
        temporal=temporal,
        temporal_error=reason,
        means={
            k: float(np.mean([r[k] for r in rows if r[k] is not None]))
            if any(r[k] is not None for r in rows)
            else None
            for k in ("mse", "psnr", "ssim")
        },
    )


def bank_diversity(rgb: np.ndarray, times: list[int]) -> list[float]:
    """Per-camera mean pairwise LPIPS on six retained endpoint images."""
    from itertools import combinations
    from eval.scripts.metrics.perceptual_metrics import compute_lpips

    if len(set(times)) != 6 or min(times) < 0 or max(times) >= rgb.shape[1]:
        raise ValueError("expected six distinct available images")
    model, error = lpips_model()
    if model is None:
        raise ValueError(f"bank diversity requires LPIPS: {error}")
    left, right = zip(*combinations(times, 2))
    rows = compute_lpips(model, rgb[:, left], rgb[:, right], "bank", batch_size=4)
    scores = np.array([r["lpips"] for r in rows]).reshape(3, 15)
    if not np.isfinite(scores).all():
        raise ValueError("invalid bank LPIPS")
    return scores.mean(axis=1).tolist()


def clip_summary(out: Path, cfg: dict, *, controls=None) -> dict:
    """Paired full-cohort MSE with equal recording weight and pointwise intervals."""
    import json

    full = cfg["full"]
    groups = cfg["group_hashes"]
    recordings = sorted({groups[i] for i in full["ids"]})
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.integers(len(recordings), size=(10000, len(recordings)))
    errors = {}
    diversity = {}
    methods = list(cfg["methods"])
    if controls is not None:
        methods.extend(["clip_7", "recent_7"])
    for method in methods:
        values = {g: [] for g in recordings}
        pairs = {g: [] for g in recordings}
        for identity in full["ids"]:
            for seed in full["seeds"]:
                path = out / f"full-{method}" / f"{identity}-{seed}" / "metrics.json"
                if method in cfg["methods"]:
                    data = json.loads(path.read_text())
                else:
                    data = controls[method, identity]
                frames = [r["mse"] for r in data["frames"] if r["time"] > 12]
                if len(frames) != (full["steps"] - 3) * 12 or not np.isfinite(frames).all():
                    raise ValueError(f"incomplete CLIP evaluation in {path}")
                values[groups[identity]].append(np.mean(frames))
                pairs[groups[identity]].extend(
                    r["pairwise"] for r in data["history"] if r.get("pairwise") is not None
                )
        errors[method] = np.array([np.mean(v) for v in values.values()])
        diversity[method] = (float(np.mean([np.mean(v) for v in pairs.values()]))
                             if all(pairs.values()) else None)

    def difference(a, b):
        delta = errors[a] - errors[b]
        return dict(mean=float(delta.mean()),
                    ci95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())

    if controls is not None:
        if any(v is None or not np.isfinite(v) for v in diversity.values()):
            raise ValueError("missing pairwise diagnostics")
        return {m: dict(mse=float(errors[m].mean()), pairwise=diversity[m],
                        minus_recent=difference(m, "recent_7"),
                        minus_clip=difference(m, "clip_7")) for m in methods}

    return {str(k): dict(
        clip_mse=float(errors[f"clip_{k}"].mean()),
        recent_mse=float(errors[f"recent_{k}"].mean()),
        clip_minus_recent=difference(f"clip_{k}", f"recent_{k}"),
        clip_minus_fixed=difference(f"clip_{k}", "baseline"),
        clip_minus_k6=difference(f"clip_{k}", "clip_6"),
        clip_pairwise=diversity[f"clip_{k}"], recent_pairwise=diversity[f"recent_{k}"],
    ) for k in cfg["k_values"]}
