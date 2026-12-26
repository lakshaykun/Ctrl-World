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
