"""Evaluation metrics and 2D corruption helpers."""

import numpy as np


def mpjpe(pred, target):
    """Mean per-joint position error in millimeters (root-relative)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")
    return float(np.linalg.norm(pred - target, axis=-1).mean() * 1000.0)


def procrustes_align(pred, target):
    """Rigid + scale alignment of ``pred`` onto ``target`` (last axis = xyz)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    pred_mean = pred.mean(axis=-2, keepdims=True)
    target_mean = target.mean(axis=-2, keepdims=True)
    x = pred - pred_mean
    y = target - target_mean
    cov = np.einsum("...ji,...jk->...ik", x, y)
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    adjust = np.broadcast_to(np.eye(3), u.shape).copy()
    adjust[..., -1, -1] = d
    rotation = u @ adjust @ vt
    rotated = x @ rotation
    scale = np.sum(rotated * y) / np.maximum(np.sum(x * x), 1e-12)
    return scale[..., None, None] * rotated + target_mean


def p_mpjpe(pred, target):
    """PA-MPJPE (protocol #2) in millimeters."""
    return mpjpe(procrustes_align(pred, target), target)


def corrupt_2d(poses_2d, noise_std_px, missing_rate=0.0, rng=None):
    """Add pixel-space Gaussian noise and randomly zero out joints."""
    rng = np.random.default_rng() if rng is None else rng
    out = np.asarray(poses_2d, dtype=np.float32).copy()
    if noise_std_px:
        out += rng.normal(0.0, noise_std_px, size=out.shape).astype(np.float32)
    if missing_rate:
        mask = rng.random(out.shape[:-1]) < missing_rate
        out[mask] = 0.0
    return out
