"""Quality, speed and noise-robustness benchmark for the two pretrained models."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data_builder import load_eval_dataset
from .metrics import corrupt_2d, mpjpe, p_mpjpe
from .model_poseformerv2 import PoseFormerV2Model
from .model_videopose3d import VideoPose3DModel


def _select_device(requested):
    requested = str(requested)
    if requested.startswith("cuda"):
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except ImportError:
            pass
    return "cpu"


def _predict_sequences(model, records, key):
    outputs = []
    for record in records:
        outputs.append(model.predict(record[key]))
    return outputs


def run_benchmark(cfg=None, verbose=True):
    cfg = load_config() if cfg is None else cfg
    payload, cfg = load_eval_dataset(cfg)
    records = payload["sequences"]
    cfg["evaluation"]["device"] = _select_device(cfg["evaluation"]["device"])
    device = cfg["evaluation"]["device"]
    if verbose:
        print(f"Device: {device}; sequences: {len(records)}")

    def log(*args):
        if verbose:
            print(*args)

    models = [VideoPose3DModel(cfg, device=device), PoseFormerV2Model(cfg, device=device)]

    metrics_rows = []
    action_rows = []
    predictions = {}
    for model in models:
        key = "poses_2d_coco" if isinstance(model, VideoPose3DModel) else "poses_2d_h36m"
        log(f"\nPredicting: {model.name}")
        preds = _predict_sequences(model, records, key)
        predictions[model.name] = preds
        errors, pa_errors = [], []
        per_action = {}
        for record, pred in zip(records, preds):
            gt = record["poses_3d"][:, :17, :]
            error = mpjpe(pred, gt)
            errors.append(error)
            pa_errors.append(p_mpjpe(pred, gt))
            per_action.setdefault(record["action"], []).append(error)
        metrics_rows.append({
            "model": model.name,
            "mpjpe_mm": float(np.mean(errors)),
            "p_mpjpe_mm": float(np.mean(pa_errors)),
            "mpjpe_std_mm": float(np.std(errors)),
            "sequences": len(records),
            "frames": int(sum(len(r["poses_3d"]) for r in records)),
        })
        for action, action_errors in sorted(per_action.items()):
            action_rows.append({
                "model": model.name,
                "action": action,
                "mpjpe_mm": float(np.mean(action_errors)),
                "sequences": len(action_errors),
            })
        log(f"  MPJPE {metrics_rows[-1]['mpjpe_mm']:.2f} mm | PA-MPJPE {metrics_rows[-1]['p_mpjpe_mm']:.2f} mm")

    robustness_sequences = records[: int(cfg["evaluation"]["robustness_sequences"])]
    noise_levels = cfg["evaluation"]["noise_std_px"]
    repeats = int(cfg["evaluation"]["noise_repeats"])
    missing_rate = float(cfg["evaluation"]["missing_joint_rate"])
    robustness_rows = []
    log("\nNoise robustness")
    for model in models:
        key = "poses_2d_coco" if isinstance(model, VideoPose3DModel) else "poses_2d_h36m"
        clean = np.mean([
            mpjpe(pred, record["poses_3d"][:, :17, :])
            for record, pred in zip(robustness_sequences, predictions[model.name][:len(robustness_sequences)])
        ])
        # Explicit no-corruption baseline (no Gaussian noise, no random joint dropout).
        robustness_rows.append({
            "model": model.name,
            "noise_std_px": -1,
            "missing_joint_rate": 0.0,
            "mpjpe_mm": float(clean),
            "delta_from_clean_mm": 0.0,
            "clean_mpjpe_mm": float(clean),
            "condition": "clean",
        })
        for noise_std in noise_levels:
            errors = []
            for repeat in range(repeats):
                rng = np.random.default_rng(cfg["seed"] + repeat)
                corrupted = [corrupt_2d(r[key], noise_std, missing_rate, rng) for r in robustness_sequences]
                preds = [model.predict(x) for x in corrupted]
                for record, pred in zip(robustness_sequences, preds):
                    errors.append(mpjpe(pred, record["poses_3d"][:, :17, :]))
            value = float(np.mean(errors))
            robustness_rows.append({
                "model": model.name,
                "noise_std_px": noise_std,
                "missing_joint_rate": missing_rate,
                "mpjpe_mm": value,
                "delta_from_clean_mm": value - clean,
                "clean_mpjpe_mm": clean,
                "condition": "noise+dropout" if missing_rate > 0 else "noise_only",
            })
            log(f"  {model.name}: sigma={noise_std}px, dropout={missing_rate:.0%} -> {value:.2f} mm (+{value - clean:.2f})")

    speed_rows = []
    log("\nSpeed")
    sample = records[0]
    warmup = int(cfg["evaluation"]["speed_warmup"])
    runs = int(cfg["evaluation"]["speed_runs"])
    e2e_runs = max(3, runs // 2)
    for model in models:
        key = "poses_2d_coco" if isinstance(model, VideoPose3DModel) else "poses_2d_h36m"
        window_size = model.receptive_field if hasattr(model, "receptive_field") else model.frames
        single_window = model._prepare(sample[key])[None, :window_size]
        sample_2d = sample[key][:window_size]
        tensor = torch.from_numpy(single_window.astype(np.float32)).to(device)

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        sync()
        for _ in range(warmup):
            _ = model.model(tensor)
        sync()
        t0 = time.perf_counter()
        for _ in range(runs):
            _ = model.model(tensor)
        sync()
        forward_ms = (time.perf_counter() - t0) / runs * 1000.0

        for _ in range(max(2, warmup // 2)):
            _ = model.predict(sample_2d)
        sync()
        t0 = time.perf_counter()
        for _ in range(e2e_runs):
            _ = model.predict(sample_2d)
        sync()
        end_to_end_ms = (time.perf_counter() - t0) / e2e_runs * 1000.0

        speed_rows.append({
            "model": model.name,
            "device": device,
            "window_frames": int(window_size),
            "forward_ms_per_window": forward_ms,
            "forward_fps_windows": 1000.0 / forward_ms,
            "end_to_end_ms_per_sequence": end_to_end_ms,
            "end_to_end_ms_per_frame": end_to_end_ms / window_size,
            "end_to_end_fps": window_size * 1000.0 / end_to_end_ms,
            "batch": 1,
            "test_time_augmentation": model.tta,
        })
        log(f"  {model.name}: forward {forward_ms:.2f} ms/window | end-to-end {end_to_end_ms:.2f} ms for {window_size} frames ({window_size * 1000.0 / end_to_end_ms:.1f} FPS)")

    results_dir = Path(cfg["_paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)
    quality_df = pd.DataFrame(metrics_rows)
    action_df = pd.DataFrame(action_rows)
    robustness_df = pd.DataFrame(robustness_rows)
    speed_df = pd.DataFrame(speed_rows)
    quality_df.to_csv(results_dir / "quality.csv", index=False)
    action_df.to_csv(results_dir / "quality_by_action.csv", index=False)
    robustness_df.to_csv(results_dir / "robustness.csv", index=False)
    speed_df.to_csv(results_dir / "speed.csv", index=False)

    summary = {
        "device": device,
        "quality": metrics_rows,
        "speed": speed_rows,
        "noise_levels_px": noise_levels,
        "missing_joint_rate": missing_rate,
        "dataset": payload["metadata"],
        "config": {
            "models": cfg["models"],
            "evaluation": cfg["evaluation"],
        },
        "notes": [
            "2D inputs are oracle projections of reconstructed 3D joints, not real detector outputs.",
            "MPJPE is computed in a shared virtual-camera coordinate system; compare models relatively, not against published H36M numbers.",
            "Speed reports a single raw forward pass and the full predict() path including sliding windows and flip TTA.",
            "Robustness includes an explicit no-corruption baseline (noise=-1/no dropout row) and noise sweep rows where the configured random joint dropout is applied at every sigma, including sigma=0 px.",
            "Robustness is evaluated on a fixed subset of sequences; the clean baseline there can differ from overall MPJPE on the full evaluation set.",
        ],
    }
    with (results_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    sample_pred = {
        name: {"prediction": preds[0], "target": records[0]["poses_3d"][:, :17, :]}
        for name, preds in predictions.items()
    }
    np.savez_compressed(results_dir / "sample_predictions.npz", **sample_pred)

    return {
        "quality": quality_df,
        "quality_by_action": action_df,
        "robustness": robustness_df,
        "speed": speed_df,
        "summary": summary,
    }
