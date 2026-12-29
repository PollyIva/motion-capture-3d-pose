"""Build a shared evaluation set: 3D ground truth + oracle 2D projections."""

import json
import re
from pathlib import Path

import numpy as np

from .config import load_config
from .h36m_angles import angles_to_joints3d, format_diagnostics, parse_pose_txt
from .skeleton import h36m17_to_coco17, h36m32_to_17


def world_to_camera_virtual(poses_3d):
    """Convert root-relative Y-up poses to the camera frame used by both models.

    Camera frame follows Human3.6M/video-pose conventions: X right, Y down,
    Z positive into the scene. Root-relative pose keeps the root joint at zero.
    """
    poses_3d = np.asarray(poses_3d, dtype=np.float32)
    return poses_3d * np.array([1.0, -1.0, -1.0], dtype=np.float32)


def project_to_pixels(poses_3d_camera, camera):
    """Perspective projection of root-relative camera-frame poses to pixels."""
    poses_3d = np.asarray(poses_3d_camera, dtype=np.float64)
    cx, cy = camera["principal_point"]
    depth = camera["camera_distance"] + poses_3d[..., 2]
    depth = np.maximum(depth, 0.2)
    u = cx + camera["focal_length"] * poses_3d[..., 0] / depth
    v = cy + camera["focal_length"] * poses_3d[..., 1] / depth
    return np.stack([u, v], axis=-1).astype(np.float32)


def list_sequences(raw_dir):
    raw_dir = Path(raw_dir)
    sequences = []
    for path in sorted(raw_dir.rglob("*.txt")):
        match = re.fullmatch(r"([^/\\]+?)_([12])\.txt", path.name)
        subject = next((part for part in path.parts if re.fullmatch(r"S\d+", part)), None)
        if not match or subject is None:
            continue
        sequences.append({"subject": subject, "action": match.group(1), "path": path})
    return sequences


def dataset_report(raw_dir, sample_path=None):
    sequences = list_sequences(raw_dir)
    subjects = sorted({s["subject"] for s in sequences})
    actions = sorted({s["action"] for s in sequences})
    report = {
        "txt_files": len(sequences),
        "subjects": subjects,
        "actions": actions,
        "files_per_subject": {},
        "frames_per_subject": {},
        "format": "99 values/frame = 3 root translation (cm) + 32 axis-angle rotation vectors",
        "usable_for_pretrained_models": (
            "Not directly: models require 2D keypoints. Forward kinematics is applied "
            "to obtain 3D joints, then a virtual camera projects them to 2D."
        ),
    }
    frames_total = 0
    for subject in subjects:
        subset = [s for s in sequences if s["subject"] == subject]
        report["files_per_subject"][subject] = len(subset)
        n = 0
        for seq in subset:
            with seq["path"].open("r", encoding="utf-8-sig") as handle:
                n += sum(1 for line in handle if line.strip())
        report["frames_per_subject"][subject] = n
        frames_total += n
    report["frames_total"] = frames_total
    if sample_path is None and sequences:
        sample_path = sequences[0]["path"]
    if sample_path:
        report["sample_diagnostics"] = format_diagnostics(sample_path)
    return report


def build_eval_dataset(cfg=None, verbose=True):
    cfg = load_config() if cfg is None else cfg
    paths = cfg["_paths"]
    raw_dir = Path(paths["raw_txt"])
    out_dir = Path(paths["processed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    stride = int(cfg["data"]["frame_stride"])
    max_sequences = int(cfg["evaluation"]["max_sequences"])
    test_subjects = set(cfg["data"]["test_subjects"])
    actions = set(cfg["data"]["actions"])
    camera = cfg["camera"]

    sequences = [
        s for s in list_sequences(raw_dir)
        if s["subject"] in test_subjects and s["action"] in actions
    ]
    selected = []
    for seq in sequences:
        if max_sequences and len(selected) >= max_sequences:
            break
        selected.append(seq)

    records = []
    for seq in selected:
        angles = parse_pose_txt(seq["path"])[::stride]
        joints32 = angles_to_joints3d(angles).astype(np.float32)
        joints17 = h36m32_to_17(joints32)
        joints17 = joints17 - joints17[:, :1, :]
        joints_camera = world_to_camera_virtual(joints17)
        poses2d = project_to_pixels(joints_camera, camera)
        records.append({
            "subject": seq["subject"],
            "action": seq["action"],
            "poses_3d": joints_camera.astype(np.float32),
            "poses_2d_h36m": poses2d,
            "poses_2d_coco": h36m17_to_coco17(poses2d),
            "frames_total": int(len(angles) * stride),
        })

    payload = {
        "sequences": records,
        "metadata": {
            "camera": camera,
            "stride": stride,
            "subjects": sorted(test_subjects),
            "joint_layout_3d": "H36M-17",
            "joint_layout_2d_videopose3d": "COCO-17",
            "joint_layout_2d_poseformerv2": "H36M-17",
            "units_3d": "meters, root-relative, camera frame (X right, Y down, Z into scene)",
        },
    }
    out_path = out_dir / "eval_dataset.npz"
    np.savez_compressed(out_path, payload=np.array(payload, dtype=object))

    report = dataset_report(raw_dir)
    with (out_dir / "dataset_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    if verbose:
        print(f"Selected {len(records)} test sequences, {sum(len(r['poses_3d']) for r in records)} frames")
        print(f"Saved: {out_path}")
    return out_path, report


def load_eval_dataset(cfg=None):
    cfg = load_config() if cfg is None else cfg
    path = Path(cfg["_paths"]["processed"]) / "eval_dataset.npz"
    if not path.exists():
        build_eval_dataset(cfg)
    with np.load(path, allow_pickle=True) as data:
        return data["payload"].item(), cfg
