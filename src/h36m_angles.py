"""Parser and forward kinematics for the Kaggle Human3.6M text files.

Each line of the Kaggle dataset is a 99-dimensional Human3.6M pose vector:
3 root translation values (cm) followed by 32 joint rotation vectors in
axis-angle/exponential-map form. These are **not** 3D joint coordinates.
Forward kinematics converts them to the 32 joint positions used by both models.
"""

from pathlib import Path

import numpy as np

from .skeleton import H36M_OFFSET_MM, H36M_PARENT, ROT_IND


def parse_pose_txt(path):
    """Read one Kaggle Human3.6M text file into ``(T, 99)`` float64 array."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"Empty file: {path}")

    rows = []
    for line_no, line in enumerate(lines, start=1):
        values = np.fromstring(line, sep=",", dtype=np.float64)
        if values.size != 99 or not np.isfinite(values).all():
            raise ValueError(
                f"{path}:{line_no}: expected 99 finite comma-separated values, got {values.size}"
            )
        rows.append(values)
    return np.stack(rows)


def expmap_to_rotmat(vectors):
    """Rodrigues formula, batched over ``(..., 3)`` axis-angle vectors."""
    vectors = np.asarray(vectors, dtype=np.float64)
    theta = np.linalg.norm(vectors, axis=-1, keepdims=True)
    safe_theta = np.where(theta < 1e-12, 1.0, theta)
    axis = vectors / safe_theta
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]

    zeros = np.zeros_like(x)
    cross = np.stack(
        [np.stack([zeros, -z, y], -1),
         np.stack([z, zeros, -x], -1),
         np.stack([-y, x, zeros], -1)],
        axis=-2,
    )
    identity = np.eye(3, dtype=np.float64)
    cos = np.cos(theta)[..., 0]
    sin = np.sin(theta)[..., 0]
    return identity + sin[..., None, None] * cross + (1.0 - cos)[..., None, None] * (cross @ cross)


def angles_to_joints3d(angles):
    """Convert ``(T, 99)`` angle poses to ``(T, 32, 3)`` joints in meters.

    Axes follow the convention used by VideoPose3D/PoseFormerV2: Y is vertical,
    the origin is the root joint of the first frame (translation is not removed
    here; callers usually subtract the root joint).
    """
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 2 or angles.shape[1] != 99:
        raise ValueError(f"Expected (T, 99) poses, got {angles.shape}")

    t = angles.shape[0]
    expmaps = angles[:, 3:99].reshape(t, 32, 3)
    rotations = expmap_to_rotmat(expmaps)

    joints = np.zeros((t, 32, 3), dtype=np.float64)
    for i in range(32):
        translation = np.zeros((t, 3), dtype=np.float64)
        if ROT_IND[i]:
            for axis, angle_index in enumerate(ROT_IND[i]):
                translation[:, axis] = angles[:, angle_index - 1]
        offset = H36M_OFFSET_MM[i] + translation
        parent = H36M_PARENT[i]
        if parent == -1:
            joints[:, i] = offset
            rotations[:, i] = rotations[:, i]
        else:
            joints[:, i] = np.einsum("ti,tij->tj", offset, rotations[:, parent]) + joints[:, parent]
            rotations[:, i] = rotations[:, i] @ rotations[:, parent]

    return joints / 1000.0


def load_sequence(path, root_relative=True):
    """Convenience loader returning root-relative ``(T, 32, 3)`` joints in meters."""
    joints = angles_to_joints3d(parse_pose_txt(path))
    if root_relative:
        joints = joints - joints[:, :1, :]
    return joints.astype(np.float32)


def format_diagnostics(path):
    angles = parse_pose_txt(path)
    rot_norms = np.linalg.norm(angles[:, 3:99].reshape(-1, 32, 3), axis=-1)
    joints = angles_to_joints3d(angles)
    bones = np.linalg.norm(joints[:, 1:2] - joints[:, 2:3], axis=-1)
    return {
        "path": str(path),
        "frames": int(angles.shape[0]),
        "columns": int(angles.shape[1]),
        "root_translation_std_cm": np.round(angles[:, :3].std(axis=0), 3).tolist(),
        "max_rotation_norm_rad": float(rot_norms.max()),
        "thigh_bone_mean_m": float(bones.mean()),
        "thigh_bone_std_m": float(bones.std()),
        "height_mean_m": float((joints[:, :, 1].max(axis=1) - joints[:, :, 1].min(axis=1)).mean()),
    }
