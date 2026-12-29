from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


H36M17_EDGES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# COCO-17 index -> H36M-17 index (only direct joints; head/hip/spine/chest are synthesized)
COCO_TO_H36M_DIRECT = {
    11: 4, 12: 1, 13: 5, 14: 2, 15: 6, 16: 3,
    5: 11, 6: 14, 7: 12, 8: 15, 9: 13, 10: 16,
}


def extract_coco_keypoints(video_path, cache_path=None, model_name='yolov8n-pose.pt', device=None):
    video_path = Path(video_path)
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            data = np.load(cache_path)
            return data['keypoints'].astype(np.float32)

    from ultralytics import YOLO

    model = YOLO(model_name)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video_path}')

    kpts_all = []
    prev = np.zeros((17, 3), dtype=np.float32)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = model.predict(frame, verbose=False, device=device, imgsz=640)
        result = results[0]
        if result.keypoints is None or len(result.keypoints) == 0:
            kpts_all.append(prev.copy())
            continue
        xy = result.keypoints.xy.cpu().numpy()
        if result.keypoints.conf is not None:
            conf = result.keypoints.conf.cpu().numpy()
        else:
            conf = np.ones(xy.shape[:2], dtype=np.float32)
        areas = []
        for i in range(len(xy)):
            valid = conf[i] > 0.2
            if valid.any():
                box = xy[i][valid]
                area = (box[:, 0].max() - box[:, 0].min()) * (box[:, 1].max() - box[:, 1].min())
            else:
                area = 0.0
            areas.append(area * (conf[i].mean() + 1e-6))
        idx = int(np.argmax(areas))
        kp = np.concatenate([xy[idx], conf[idx][:, None]], axis=1).astype(np.float32)
        if kp.shape[0] != 17:
            kp = prev.copy()
        kpts_all.append(kp)
        prev = kp
    cap.release()
    if not kpts_all:
        raise ValueError(f'No frames read from {video_path}')

    keypoints = np.stack(kpts_all, axis=0)
    keypoints = _interpolate_missing(keypoints)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, keypoints=keypoints)
    return keypoints


def _interpolate_missing(keypoints, conf_thr=0.2):
    # keypoints: (T,17,3)
    kpts = keypoints.copy()
    t, j, _ = kpts.shape
    for ji in range(j):
        bad = kpts[:, ji, 2] < conf_thr
        good = ~bad
        if good.sum() == 0:
            continue
        if bad.any():
            idx = np.arange(t)
            kpts[bad, ji, 0] = np.interp(idx[bad], idx[good], kpts[good, ji, 0])
            kpts[bad, ji, 1] = np.interp(idx[bad], idx[good], kpts[good, ji, 1])
            kpts[bad, ji, 2] = 0.2
    return kpts


def coco17_to_h36m17(kpts_coco):
    # kpts_coco: (T,17,3) in COCO order
    kpts = np.asarray(kpts_coco, dtype=np.float32)
    h36m = np.zeros((len(kpts), 17, 2), dtype=np.float32)
    conf = np.zeros((len(kpts), 17), dtype=np.float32)
    for c_idx, h_idx in COCO_TO_H36M_DIRECT.items():
        h36m[:, h_idx] = kpts[:, c_idx, :2]
        conf[:, h_idx] = kpts[:, c_idx, 2]

    l_hip, r_hip = kpts[:, 11, :2], kpts[:, 12, :2]
    l_sh, r_sh = kpts[:, 5, :2], kpts[:, 6, :2]
    nose = kpts[:, 0, :2]
    l_eye, r_eye = kpts[:, 1, :2], kpts[:, 2, :2]
    pelvis = 0.5 * (l_hip + r_hip)
    neck = 0.5 * (l_sh + r_sh)
    head = 0.5 * (l_eye + r_eye)
    # fallback for head when eyes are missing
    eye_conf = np.minimum(kpts[:, 1, 2], kpts[:, 2, 2])
    head = np.where((eye_conf > 0.2)[:, None], head, nose)
    spine = pelvis + 0.35 * (neck - pelvis)
    thorax = pelvis + 0.7 * (neck - pelvis)

    h36m[:, 0] = pelvis
    h36m[:, 7] = spine
    h36m[:, 8] = thorax
    h36m[:, 9] = neck
    h36m[:, 10] = head

    conf[:, 0] = np.minimum(kpts[:, 11, 2], kpts[:, 12, 2])
    conf[:, 7] = conf[:, 0] * 0.9
    conf[:, 8] = np.minimum(kpts[:, 5, 2], kpts[:, 6, 2])
    conf[:, 9] = conf[:, 8]
    conf[:, 10] = np.maximum(np.minimum(kpts[:, 1, 2], kpts[:, 2, 2]), kpts[:, 0, 2])
    return h36m, conf


def _camera_frame_to_display(points_3d):
    # model output: x right, y down, z forward (camera frame), root-relative.
    # matplotlib 3D is z-up, so remap to plot coords: x right, y depth, z up.
    pts = np.asarray(points_3d, dtype=np.float32).copy()
    pts[..., 1] *= -1
    pts[..., 2] *= -1
    return np.stack([pts[..., 0], -pts[..., 2], pts[..., 1]], axis=-1)


def _set_equal_3d(ax, points, margin=0.08):
    pts = points.reshape(-1, 3)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    span = float(np.max(maxs - mins))
    span = max(span, 1e-3) * (1.0 + margin)
    half = span / 2
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))


def _draw_2d_skeleton(ax, frame_rgb, points_2d, conf=None, edges=H36M17_EDGES, title='', conf_thr=0.2):
    ax.imshow(frame_rgb)
    pts = points_2d
    valid = np.ones(len(pts), dtype=bool) if conf is None else conf >= conf_thr
    for a, b in edges:
        if valid[a] and valid[b]:
            ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], color='#00d27a', linewidth=2)
    colors = np.where(valid[:, None], np.array([[1.0, 0.2, 0.2]]), np.array([[0.5, 0.5, 0.5]]))
    ax.scatter(pts[:, 0], pts[:, 1], c=colors, s=12)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, frame_rgb.shape[1])
    ax.set_ylim(frame_rgb.shape[0], 0)


def _draw_3d_skeleton(ax, points_3d, edges=H36M17_EDGES, color='#1f77b4', title='', limits=None):
    pts = points_3d
    for a, b in edges:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]], [pts[a, 2], pts[b, 2]], color=color, linewidth=2)
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=color, s=10, depthshade=False)
    if limits is not None:
        center, half = limits
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=15, azim=-70)
    ax.set_title(title, fontsize=9)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')


def _fixed_limits(points_seq, margin=0.08):
    # points_seq: (T,J,3) in display coordinates
    pts = points_seq.reshape(-1, 3)
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    center = (mins + maxs) / 2
    span = float(np.max(maxs - mins))
    span = max(span, 1e-3) * (1.0 + margin)
    return center, span / 2


def _figure_to_bgr(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


def render_comparison_video(
    video_path,
    coco_keypoints,
    h36m_2d,
    h36m_conf,
    pred_vp3d,
    pred_pfv2,
    output_path,
    fps=None,
    panel_size=(480, 480),
    max_frames=None,
):
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps is None:
        fps = src_fps
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # fallback: count
        total = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            total += 1
        cap.release()
        cap = cv2.VideoCapture(str(video_path))

    n = min(total, len(pred_vp3d), len(pred_pfv2), len(h36m_2d))
    if max_frames is not None:
        n = min(n, max_frames)

    vp_disp = _camera_frame_to_display(pred_vp3d[:n])
    pf_disp = _camera_frame_to_display(pred_pfv2[:n])
    limits_vp = _fixed_limits(vp_disp)
    limits_pf = _fixed_limits(pf_disp)
    # same scale for fair visual comparison
    half = max(limits_vp[1], limits_pf[1])
    center = (limits_vp[0] + limits_pf[0]) / 2
    shared_limits = (center, half)

    pw, ph = panel_size
    fig_w = (pw * 4) / 100
    fig_h = ph / 100
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    gs = fig.add_gridspec(1, 4, wspace=0.05)

    ax_img = fig.add_subplot(gs[0, 0])
    ax_2d = fig.add_subplot(gs[0, 1])
    ax_vp = fig.add_subplot(gs[0, 2], projection='3d')
    ax_pf = fig.add_subplot(gs[0, 3], projection='3d')

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (pw * 4, ph))
    if not writer.isOpened():
        raise RuntimeError(f'Failed to open VideoWriter for {output_path}')

    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for ax in (ax_img, ax_2d, ax_vp, ax_pf):
            ax.cla()

        ax_img.imshow(frame_rgb)
        ax_img.set_title('Original', fontsize=9)
        ax_img.set_xticks([]); ax_img.set_yticks([])

        _draw_2d_skeleton(ax_2d, frame_rgb, h36m_2d[i], conf=h36m_conf[i], edges=H36M17_EDGES, title='2D input (H36M-17)', conf_thr=0.2)
        _draw_3d_skeleton(ax_vp, vp_disp[i], edges=H36M17_EDGES, color='#2b6cb0', title='VideoPose3D (CNN)', limits=shared_limits)
        _draw_3d_skeleton(ax_pf, pf_disp[i], edges=H36M17_EDGES, color='#d97706', title='PoseFormerV2 (Transformer)', limits=shared_limits)

        fig.suptitle(f'{video_path.name}  |  frame {i+1}/{n}', fontsize=10)
        buf = _figure_to_bgr(fig)
        # ensure exact size
        if buf.shape[1] != pw * 4 or buf.shape[0] != ph:
            buf = cv2.resize(buf, (pw * 4, ph))
        writer.write(buf)
        del frame, frame_rgb, buf

    cap.release()
    writer.release()
    plt.close(fig)
    return {
        'output': str(output_path),
        'frames': n,
        'fps': float(fps),
        'size': [pw * 4, ph],
        'source_frames': total,
    }


def process_video(
    video_path,
    vp_model,
    pf_model,
    output_path,
    cache_dir=None,
    yolo_model='yolov8n-pose.pt',
    device=None,
    max_frames=None,
):
    """Detect 2D keypoints, run both 3D models, render a 4-panel comparison video."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    cache_dir = Path(cache_dir) if cache_dir is not None else output_path.parent / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    kp_cache = cache_dir / f'{stem}_coco_keypoints.npz'
    pred_cache = cache_dir / f'{stem}_predictions.npz'

    if kp_cache.exists():
        coco_kpts = np.load(kp_cache)['keypoints'].astype(np.float32)
    else:
        coco_kpts = extract_coco_keypoints(video_path, cache_path=kp_cache, model_name=yolo_model, device=device)

    h36m_2d, h36m_conf = coco17_to_h36m17(coco_kpts)
    coco_2d = coco_kpts[:, :, :2].astype(np.float32)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video_path}')
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if pred_cache.exists():
        data = np.load(pred_cache)
        pred_vp = data['vp3d'].astype(np.float32)
        pred_pf = data['pfv2'].astype(np.float32)
    else:
        pred_vp = vp_model.predict(coco_2d, width=frame_w, height=frame_h)
        pred_pf = pf_model.predict(h36m_2d, width=frame_w, height=frame_h)
        np.savez_compressed(pred_cache, vp3d=pred_vp, pfv2=pred_pf)

    meta = render_comparison_video(
        video_path=video_path,
        coco_keypoints=coco_kpts,
        h36m_2d=h36m_2d,
        h36m_conf=h36m_conf,
        pred_vp3d=pred_vp,
        pred_pfv2=pred_pf,
        output_path=output_path,
        max_frames=max_frames,
    )
    meta['video'] = str(video_path)
    meta['keypoint_cache'] = str(kp_cache)
    meta['prediction_cache'] = str(pred_cache)
    return meta
