"""Inference wrapper for the pretrained VideoPose3D (temporal CNN) model."""

import numpy as np
import torch

from .config import load_config


class VideoPose3DModel:
    name = "VideoPose3D (Temporal CNN)"

    def __init__(self, cfg=None, device=None):
        cfg = load_config() if cfg is None else cfg
        params = cfg["models"]["videopose3d"]
        self.filter_widths = params["filter_widths"]
        self.channels = params["channels"]
        self.dropout = params["dropout"]
        self.tta = params["test_time_augmentation"]
        self.width = cfg["camera"]["width"]
        self.height = cfg["camera"]["height"]
        self.device = torch.device(device or cfg["evaluation"]["device"])

        from common.model import TemporalModel
        from common.camera import normalize_screen_coordinates
        from data.data_utils import coco_metadata

        self._normalize = normalize_screen_coordinates
        self.left = np.array(coco_metadata["keypoints_symmetry"][0], dtype=np.int64)
        self.right = np.array(coco_metadata["keypoints_symmetry"][1], dtype=np.int64)
        self.flip_pairs = np.concatenate([self.left, self.right])
        self.flip_pairs_inv = np.concatenate([self.right, self.left])
        self.out_left = np.array([4, 5, 6, 11, 12, 13], dtype=np.int64)
        self.out_right = np.array([1, 2, 3, 14, 15, 16], dtype=np.int64)

        self.model = TemporalModel(
            17, 2, 17, self.filter_widths,
            causal=False, dropout=self.dropout, channels=self.channels,
        )
        state = torch.load(
            cfg["_paths"]["videopose3d_checkpoint"],
            map_location="cpu", weights_only=True,
        )["model_pos"]
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device).eval()
        self.receptive_field = self.model.receptive_field()
        self.pad = (self.receptive_field - 1) // 2

    def _prepare(self, poses_2d, width=None, height=None):
        poses = np.asarray(poses_2d, dtype=np.float32)
        w = self.width if width is None else width
        h = self.height if height is None else height
        poses = self._normalize(poses[..., :2], w=w, h=h)
        return np.pad(poses, ((self.pad, self.pad), (0, 0), (0, 0)), mode="edge")

    def _to_windows(self, padded):
        windows = np.lib.stride_tricks.sliding_window_view(padded, self.receptive_field, axis=0)
        return np.ascontiguousarray(windows.transpose(0, 3, 1, 2), dtype=np.float32)

    def predict(self, poses_2d_coco, batch_size=128, width=None, height=None):
        """Return ``(T, 17, 3)`` root-relative camera-space predictions."""
        padded = self._prepare(poses_2d_coco, width=width, height=height)
        inputs = [self._to_windows(padded)]
        if self.tta:
            flipped = padded.copy()
            flipped[..., 0] *= -1
            flipped[..., self.flip_pairs, :] = flipped[..., self.flip_pairs_inv, :]
            inputs.append(self._to_windows(flipped))

        outputs = []
        with torch.no_grad():
            for batch in inputs:
                preds = []
                for start in range(0, len(batch), batch_size):
                    tensor = torch.from_numpy(batch[start:start + batch_size]).to(self.device)
                    preds.append(self.model(tensor)[:, 0].cpu().numpy())
                outputs.append(np.concatenate(preds, axis=0))

        if self.tta:
            flipped_out = outputs[1]
            flipped_out[..., 0] *= -1
            out_pairs = np.concatenate([self.out_left, self.out_right])
            out_pairs_inv = np.concatenate([self.out_right, self.out_left])
            flipped_out[:, out_pairs, :] = flipped_out[:, out_pairs_inv, :]
            return ((outputs[0] + flipped_out) / 2.0).astype(np.float32)
        return outputs[0].astype(np.float32)
