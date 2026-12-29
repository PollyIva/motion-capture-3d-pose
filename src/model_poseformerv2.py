"""Inference wrapper for the pretrained PoseFormerV2 (Transformer) model."""

from types import SimpleNamespace

import numpy as np
import torch

from .config import load_config
from .skeleton import H36M17_LEFT, H36M17_RIGHT


class PoseFormerV2Model:
    name = "PoseFormerV2 (Transformer)"

    def __init__(self, cfg=None, device=None):
        cfg = load_config() if cfg is None else cfg
        params = cfg["models"]["poseformerv2"]
        self.frames = params["frames"]
        self.tta = params["test_time_augmentation"]
        self.width = cfg["camera"]["width"]
        self.height = cfg["camera"]["height"]
        self.device = torch.device(device or cfg["evaluation"]["device"])
        self.pad = (self.frames - 1) // 2

        from common.model_poseformer import PoseTransformerV2
        from common.camera import normalize_screen_coordinates

        self._normalize = normalize_screen_coordinates
        self.left = np.array(H36M17_LEFT, dtype=np.int64)
        self.right = np.array(H36M17_RIGHT, dtype=np.int64)
        self.flip_pairs = np.concatenate([self.left, self.right])
        self.flip_pairs_inv = np.concatenate([self.right, self.left])

        args = SimpleNamespace(
            embed_dim_ratio=params["embed_dim_ratio"],
            depth=params["depth"],
            number_of_kept_frames=params["frame_kept"],
            number_of_kept_coeffs=params["coeff_kept"],
        )
        self.model = PoseTransformerV2(
            num_frame=self.frames, num_joints=17, in_chans=2,
            num_heads=8, mlp_ratio=2.0, qkv_bias=True, qk_scale=None,
            drop_path_rate=0, args=args,
        )
        state = torch.load(
            cfg["_paths"]["poseformerv2_checkpoint"],
            map_location="cpu", weights_only=False,
        )["model_pos"]
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device).eval()

    def _prepare(self, poses_2d, width=None, height=None):
        poses = np.asarray(poses_2d, dtype=np.float32)
        w = self.width if width is None else width
        h = self.height if height is None else height
        poses = self._normalize(poses[..., :2], w=w, h=h)
        return np.pad(poses, ((self.pad, self.pad), (0, 0), (0, 0)), mode="edge")

    def predict(self, poses_2d_h36m, batch_size=64, width=None, height=None):
        """Return ``(T, 17, 3)`` root-relative camera-space predictions."""
        padded = self._prepare(poses_2d_h36m, width=width, height=height)
        n_frames = len(poses_2d_h36m)
        windows = np.stack([padded[i:i + self.frames] for i in range(n_frames)])

        flipped = windows.copy()
        flipped[..., 0] *= -1
        flipped[..., self.flip_pairs, :] = flipped[..., self.flip_pairs_inv, :]
        inputs = [windows]
        if self.tta:
            inputs.append(flipped)

        outputs = []
        with torch.no_grad():
            for batch in inputs:
                preds = []
                for start in range(0, n_frames, batch_size):
                    tensor = torch.from_numpy(batch[start:start + batch_size].astype(np.float32)).to(self.device)
                    pred = self.model(tensor).cpu().numpy()
                    preds.append(pred[:, 0])
                outputs.append(np.concatenate(preds, axis=0))

        if self.tta:
            outputs[1][:, :, 0] *= -1
            left_right = np.concatenate([self.left, self.right])
            right_left = np.concatenate([self.right, self.left])
            outputs[1][:, left_right, :] = outputs[1][:, right_left, :]
            outputs = [np.mean(np.stack(outputs, axis=0), axis=0)]
        return outputs[0].astype(np.float32)
