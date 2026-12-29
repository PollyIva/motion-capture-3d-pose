"""Paths and experiment settings for the pretrained-model comparison."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

THIRD_PARTY = PROJECT_ROOT / "third_party"
for name in ("PoseFormerV2", "VideoPose3D"):
    path = str(THIRD_PARTY / name)
    if path not in sys.path:
        sys.path.insert(0, path)
third_party_root = str(THIRD_PARTY)
if third_party_root not in sys.path:
    sys.path.insert(0, third_party_root)

CONFIG_PATH = PROJECT_ROOT / "configs" / "default.json"


def load_config(path=None):
    path = Path(path or CONFIG_PATH)
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    cfg["_paths"] = {
        "root": str(PROJECT_ROOT),
        "raw_txt": str(PROJECT_ROOT / cfg["data"]["raw_dir"]),
        "processed": str(PROJECT_ROOT / cfg["data"]["processed_dir"]),
        "results": str(PROJECT_ROOT / cfg["output"]["results_dir"]),
        "videopose3d_checkpoint": str(PROJECT_ROOT / cfg["checkpoints"]["videopose3d"]),
        "poseformerv2_checkpoint": str(PROJECT_ROOT / cfg["checkpoints"]["poseformerv2"]),
    }
    return cfg
