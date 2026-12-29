"""Print environment information used by the benchmark (no network installs)."""

import importlib.util
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party"))


def main():
    print("Python:", sys.version.split()[0])
    print("Platform:", platform.platform())
    try:
        import torch
        print("torch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
    except ImportError:
        print("torch: MISSING")
    for module in ("numpy", "pandas", "matplotlib", "torch_dct"):
        print(f"{module}:", bool(importlib.util.find_spec(module)))
    print("Project:", ROOT)


if __name__ == "__main__":
    main()
