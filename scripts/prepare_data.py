"""Build the shared evaluation dataset from Kaggle Human3.6M text files."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_builder import build_eval_dataset


if __name__ == "__main__":
    build_eval_dataset()
