"""Run the complete quality / robustness / speed comparison."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark import run_benchmark
from src.data_builder import load_eval_dataset


def main():
    load_eval_dataset()
    result = run_benchmark()
    for name in ("quality", "robustness", "speed"):
        print(f"\n{name}")
        print(result[name].to_string(index=False))


if __name__ == "__main__":
    main()
