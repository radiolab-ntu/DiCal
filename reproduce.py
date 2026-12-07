"""Run the Qwen3.5-9B / MMLU experiment."""

import argparse
from pathlib import Path

import numpy as np

from dical.evaluation import evaluate
from dical.inference import collect_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", type=Path, help="Reuse an NPZ created by extract_logits.py")
    parser.add_argument("--seed", type=int, default=2, help="Calibration/test split seed")
    parser.add_argument("--batch-size", type=int, default=16, help="GPU inference batch size")
    args = parser.parse_args()
    if args.logits is None:
        base, post, labels = collect_logits(args.batch_size)
    else:
        with np.load(args.logits, allow_pickle=False) as data:
            base, post, labels = data["base"], data["post"], data["labels"]
    evaluate(base, post, labels, seed=args.seed)


if __name__ == "__main__":
    main()
