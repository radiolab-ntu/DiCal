"""Save MMLU logits locally for repeated calibration runs."""

import argparse
from pathlib import Path

import numpy as np

from dical.inference import collect_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/mmlu_logits.npz"))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.output.exists():
        parser.error(f"{args.output} already exists. Choose another --output.")
    base, post, labels = collect_logits(args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, base=base, post=post, labels=labels)
    print(f"Saved logits for {len(labels)} MMLU questions to {args.output}")


if __name__ == "__main__":
    main()
