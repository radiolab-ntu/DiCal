"""Evaluate Vanilla and DiCal on the same held-out MMLU split."""

import math

import numpy as np

from .calibration import fit, softmax


def metrics(probs, labels, agree):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bin_id = np.searchsorted(np.linspace(0, 1, 11)[1:-1], confidence, side="right")

    def bin_errors(selected):
        bins = bin_id[selected]
        counts = np.bincount(bins, minlength=10)
        residual = correct[selected] - confidence[selected]
        sums = abs(np.bincount(bins, weights=residual, minlength=10))
        return sums.sum(), (sums / counts.clip(min=1)).max()

    total, mce = bin_errors(np.ones(len(labels), dtype=bool))
    grouped = sum(bin_errors(mask)[0] for mask in (agree, ~agree))
    return 100 * np.array([correct.mean(), grouped / len(labels), total / len(labels), mce])


def evaluate(base, post, labels, seed=2):
    if base.shape != (14042, 33, 4) or post.shape != base.shape or labels.shape != (len(base),):
        raise ValueError("Expected paired Qwen3.5-9B logits for all 14,042 MMLU questions.")
    if not (np.isfinite(base).all() and np.isfinite(post).all() and np.isin(labels, range(4)).all()):
        raise ValueError("MMLU inputs contain invalid logits or answer indices.")
    order = np.random.RandomState(seed).permutation(len(labels))
    test, cal = np.split(order, [math.ceil(0.7 * len(order))])
    layer, t_agree, t_disagree = fit(base[cal].astype(np.float64), post[cal].astype(np.float64))
    logits = post[test, -1]
    agree = base[test, -1].argmax(axis=1) == logits.argmax(axis=1)
    temperatures = np.where(agree, t_agree, t_disagree)
    vanilla = softmax(logits)
    dical = softmax(logits / temperatures[:, None])
    print(f"MMLU | Qwen3.5-9B | seed {seed} | {len(cal)} calibration / {len(test)} test")
    print(f"PDL (zero-based) = {layer}, T_agree = {t_agree:.4f}, T_disagree = {t_disagree:.4f}")
    print("Method      Accuracy %    AIECE %      ECE %      MCE %")
    for name, probs in (("Vanilla", vanilla), ("DiCal", dical)):
        values = metrics(probs, labels[test], agree)
        print(f"{name:<11}" + "".join(f"{v:11.3f}" for v in values))
