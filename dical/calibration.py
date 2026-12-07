"""Label-free DiCal layer selection and temperature fitting."""

import numpy as np


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def select_layer(base_prob, post_prob, agree):
    """Fit a continuous two-slope regression to the disagreement–agreement JSD gap."""
    p = base_prob.clip(min=1e-8)
    q = post_prob.clip(min=1e-8)
    midpoint = (p + q) / 2
    jsd = (p * np.log(p / midpoint) + q * np.log(q / midpoint)).sum(axis=-1) / 2
    gap = jsd[~agree].mean(axis=0) - jsd[agree].mean(axis=0)
    layers = np.arange(len(gap))
    fits = []
    for layer in range(1, len(gap) - 1):
        design = np.column_stack((np.ones_like(layers), layers, (layers - layer).clip(min=0)))
        coef = np.linalg.lstsq(design, gap, rcond=None)[0]
        error = np.square(gap - design @ coef).sum()
        fits.append((coef[2] <= 0, error, layer))
    # Prefer a positive slope change. Within that set, minimize squared error.
    return min(fits)[2]


def disagreement_targets(base, post, layer):
    rows = np.arange(len(base))
    a = base[:, -1].argmax(axis=1)
    b = post[:, -1].argmax(axis=1)
    base_prob = softmax(base[:, -1])
    coverage = base_prob[rows, a] + base_prob[rows, b]
    base_margin = base[rows, layer:, a] - base[rows, layer:, b]
    post_margin = post[rows, layer:, b] - post[rows, layer:, a]
    evidence = base_margin.mean(axis=1) - post_margin.mean(axis=1)
    z = (evidence - evidence.mean()) / (evidence.std() + 1e-8)
    return coverage / (1 + np.exp(z))


class Adam:
    """Adam for a single scalar, with the original learning rate of 0.05."""

    def __init__(self, initial):
        self.value = initial
        self.first = self.second = 0.0
        self.steps = 0

    def update(self, gradient):
        self.steps += 1
        self.first = 0.9 * self.first + 0.1 * gradient
        self.second = 0.999 * self.second + 0.001 * gradient**2
        mean = self.first / (1 - 0.9**self.steps)
        variance = self.second / (1 - 0.999**self.steps)
        self.value -= 0.05 * mean / (np.sqrt(variance) + 1e-8)


def fit(base, post):
    """Learn the layer and both temperatures using calibration logits alone."""
    base_prob, post_prob = softmax(base), softmax(post)
    agree = base[:, -1].argmax(axis=1) == post[:, -1].argmax(axis=1)
    if agree.all() or not agree.any():
        raise ValueError("Layer selection needs both agreements and disagreements.")
    layer = select_layer(base_prob, post_prob, agree)

    agreement_temperature = Adam(1.0)
    for _ in range(300):
        for start in range(0, len(base), 128):
            batch = slice(start, start + 128)
            mask = agree[batch]
            if mask.any():
                t = max(agreement_temperature.value, 1e-8)
                logits = post[batch, -1]
                # d KL(base || post/T) / dT, averaged over the entire batch.
                delta = base_prob[batch, -1] - softmax(logits / t)
                gradient = (delta[mask] * logits[mask]).sum() / (len(mask) * t**2)
                agreement_temperature.update(gradient)

    targets = disagreement_targets(base[~agree], post[~agree], layer)
    logits = post[~agree, -1]
    rows = np.arange(len(logits))
    winner = logits.argmax(axis=1)
    gaps = logits[rows, winner, None] - logits
    gaps = gaps[np.arange(4) != winner[:, None]].reshape(-1, 3)

    log_temperature = Adam(0.0)
    for _ in range(300):
        t = np.exp(log_temperature.value)
        confidence = softmax(logits / t)[rows, winner]
        # d BCE(confidence, target) / d log(T), via the winner's log-odds.
        expected_gap = (softmax(-gaps / t) * gaps).sum(axis=1)
        log_temperature.update(((targets - confidence) * expected_gap / t).mean())

    return layer, agreement_temperature.value, np.exp(log_temperature.value)
