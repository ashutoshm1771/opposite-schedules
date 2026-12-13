"""Two-layer ReLU MLP on the scikit-learn digits dataset (pure NumPy).

Shared by ``mlp_realdata.py`` and ``adam_step_norm.py`` so that both experiments
use an identical model, data split, and initialization. The network is
``64 -> 128 -> 10`` with softmax cross-entropy loss (about 9,610 parameters).
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits

D_IN, H, C = 64, 128, 10                 # architecture: 64 -> 128 -> 10
N_TRAIN = 1500
N_PARAMS = D_IN * H + H + H * C + C       # 9,610 trainable parameters


def load_data():
    """Return ``(Xtr, ytr, Xte, yte)``; features scaled to ``[0, 1]``.

    The shuffle uses a fixed seed so the 1500/297 train/test split is identical
    across scripts and runs.
    """
    digits = load_digits()
    perm = np.random.default_rng(0).permutation(len(digits.data))
    X = digits.data[perm] / 16.0
    y = digits.target[perm]
    return X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:]


def init_params(seed: int):
    """He-initialized parameters ``[W1, b1, W2, b2]`` (biases zero)."""
    r = np.random.default_rng(1000 + seed)
    return [r.standard_normal((D_IN, H)) * np.sqrt(2.0 / D_IN), np.zeros(H),
            r.standard_normal((H, C)) * np.sqrt(2.0 / H), np.zeros(C)]


def loss_grad(params, Xb, yb, want_grad=True):
    """Softmax cross-entropy loss and, optionally, its parameter gradients."""
    W1, b1, W2, b2 = params
    Hpre = Xb @ W1 + b1
    Hact = np.maximum(Hpre, 0.0)
    logits = Hact @ W2 + b2
    logits = logits - logits.max(axis=1, keepdims=True)
    expl = np.exp(logits)
    P = expl / expl.sum(axis=1, keepdims=True)
    n = len(yb)
    nll = -np.mean(np.log(P[np.arange(n), yb] + 1e-300))
    if not want_grad:
        return nll, None
    dlogits = P.copy()
    dlogits[np.arange(n), yb] -= 1.0
    dlogits /= n
    gW2 = Hact.T @ dlogits
    gb2 = dlogits.sum(axis=0)
    dH = dlogits @ W2.T
    dH[Hpre <= 0] = 0.0
    gW1 = Xb.T @ dH
    gb1 = dH.sum(axis=0)
    return nll, [gW1, gb1, gW2, gb2]


def test_acc(params, Xte, yte):
    """Top-1 test accuracy."""
    W1, b1, W2, b2 = params
    Hact = np.maximum(Xte @ W1 + b1, 0.0)
    pred = (Hact @ W2 + b2).argmax(axis=1)
    return float(np.mean(pred == yte))


def flatten(grads):
    """Concatenate a list of parameter arrays into one flat vector."""
    return np.concatenate([g.ravel() for g in grads])
