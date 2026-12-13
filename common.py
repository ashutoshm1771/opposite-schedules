"""Shared utilities for the reproduction code.

All randomness in this package flows through NumPy's ``Generator`` API seeded by
:func:`seed_from`, a *deterministic* hash of the run configuration. Unlike the
built-in ``hash()`` (which is randomized per process unless ``PYTHONHASHSEED`` is
fixed), :func:`seed_from` returns the same seed on every machine and in every
Python session, so all results are reproducible bit for bit.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

# Directory that receives every generated artifact (JSON results and figures).
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def out_path(name: str) -> str:
    """Return the absolute path for an output artifact, creating ``results/``."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)


def seed_from(*keys) -> int:
    """Deterministic 32-bit seed derived from the given configuration keys.

    A portable, ``PYTHONHASHSEED``-independent replacement for ``hash(...)``.
    """
    payload = "|".join(repr(k) for k in keys).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def rng_from(*keys) -> np.random.Generator:
    """A NumPy ``Generator`` seeded deterministically from ``keys``."""
    return np.random.default_rng(seed_from(*keys))


def wsd_schedule(eta: float, cf: float, T: int) -> np.ndarray:
    """Warmup-free WSD learning-rate schedule of length ``T``.

    The rate is held at the peak value ``eta`` for the first ``(1 - cf)`` fraction
    of steps and then decays linearly to ``0`` over the final ``cf`` fraction.
    This matches the schedule used throughout the paper; warmup plays no role on
    the post-warmup quadratic (see the ``(L0, L1)`` section of the main text).
    """
    t = np.arange(T)
    t0 = int(np.floor((1.0 - cf) * T))
    e = np.full(T, float(eta))
    if t0 < T:
        e[t0:] = eta * (1.0 - (t[t0:] - t0 + 1) / (T - t0))
    return np.maximum(e, 0.0)
