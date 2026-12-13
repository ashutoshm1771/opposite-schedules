"""Adam update-magnitude measurement on the digits MLP (technical appendix).

Tracks ||theta_{t+1} - theta_t|| / (eta * sqrt(d)) -- the per-step update norm as
a fraction of a full sign step -- averaged over a 10-step window, along
constant-rate Adam runs, together with the full-batch gradient norm. A
Theta(1)-normalized update keeps this fraction roughly constant; a self-annealing
update shrinks it as the gradient collapses.

Output: stdout table and results/adam_step_norm_results.json
"""
from __future__ import annotations

import json

import numpy as np

from common import out_path
from mlp import N_PARAMS, init_params, load_data, loss_grad

Xtr, ytr, _, _ = load_data()
BATCH, T = 32, 4000


def run(eta, checkpoints):
    """One constant-rate Adam run; return per-checkpoint (fraction, grad norm)."""
    params = init_params(0)
    r = np.random.default_rng(2000)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    win, rows = [], []
    for t in range(1, T + 1):
        idx = r.integers(0, len(Xtr), BATCH)
        _, g = loss_grad(params, Xtr[idx], ytr[idx])
        upd2 = 0.0
        for k, (p, gi) in enumerate(zip(params, g)):
            m[k] = 0.9 * m[k] + 0.1 * gi
            v[k] = 0.999 * v[k] + 0.001 * gi * gi
            step = eta * (m[k] / (1 - 0.9 ** t)) / (
                np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            upd2 += float(np.sum(step * step))
            p -= step
        win.append(np.sqrt(upd2) / (eta * np.sqrt(N_PARAMS)))
        if len(win) > 10:
            win.pop(0)
        if t in checkpoints:
            _, gf = loss_grad(params, Xtr, ytr)
            gnorm = np.sqrt(sum(float(np.sum(gi * gi)) for gi in gf))
            frac = float(np.mean(win))
            rows.append(dict(t=t, frac=frac, grad_norm=float(gnorm)))
            print(f"t={t:5d}  ||update||/(eta*sqrt(d)) = {frac:.3f}"
                  f"   ||grad_full|| = {gnorm:.2e}", flush=True)
    return rows


if __name__ == "__main__":
    print("d_params =", N_PARAMS, "; sqrt(d) =", round(np.sqrt(N_PARAMS), 1))
    checkpoints = {50, 100, 200, 400, 800, 1600, 3200, 4000}
    out = {}
    for eta in [1e-3, 3e-3]:
        print(f"-- Adam eta={eta} --")
        out[f"eta={eta}"] = run(eta, checkpoints)
    with open(out_path("adam_step_norm_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE -> results/adam_step_norm_results.json")
