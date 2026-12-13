"""Real-data check: MLP on the scikit-learn digits dataset (Figure 2).

(1) WSD cooldown sweeps for SGD, signSGD, and Adam (last-iterate full-batch
    training loss, peak rate tuned per point, 5 seeds).
(2) Noise-structure measurement along a reference SGD trajectory: the
    per-microbatch gradient variance V is regressed on ||grad f||^2 to estimate
    the additive intercept and multiplicative slope of the (sigma0, sigma1)
    noise model.

Pure NumPy; runs on CPU in a few minutes.

Output: results/mlp_results.json
"""
from __future__ import annotations

import json

import numpy as np

from common import out_path, wsd_schedule
from mlp import flatten, init_params, load_data, loss_grad, test_acc

Xtr, ytr, Xte, yte = load_data()
BATCH, T = 32, 4000

GRIDS = {
    "sgd":  [0.05, 0.1, 0.2, 0.4],
    "sign": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "adam": [3e-4, 1e-3, 3e-3, 1e-2],
}
CFS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEEDS = [0, 1, 2, 3, 4]


def train(opt, eta, cf, seed):
    """Train once; return (final full-batch training loss, test accuracy)."""
    params = init_params(seed)
    r = np.random.default_rng(2000 + 97 * seed)
    es = wsd_schedule(eta, cf, T)
    if opt == "adam":
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1c, b2c = 0.9, 0.999
    for t in range(T):
        idx = r.integers(0, len(Xtr), BATCH)
        _, g = loss_grad(params, Xtr[idx], ytr[idx])
        if opt == "sgd":
            for p, gi in zip(params, g):
                p -= es[t] * gi
        elif opt == "sign":
            for p, gi in zip(params, g):
                p -= es[t] * np.sign(gi)
        else:  # Adam
            for k, (p, gi) in enumerate(zip(params, g)):
                m[k] = b1c * m[k] + (1 - b1c) * gi
                v[k] = b2c * v[k] + (1 - b2c) * gi * gi
                mh = m[k] / (1 - b1c ** (t + 1))
                vh = v[k] / (1 - b2c ** (t + 1))
                p -= es[t] * mh / (np.sqrt(vh) + 1e-8)
    final_loss, _ = loss_grad(params, Xtr, ytr, want_grad=False)
    return final_loss, test_acc(params, Xte, yte)


def sweep():
    out = {}
    for opt in ["sgd", "sign", "adam"]:
        curve, spread, accs = [], [], []
        for cf in CFS:
            per_eta = []
            for e in GRIDS[opt]:
                res = [train(opt, e, cf, s) for s in SEEDS]
                per_eta.append(([r_[0] for r_ in res],
                                float(np.mean([r_[1] for r_ in res]))))
            li = int(np.argmin([np.mean(pe[0]) for pe in per_eta]))
            vals = per_eta[li][0]
            curve.append(float(np.mean(vals)))
            spread.append([float(min(vals)), float(max(vals))])
            accs.append(per_eta[li][1])
        out[opt] = dict(cf=CFS, loss=curve, spread=spread, acc=accs)
        print(f"{opt}: cf*={CFS[int(np.argmin(curve))]}  "
              f"loss(cf=0)={curve[0]:.3e}  min={min(curve):.3e}  "
              f"loss(0.95)={curve[-1]:.3e}  acc@best={accs[int(np.argmin(curve))]:.3f}",
              flush=True)
    return out


def measure_noise(T_ref=12800, eta=0.1, nmb=64):
    """Per-microbatch gradient variance V vs ||grad f||^2 along a reference run."""
    params = init_params(0)
    r = np.random.default_rng(3000)
    ckpts = [0, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    rows = []
    for t in range(T_ref + 1):
        if t in ckpts:
            _, gfull = loss_grad(params, Xtr, ytr)
            G = flatten(gfull); G2 = float(G @ G)
            devs = []
            for _ in range(nmb):
                idx = r.integers(0, len(Xtr), BATCH)
                _, gb = loss_grad(params, Xtr[idx], ytr[idx])
                dvec = flatten(gb) - G
                devs.append(float(dvec @ dvec))
            V = float(np.mean(devs))
            fl, _ = loss_grad(params, Xtr, ytr, want_grad=False)
            rows.append(dict(t=t, G2=G2, V=V, loss=fl))
            print(f"t={t:6d} loss={fl:.3e} ||G||^2={G2:.3e} V={V:.3e} V/G2={V/G2:.2f}",
                  flush=True)
        if t == T_ref:
            break
        idx = r.integers(0, len(Xtr), BATCH)
        _, g = loss_grad(params, Xtr[idx], ytr[idx])
        for p, gi in zip(params, g):
            p -= eta * gi
    # Global least-squares fit V = a + b * G2 (a = aggregate additive variance).
    G2s = np.array([r_["G2"] for r_ in rows]); Vs = np.array([r_["V"] for r_ in rows])
    A = np.vstack([np.ones_like(G2s), G2s]).T
    coef, *_ = np.linalg.lstsq(A, Vs, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    print(f"fit: V = {a:.3e} + {b:.3f} * ||G||^2 ; "
          f"rho at last ckpt = {a / max(b * G2s[-1], 1e-300):.3f}", flush=True)
    return dict(rows=rows, intercept=a, slope=b)


if __name__ == "__main__":
    out = {}
    print("== noise structure (reference SGD run) ==")
    out["noise"] = measure_noise()
    print("== WSD sweep ==")
    out["sweep"] = sweep()
    with open(out_path("mlp_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE -> results/mlp_results.json")
