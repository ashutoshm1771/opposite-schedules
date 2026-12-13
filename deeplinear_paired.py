"""WSD cooldown sweep on the deep linear network, paired design.

Reproduces Figure 1(c) and the deep-linear row of Table 3.

Model: y = W2 W1 x with W1, W2 in R^{10x10}, planted orthogonal teacher W*
(QR factor of a Gaussian matrix), population loss (1/2)||W2 W1 - W*||_F^2,
exact population gradients with coordinatewise multiplicative noise
g_hat = g + sigma1 |g| Z (sigma1 = 0.5, Z standard Gaussian, fresh every step),
initialization W1, W2 = I + 0.1 N(0,1), T = 4000 steps.

Paired design: run b (b = 0..31) has ONE teacher, ONE initialization and ONE
noise stream, shared by every configuration (optimizer, peak rate, cooldown
fraction). Differences between configurations of the same run are therefore
caused by the schedule alone.

Protocol (as for the quadratic): the peak rate is tuned per (optimizer, cf) on
a log-spaced grid (ten points per decade) using 32 tuning runs; the loss is then
re-evaluated at the selected rate on 32 independent evaluation runs (different
teachers, initializations, and noise), and the evaluation values are reported.
Paired cooldown gains are computed run by run on the evaluation runs.

Output: results/deeplinear_results.json
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool

import numpy as np
from scipy import stats

from common import out_path, rng_from, wsd_schedule

dn, T_D, NB = 10, 4000, 32
s1 = 0.5
CFS = [round(0.05 * k, 2) for k in range(20)]


def loggrid(lo_exp, hi_exp, per_decade=10):
    n = int(round((hi_exp - lo_exp) * per_decade)) + 1
    return [float(f"{v:.6g}") for v in np.logspace(lo_exp, hi_exp, n)]


GRIDS = {"sgd": loggrid(-3.0, 0.0), "sign": loggrid(-6.0, -1.0)}

_CACHE = {}


def setup(phase):
    """Teachers, initializations, and noise streams for the NB runs of a phase."""
    if phase not in _CACHE:
        Ws, W1s, W2s, Z = [], [], [], []
        for b in range(NB):
            r = rng_from("deep-setup", phase, b)
            Q, _ = np.linalg.qr(r.standard_normal((dn, dn)))
            Ws.append(Q)
            W1s.append(np.eye(dn) + 0.1 * r.standard_normal((dn, dn)))
            W2s.append(np.eye(dn) + 0.1 * r.standard_normal((dn, dn)))
            rz = rng_from("deep-noise", phase, b)
            Z.append(rz.standard_normal((T_D, 2, dn, dn)))
        _CACHE[phase] = (np.stack(Ws), np.stack(W1s), np.stack(W2s),
                         np.stack(Z, axis=1))          # Z: (T, NB, 2, dn, dn)
    return _CACHE[phase]


def run(opt, eta, cf, phase):
    """Per-run final population losses (length NB); inf entries if diverged."""
    Wstar, W1, W2, Z = setup(phase)
    W1 = W1.copy(); W2 = W2.copy()
    es = wsd_schedule(eta, cf, T_D)
    alive = np.ones(NB, bool)
    for t in range(T_D):
        E = W2 @ W1 - Wstar
        G2 = E @ np.transpose(W1, (0, 2, 1))
        G1 = np.transpose(W2, (0, 2, 1)) @ E
        G1h = G1 + s1 * np.abs(G1) * Z[t, :, 0]
        G2h = G2 + s1 * np.abs(G2) * Z[t, :, 1]
        if opt == "sgd":
            W1 = W1 - es[t] * G1h; W2 = W2 - es[t] * G2h
        else:  # signSGD
            W1 = W1 - es[t] * np.sign(G1h); W2 = W2 - es[t] * np.sign(G2h)
        bad = ~(np.isfinite(W1).all(axis=(1, 2)) & np.isfinite(W2).all(axis=(1, 2))
                & (np.abs(W1).max(axis=(1, 2)) < 1e8) & (np.abs(W2).max(axis=(1, 2)) < 1e8))
        if bad.any():
            alive &= ~bad
            W1[bad] = 0.0; W2[bad] = 0.0
            if not alive.any():
                break
    E = W2 @ W1 - Wstar
    L = 0.5 * np.sum(E * E, axis=(1, 2))
    L[~alive] = np.inf
    return L


def _task(args):
    opt, eta, cf, phase = args
    return args, run(opt, eta, cf, phase).tolist()


def sweep(pool, opt):
    grid = GRIDS[opt]
    jobs = [(opt, e, cf, "tune") for cf in CFS for e in grid]
    tune = {(a[1], a[2]): np.mean(v) for a, v in pool.map(_task, jobs, chunksize=2)}
    sel, edge = [], []
    for cf in CFS:
        row = [tune[(e, cf)] for e in grid]
        i = int(np.argmin(row))
        sel.append(grid[i]); edge.append(bool(i == 0 or i == len(grid) - 1))
    ev = [v for _, v in pool.map(_task, [(opt, e, cf, "eval") for e, cf in zip(sel, CFS)])]
    per_run = np.array(ev)                    # (n_cf, NB)
    curve = per_run.mean(axis=1)
    istar = int(np.argmin(curve))
    res = dict(cf=CFS, loss=curve.tolist(), per_run=per_run.tolist(), eta=sel,
               grid=grid, grid_edge=edge, cfstar=CFS[istar])
    if np.all(np.isfinite(per_run)) and np.all(per_run > 0):
        lg = np.log10(per_run[0] / per_run[istar])           # paired, per run
        tq = stats.t.ppf(0.975, NB - 1)
        half = tq * lg.std(ddof=1) / np.sqrt(NB)
        res["paired_log10_gain"] = dict(mean=float(lg.mean()), ci95_half=float(half),
                                        min=float(lg.min()), max=float(lg.max()))
        lg95 = np.log10(per_run[0] / per_run[-1])
        res["paired_log10_gain_cf095"] = dict(mean=float(lg95.mean()),
                                              ci95_half=float(tq * lg95.std(ddof=1) / np.sqrt(NB)))
    print(f"deep {opt}: cf*={CFS[istar]} cf0={curve[0]:.4e} min={curve.min():.4e} "
          f"cf95={curve[-1]:.4e} max_over_cf={curve.max():.4e} edge={any(edge)} "
          f"eta(cf0)={sel[0]} eta(cf*)={sel[istar]} "
          f"paired={res.get('paired_log10_gain')}", flush=True)
    return res


if __name__ == "__main__":
    nproc = max(1, min(12, (os.cpu_count() or 2) - 2))
    with Pool(nproc) as pool:
        out = {o: sweep(pool, o) for o in ["sgd", "sign"]}
    with open(out_path("deeplinear_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE -> results/deeplinear_results.json")
