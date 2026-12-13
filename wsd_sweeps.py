"""WSD cooldown sweeps on the anisotropic quadratic and the (L0, L1) quartic.

Reproduces the data behind Figure 1(a)-(b) and the quadratic and quartic rows
of Table 3 of the paper.

SGD on the quadratic is evaluated EXACTLY: on the separable quadratic the
second moment of every coordinate obeys the closed recursion of Prop. 1
(multiplicative noise) or Prop. 3 (mixed noise), so E f(x_T) is computed
without Monte Carlo error, and the peak rate is optimized on a fine grid
(about 450 points per decade) followed by a bounded scalar refinement.
(Monte Carlo is avoided for SGD because under multiplicative noise near the
stability limit the sample mean of x^2 is dominated by rare trajectories and
is biased low.)

signSGD, normalized SGD, and the quartic are simulated (bounded steps, so the
sample mean is well behaved). Protocol, identical for every configuration:
  1. Tuning: the mean last-iterate loss is estimated at every peak rate of a
     log-spaced grid (ten points per decade) on one set of chains (quadratic:
     2048 chains; quartic: 3 x 4000 chains).
  2. Selection: the peak rate with the lowest tuning loss is selected.
  3. Re-evaluation: the loss is re-estimated at the selected rate on an
     independent, larger set of chains with fresh seeds (quadratic: 8192
     chains; quartic: 3 x 16000 chains). This value is reported, so the
     reported curve carries no selection bias from step 2.
The grids are wide enough that the selected rate is interior for every
configuration; the script checks this and records any grid-edge selection.

Output: results/wsd_results.json
"""
from __future__ import annotations

import json
import os
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize_scalar

from common import out_path, rng_from, wsd_schedule

d = 20
lams = np.logspace(0, -3, d)                 # log-spaced spectrum, 1 .. 1e-3
s1 = 0.5
T_Q = 2000
N_Q = {"tune": 2048, "eval": 8192}   # chains per configuration
CFS = [round(0.05 * k, 2) for k in range(20)]  # 0, 0.05, ..., 0.95


def loggrid(lo_exp, hi_exp, per_decade=10):
    """Log-spaced grid 10**lo_exp .. 10**hi_exp with `per_decade` points/decade."""
    n = int(round((hi_exp - lo_exp) * per_decade)) + 1
    return [float(f"{v:.6g}") for v in np.logspace(lo_exp, hi_exp, n)]


QUAD_GRIDS = {
    "sign": loggrid(-5.0, 0.0),    # 1e-5 .. 1
    "norm": loggrid(-5.0, 0.0),
}


def run_quadratic(opt, sigma0, eta, cf, phase, N=None, T=T_Q):
    """Mean last-iterate loss for one (optimizer, sigma0, eta, cf) configuration.

    Noise model of Eq. (1): fresh, independent draws at every step, with the
    additive component Z0 independent of (hence uncorrelated with) Z.
    """
    if N is None:
        N = N_Q[phase]
    rng = rng_from("quad", phase, opt, sigma0, eta, cf)
    x = np.tile(np.ones(d) / np.sqrt(d), (N, 1))
    es = wsd_schedule(eta, cf, T)
    for t in range(T):
        g = lams[None, :] * x
        Z = rng.standard_normal((N, d))
        ghat = g + s1 * np.abs(g) * Z
        if sigma0 > 0:
            ghat = ghat + sigma0 * rng.standard_normal((N, d))
        if opt == "sgd":
            x = x - es[t] * ghat
        elif opt == "sign":
            x = x - es[t] * np.sign(ghat)
        else:  # normalized SGD
            n = np.linalg.norm(ghat, axis=1, keepdims=True)
            x = x - es[t] * ghat / np.maximum(n, 1e-300)
        np.clip(x, -1e30, 1e30, out=x)
    losses = 0.5 * np.sum(lams * x * x, axis=1)
    m = float(np.mean(losses))
    return m if np.isfinite(m) else float("inf")


def exact_sgd_loss(eta, cf, sigma0, T=T_Q):
    """Exact E f(x_T) for SGD on the separable quadratic (Props. 1 and 3).

    Per coordinate, m_{t+1} = r_i(eta_t) m_t + eta_t^2 sigma0^2 with
    r_i(eta) = (1 - eta lam_i)^2 + eta^2 sigma1^2 lam_i^2 and m_0 = 1/d.
    Computed in log space when sigma0 = 0 so that no overflow can occur.
    """
    es = wsd_schedule(eta, cf, T)
    m0 = np.full(d, 1.0 / d)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if sigma0 == 0.0:
            R = (1 - np.outer(es, lams)) ** 2 + np.outer(es, lams) ** 2 * s1**2
            logterms = np.log(lams / 2) + np.log(m0) + np.sum(np.log(R), axis=0)
            mx = logterms.max()
            val = float(np.exp(mx) * np.sum(np.exp(logterms - mx)))
        else:
            m = m0.copy()
            for e in es:
                m = ((1 - e * lams) ** 2 + e**2 * s1**2 * lams**2) * m + e**2 * sigma0**2
            val = float(np.sum(lams / 2 * m))
    return val if np.isfinite(val) else float("inf")


SGD_EXACT_GRID = np.logspace(-3.0, 1.3, 1935)   # ~450 points per decade


def sweep_sgd_exact(sigma0):
    """Exact SGD curve: per cf, optimize the peak rate (grid + refinement)."""
    sel, loss = [], []
    for cf in CFS:
        vals = np.array([exact_sgd_loss(e, cf, sigma0) for e in SGD_EXACT_GRID])
        i = int(np.argmin(vals))
        assert 0 < i < len(SGD_EXACT_GRID) - 1, "exact SGD optimum at grid edge"
        lo, hi = np.log(SGD_EXACT_GRID[i - 1]), np.log(SGD_EXACT_GRID[i + 1])
        r = minimize_scalar(lambda u: exact_sgd_loss(np.exp(u), cf, sigma0),
                            bounds=(lo, hi), method="bounded",
                            options={"xatol": 1e-10})
        best_eta, best = (float(np.exp(r.x)), float(r.fun)) if r.fun <= vals[i] \
            else (float(SGD_EXACT_GRID[i]), float(vals[i]))
        sel.append(best_eta); loss.append(best)
    L = np.array(loss)
    cstar = CFS[int(np.argmin(L))]
    print(f"quad s0={sigma0} sgd (exact): cf*={cstar} cf0={L[0]:.5e} "
          f"min={L.min():.5e} cf95={L[-1]:.5e} gain={L[0] / L.min():.5g} "
          f"eta(cf0)={sel[0]:.5g} eta(cf*)={sel[int(np.argmin(L))]:.5g}", flush=True)
    return dict(cf=CFS, loss=loss, eta=sel, cfstar=cstar, method="exact")


S1Q = 0.5
QUARTIC_GRIDS = {"sgd": loggrid(-1.5, -0.1), "sign": loggrid(-5.0, -0.5)}
QUARTIC_SEEDS = (0, 1, 2)
N_QUARTIC = {"tune": 4000, "eval": 16000}  # chains per seed


def run_quartic(opt, eta, cf, phase, T=2000, N=None):
    """Mean last-iterate loss on f(x) = x^2/2 + x^4/4 (3 seeds x N chains).

    Continuous initialization x0 ~ U(0.25, 0.35); multiplicative noise of
    Eq. (1), g_hat = f'(x) + sigma1 |f'(x)| Z.
    """
    if N is None:
        N = N_QUARTIC[phase]
    vals = []
    for s in QUARTIC_SEEDS:
        rng = rng_from("quartic", phase, opt, eta, cf, s)
        x = rng.uniform(0.25, 0.35, N)
        es = wsd_schedule(eta, cf, T)
        for t in range(T):
            Z = rng.standard_normal(N)
            g = x + x**3
            ghat = g + S1Q * np.abs(g) * Z
            x = x - es[t] * ghat if opt == "sgd" else x - es[t] * np.sign(ghat)
            x = np.clip(x, -1e6, 1e6)
        vals.append(np.mean(0.5 * x * x + 0.25 * x**4))
    m = float(np.mean(vals))
    return m if np.isfinite(m) else float("inf")


def _task(args):
    kind, opt, sigma0, eta, cf, phase = args
    if kind == "quad":
        return args, run_quadratic(opt, sigma0, eta, cf, phase)
    return args, run_quartic(opt, eta, cf, phase)


def sweep(pool, kind, opt, sigma0, grid):
    tune_jobs = [(kind, opt, sigma0, e, cf, "tune") for cf in CFS for e in grid]
    tune = {(a[3], a[4]): v for a, v in pool.map(_task, tune_jobs, chunksize=1)}
    sel, edge = [], []
    for cf in CFS:
        row = [tune[(e, cf)] for e in grid]
        i = int(np.argmin(row))
        sel.append(grid[i])
        edge.append(bool((i == 0 or i == len(grid) - 1) and np.isfinite(row[i])))
    eval_jobs = [(kind, opt, sigma0, e, cf, "eval") for e, cf in zip(sel, CFS)]
    ev = [v for _, v in pool.map(_task, eval_jobs, chunksize=1)]
    tune_best = [tune[(e, cf)] for e, cf in zip(sel, CFS)]
    res = dict(cf=CFS, loss=ev, tune_loss=tune_best, eta=sel, grid=grid,
               grid_edge=edge,
               tune_matrix=[[tune[(e, cf)] for e in grid] for cf in CFS])
    L = np.array(ev)
    finite_pos = np.isfinite(L) & (L > 0)
    cstar = CFS[int(np.argmin(L))]
    print(f"{kind} s0={sigma0} {opt}: cf*={cstar} cf0={L[0]:.4e} "
          f"min={L.min():.4e} cf95={L[-1]:.4e} "
          f"gain={L[0] / L.min() if L.min() > 0 else float('nan'):.4g} "
          f"edge={any(edge)} eta(cf0)={sel[0]} eta(cf*)={sel[int(np.argmin(L))]}",
          flush=True)
    res["cfstar"] = cstar
    res["all_finite_positive"] = bool(finite_pos.all())
    res["method"] = "monte_carlo"
    return res


if __name__ == "__main__":
    out = {}
    nproc = max(1, (os.cpu_count() or 2) - 2)
    with Pool(nproc) as pool:
        for tag, s0 in [("quad_mult", 0.0), ("quad_mixed", 0.2)]:
            out[tag] = {"sgd": sweep_sgd_exact(s0)}
            for o in ["sign", "norm"]:
                out[tag][o] = sweep(pool, "quad", o, s0, QUAD_GRIDS[o])
        out["quartic"] = {o: sweep(pool, "quartic", o, 0.0, QUARTIC_GRIDS[o])
                          for o in ["sgd", "sign"]}
    with open(out_path("wsd_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("DONE -> results/wsd_results.json")
