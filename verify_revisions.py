"""Checks added for the final version (scalar simulations only).

1. Proposition 4 under its own assumptions: bounded noise Z ~ U[-sqrt3, sqrt3]
   (sigma1 M = 0.866 <= 1). Checks basin invariance and the conditional
   contraction factor r(s(x_t), eta), averaged over chains; out-of-basin
   divergence with the same noise.
2. Remark 4 (intermediate noise exponents): signSGD and SGD under
   g_hat = lam x + sigma |lam x|^alpha Z with Z ~ U[-sqrt3, sqrt3], compared
   with the lower bound (eta sigma / (4 kappa lam^(1-alpha)))^(2/(2-alpha)) for
   signSGD and the upper bound (eta sigma^2 lam^(2 alpha - 1) / (2 - eta lam))^(1/(1-alpha))
   for SGD; fitted exponents.
3. Iterate averaging for scalar signSGD at constant eta: time average of x_t
   versus the invariant mean (2 phi - 1) eta / 2, and the loss of the averaged
   iterate versus lam eta^2 / 24 (offset phi uniform).
4. Exact check of the shared-rate example of Section 5 (d = 2, T = 3).

Output: results/revision_checks.json
"""
from __future__ import annotations

import json

import numpy as np
from scipy import optimize, stats

from common import out_path, rng_from

OUT = {}
SQ3 = np.sqrt(3.0)


def unif(rng, shape):
    """Standardized uniform noise on [-sqrt3, sqrt3] (mean 0, variance 1)."""
    return rng.uniform(-SQ3, SQ3, shape)


# ---------------------------------------------------------------- 1. Prop. 4
print("== 1. Proposition 4 with bounded noise ==")
lam, c, s1, eta, x0 = 1.0, 1.0, 0.5, 0.3, 0.3
rho = x0
s_rho = lam + c * rho**2
cond = min(2 / (s_rho * (1 + s1 * SQ3)), 1 / (s_rho * (1 + s1**2)))
print(f"sigma1*M = {s1 * SQ3:.4f}; step-size bound = {cond:.4f}; eta = {eta}")
r_fn = lambda s, e: 1 - 2 * e * s + e**2 * s**2 * (1 + s1**2)
N, T = 100_000, 200
rng = rng_from("prop4-bounded")
x = np.full(N, x0)
max_abs, factors, m = np.abs(x).max(), [], []
monotone = True
for t in range(T):
    s = lam + c * x * x
    factors.append(float(np.mean(r_fn(s, eta))))
    m.append(float(np.mean(x * x)))
    g = s * x
    ghat = g + s1 * np.abs(g) * unif(rng, N)
    xn = x - eta * ghat
    monotone &= bool(np.all(np.abs(xn) <= np.abs(x) + 1e-300))
    x = xn
    max_abs = max(max_abs, float(np.abs(x).max()))
r_lam = r_fn(lam, eta)
factors = np.array(factors)
first_within = {tol: int(np.argmax(factors >= r_lam - tol)) for tol in [1e-2, 1e-3, 1e-4]}
print(f"factor at t=0: {factors[0]:.5f}; r(lam,eta) = {r_lam:.5f}")
print(f"first step with factor >= r(lam,eta) - tol: {first_within}")
print(f"factor at t=40: {factors[40]:.5f}; t=100: {factors[100]:.5f}")
print(f"basin invariant: max |x_t| = {max_abs:.6f} (rho = {rho}); |x| nonincreasing: {monotone}")
# out of basin, same bounded noise
rng = rng_from("prop4-bounded-out")
xo = np.full(10_000, 1.5)
div_step = None
for t in range(200):
    g = xo + xo**3
    with np.errstate(over="ignore", invalid="ignore"):
        xo = xo - 0.8 * (g + s1 * np.abs(g) * unif(rng, xo.size))
    if div_step is None and (np.mean(~np.isfinite(xo) | (np.abs(xo) > 1e6)) == 1.0):
        div_step = t + 1
frac_div = float(np.mean(~np.isfinite(xo) | (np.abs(xo) > 1e6)))
print(f"out of basin (eta=0.8, x0=1.5): fraction diverged = {frac_div}, all diverged by step {div_step}")
OUT["prop4_bounded"] = dict(factor0=float(factors[0]), r_lam=float(r_lam),
                            first_within=first_within, factor40=float(factors[40]),
                            max_abs=max_abs, monotone=monotone,
                            out_frac_diverged=frac_div, out_all_div_step=div_step,
                            step_bound=cond)

# ----------------------------------------------------------- 2. Remark 4
print("== 2. Remark 4: intermediate noise exponent ==")
kappa = 1 / (2 * SQ3)          # density bound of U[-sqrt3, sqrt3]
sig = 0.5


def floor_sim(opt, alpha, e, T=200_000, burn=40_000, Nc=400, key=0):
    rng = rng_from("rem4", opt, alpha, e, key)
    x = rng.uniform(0.5, 1.5, Nc) * (0.2 if opt == "sgd" else 1.0)
    acc, cnt = 0.0, 0
    for t in range(T):
        g = lam * x
        ghat = g + sig * np.abs(g) ** alpha * unif(rng, Nc)
        x = x - e * (ghat if opt == "sgd" else np.sign(ghat))
        if t >= burn:
            acc += np.mean(x * x); cnt += 1
    return acc / cnt


rem4 = {}
for alpha in [0.5, 0.56]:
    etas = np.array([0.005, 0.01, 0.02, 0.04])
    sg = np.array([floor_sim("sign", alpha, e) for e in etas])
    lb = (etas * sig / (4 * kappa * lam ** (1 - alpha))) ** (2 / (2 - alpha))
    sl_sign = np.polyfit(np.log(etas), np.log(sg), 1)[0]
    etas_s = np.array([0.05, 0.1, 0.2, 0.4])
    sd = np.array([floor_sim("sgd", alpha, e) for e in etas_s])
    ub = (etas_s * sig**2 * lam ** (2 * alpha - 1) / (2 - etas_s * lam)) ** (1 / (1 - alpha))
    sl_sgd = np.polyfit(np.log(etas_s), np.log(sd), 1)[0]
    print(f"alpha={alpha}: signSGD E x^2 = {np.array2string(sg, precision=3)}; "
          f"lower bound = {np.array2string(lb, precision=3)}; ratio >= 1: {bool(np.all(sg >= lb))}; "
          f"fitted exponent {sl_sign:.3f} (2/(2-alpha) = {2 / (2 - alpha):.3f})")
    print(f"           SGD     E x^2 = {np.array2string(sd, precision=3)}; "
          f"upper bound = {np.array2string(ub, precision=3)}; below: {bool(np.all(sd <= ub))}; "
          f"fitted exponent {sl_sgd:.3f} (1/(1-alpha) = {1 / (1 - alpha):.3f})")
    rem4[str(alpha)] = dict(sign=sg.tolist(), sign_lb=lb.tolist(), sign_exp=float(sl_sign),
                            sgd=sd.tolist(), sgd_ub=ub.tolist(), sgd_exp=float(sl_sgd))
OUT["remark4"] = rem4

# ---------------------------------------------------------- 3. averaging
print("== 3. Iterate averaging for scalar signSGD ==")
p = stats.norm.cdf(1 / s1)
q = 1 - p
cbar = 1 / 3 + q / (2 * p - 1) + q / (2 * p - 1) ** 2
e = 0.1
Nc, T, burn = 2000, 200_000, 20_000
rng = rng_from("averaging")
xin = rng.uniform(0.5, 1.5, Nc)
phi = np.mod(xin / e, 1.0)
x = xin.copy()
sx = np.zeros(Nc); last = 0.0; cnt = 0
for t in range(T):
    g = lam * x
    ghat = g + s1 * np.abs(g) * rng.standard_normal(Nc)
    x = x - e * np.sign(ghat)
    if t >= burn:
        sx += x; last += np.mean(0.5 * lam * x * x); cnt += 1
xbar = sx / cnt
pred = (2 * phi - 1) * e / 2
err = np.abs(xbar - pred)
loss_avg = float(np.mean(0.5 * lam * xbar**2))
print(f"max |xbar - (2phi-1)eta/2| = {err.max():.2e} (eta = {e}); median {np.median(err):.2e}")
print(f"averaged-iterate loss {loss_avg:.4e} vs lam eta^2/24 = {lam * e**2 / 24:.4e}")
print(f"last-iterate time-averaged loss {last / cnt:.4e} vs (lam/2) cbar eta^2 = {0.5 * lam * cbar * e**2:.4e}")
OUT["averaging"] = dict(max_err=float(err.max()), loss_avg=loss_avg, pred_avg=lam * e**2 / 24,
                        loss_last=float(last / cnt), pred_last=0.5 * lam * cbar * e**2)

# ---------------------------------------------- 4. shared-rate example
print("== 4. Shared-rate example (d = 2, T = 3) ==")
lam2, s1e = np.array([1.0, 2.0]), 0.01


def loss3(etas):
    mm = np.ones(2)
    for et in etas:
        mm = ((1 - et * lam2) ** 2 + et**2 * s1e**2 * lam2**2) * mm
    return 0.5 * np.sum(lam2 * mm)


rr = optimize.minimize_scalar(lambda et: loss3([et] * 3), bounds=(0, 1.5), method="bounded",
                              options={"xatol": 1e-12})
print(f"best constant rate {rr.x:.6f}: loss {rr.fun:.9f}; schedule (0.999, 0.4995, 0): "
      f"loss {loss3([0.999, 0.4995, 0.0]):.9f}")
OUT["shared_rate_example"] = dict(best_const_eta=float(rr.x), best_const_loss=float(rr.fun),
                                  sched_loss=float(loss3([0.999, 0.4995, 0.0])))

with open(out_path("revision_checks.json"), "w") as f:
    json.dump(OUT, f, indent=1)
print("DONE -> results/revision_checks.json")
