"""Verification suite for 'Same Loss, Same Noise, Opposite Schedules'.

Reproduces every quantitative claim in Sec. 10 (Numerical Verification)
plus the exact lattice constant c(p) of Remark 3. Defaults: lambda=1,
sigma1=0.5, Gaussian Z, unless noted.
"""
import json

import numpy as np
from scipy import stats

from common import out_path

OUT = {}

def sect(name):
    print("=" * 72); print(name); print("=" * 72)

# ----------------------------------------------------------------------
# 1. Exact lattice constant c(p) --- closed form, series, and Monte Carlo
# ----------------------------------------------------------------------
sect("1. signSGD floor constant c(p): closed form vs series vs Monte Carlo")

def c_exact(p, phi=None):
    """Stationary E[x^2]/eta^2 for the +-eta walk with inward prob p.
    phi=None -> average over offset phi ~ U[0,1)."""
    q = 1.0 - p
    b = q / (2 * p - 1.0)
    base = 1.0 / 3.0 if phi is None else (phi**2 + (1 - phi) ** 2) / 2.0
    return base + b + q / (2 * p - 1.0) ** 2

def c_series(p, phi_avg=True, K=4000):
    beta = (1 - p) / p
    k = np.arange(K)
    if phi_avg:
        terms = 2 * (k**2 + k + 1.0 / 3.0)
    return (1 - beta) / 2.0 * np.sum(beta**k * terms)

def c_mc(p, eta=0.1, T=400_000, N=400, burn=50_000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 1.5, N)          # continuous init -> phi ~ U[0,1)
    acc = 0.0; cnt = 0
    B = rng.random((T, N)) < p            # inward w.p. p
    for t in range(T):
        step = np.where(B[t], -eta, eta) * np.sign(x)
        x = x + step
        if t >= burn:
            acc += np.mean(x * x); cnt += 1
    return acc / cnt / eta**2

table_p = [0.60, 0.70, 0.80, 0.90, 0.95]
paper_exact = [12.33, 2.958, 1.222, 0.615, 0.451]   # Table 2, closed form
paper_sim = [12.33, 2.955, 1.219, 0.612, 0.448]     # Table 2, simulation
rows = []
for p, pe, ps in zip(table_p, paper_exact, paper_sim):
    ce, cs = c_exact(p), c_series(p)
    cm = c_mc(p)
    sig1 = 1.0 / stats.norm.ppf(p)
    rows.append((p, sig1, ce, cs, cm, pe, ps))
    print(f"p={p:.2f} sigma1={sig1:.3f}  closed={ce:.4f} series={cs:.4f} "
          f"MC={cm:.4f} | paper exact={pe} paper sim={ps}")
OUT["c_table"] = rows

# Gaussian sigma1 in {0.5, 1, 2}
print()
for s1 in [0.5, 1.0, 2.0]:
    p = stats.norm.cdf(1.0 / s1)
    print(f"sigma1={s1}: p={p:.5f}  c_exact={c_exact(p):.4f}  (paper: 0.38/0.90/3.24)")
OUT["c_sigma1"] = {s1: c_exact(stats.norm.cdf(1 / s1)) for s1 in [0.5, 1, 2]}

# drift-diffusion comparison
def c_dd(p):
    q = 1 - p
    return 8 * p**2 * q**2 / (2 * p - 1) ** 2
p_g = stats.norm.cdf(2.0)   # sigma1 = 0.5
print(f"\ndrift-diffusion at p=Phi(2)={p_g:.5f}: c_dd={c_dd(p_g):.6f}, "
      f"c_exact={c_exact(p_g):.4f}, ratio={c_exact(p_g)/c_dd(p_g):.1f}x  (paper: 88x)")
OUT["dd_ratio"] = c_exact(p_g) / c_dd(p_g)
for p in table_p:
    print(f"  p={p}: ratio exact/dd = {c_exact(p)/c_dd(p):.2f}")

# ----------------------------------------------------------------------
# 2. signSGD floor scaling in eta under Gaussian multiplicative noise
# ----------------------------------------------------------------------
sect("2. signSGD floor: exponent fit and constants (Gaussian Z)")

def signsgd_floor(sigma1, eta, T=300_000, N=300, burn=60_000, seed=2, dist="gauss"):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 1.5, N)
    acc = 0.0; cnt = 0
    for t in range(T):
        if dist == "gauss":
            Z = rng.standard_normal(N)
        elif dist == "cauchy":
            Z = rng.standard_cauchy(N)
        g = x * (1.0 + sigma1 * Z)          # lambda = 1, multiplicative
        x = x - eta * np.sign(g)
        if t >= burn:
            acc += np.mean(x * x); cnt += 1
    return acc / cnt

etas = np.array([0.02, 0.04, 0.08, 0.16])
for s1 in [0.5, 1.0, 2.0]:
    floors = np.array([signsgd_floor(s1, e) for e in etas])
    slope = np.polyfit(np.log(etas), np.log(floors), 1)[0]
    cs = floors / etas**2
    print(f"sigma1={s1}: exponent={slope:.3f}  c=E[x^2]/eta^2 = "
          + ", ".join(f"{c:.3f}" for c in cs)
          + f"  (exact {c_exact(stats.norm.cdf(1/s1)):.3f})")
    OUT[f"sign_floor_{s1}"] = dict(slope=float(slope), c=[float(c) for c in cs])

# ----------------------------------------------------------------------
# 3. SGD under pure multiplicative noise: recursion, argmin, geometric decay
# ----------------------------------------------------------------------
sect("3. SGD multiplicative: eta* and geometric decay (sigma1=0.5)")
lam, s1 = 1.0, 0.5
r = lambda e: (1 - e * lam) ** 2 + e**2 * s1**2 * lam**2
eta_star = 1 / (lam * (1 + s1**2))
print(f"eta* = {eta_star:.4f}, r(eta*) = {r(eta_star):.4f}   (paper: 0.800, 0.200)")

def sgd_mult_rate(eta, T=400, N=200_000, seed=3):
    rng = np.random.default_rng(seed)
    x = np.ones(N)  # x0 = 1
    m_emp = []
    for t in range(T):
        Z = rng.standard_normal(N)
        x = x * (1 - eta * lam * (1 + s1 * Z))
        m_emp.append(np.mean(x * x))
    m_emp = np.array(m_emp)
    # Average the per-step second-moment ratio over the steps taken before the
    # empirical second moment underflows to 0 (which would give a 0/0 ratio at
    # eta*, where trajectories decay to numerical zero with no floor).
    prev, cur = m_emp[:-1], m_emp[1:]
    mask = prev > 0
    ratios = cur[mask] / prev[mask]
    mean_ratio = float(np.mean(ratios)) if ratios.size else float("nan")
    return mean_ratio, float(m_emp[-1])

grid = np.round(np.arange(0.70, 0.92, 0.02), 3)
rates = []
for e in grid:
    emp, mf = sgd_mult_rate(e, T=60)
    rates.append(emp)
grid_arg = grid[int(np.argmin(rates))]
print(f"empirical argmin over grid {list(grid)}: {grid_arg}  "
      f"(theory 0.800; paper reported 0.804 on its grid)")
emp, mfinal = sgd_mult_rate(eta_star, T=400)
print(f"at eta*: empirical ratio={emp:.4f} (theory 0.200); m_400={mfinal:.3e} -> no floor")
OUT["sgd_mult"] = dict(eta_star=eta_star, r_star=r(eta_star),
                       emp_ratio=float(emp), argmin=float(grid_arg))

# ----------------------------------------------------------------------
# 4. Additive floor fixed point
# ----------------------------------------------------------------------
sect("4. Additive regime fixed point (sigma0=0.2, sigma1=0.5, eta=0.05)")
s0, e = 0.2, 0.05
a = (1 - e * lam) ** 2 + e**2 * s1**2 * lam**2
m_pred = e**2 * s0**2 / (1 - a)
def sgd_additive(eta, T=200_000, N=2000, burn=50_000, seed=4):
    rng = np.random.default_rng(seed)
    x = np.ones(N)
    acc = 0.0; cnt = 0
    for t in range(T):
        Z0 = rng.standard_normal(N); Z1 = rng.standard_normal(N)
        g = lam * x + s1 * np.abs(lam * x) * Z1 + s0 * Z0
        x = x - eta * g
        if t >= burn:
            acc += np.mean(x * x); cnt += 1
    return acc / cnt
m_sim = sgd_additive(e)
print(f"predicted m_inf={m_pred:.4e}  simulated={m_sim:.4e}  (paper: 1.032e-3 both)")
OUT["additive"] = dict(pred=float(m_pred), sim=float(m_sim))

# ----------------------------------------------------------------------
# 5. Distribution-free sign reliability at x = 1, 0.1, 0.01
# ----------------------------------------------------------------------
sect("5. Sign reliability flat in x (sigma1=0.5); Gaussian, t2, lognormal")
N = 2_000_000
rng = np.random.default_rng(5)
laws = {}
Zg = rng.standard_normal(N)
Zt = rng.standard_t(2, N) / np.sqrt(1.0)         # t2: no variance normalization possible; scale family raw
W = rng.standard_normal(N)
Zl = (np.exp(W) - np.exp(0.5)) / np.sqrt(np.exp(2) - np.exp(1))  # standardized lognormal
for name, Z in [("gauss", Zg), ("t2_raw", Zt), ("lognorm", Zl)]:
    ps = []
    for x in [1.0, 0.1, 0.01]:
        g = x * (1 + s1 * Z)
        ps.append(np.mean(np.sign(g) == np.sign(x)))
    laws[name] = ps
    print(f"{name:8s}: " + "/".join(f"{p:.3f}" for p in ps))
print("(paper: 0.977 gauss; 0.908 t2; 1.000 lognormal, x-independent)")
print(f"t2 theory: p = 1 - F_t2(-2) = {1 - stats.t.cdf(-2, 2):.4f}")
OUT["signrel"] = laws

# ----------------------------------------------------------------------
# 6. (L0,L1) local theorem: in-basin rate and out-of-basin divergence
#    This is the original check with Gaussian Z, which does not satisfy the
#    boundedness assumption of Proposition 4. The check reported in the paper
#    uses bounded noise and is in verify_revisions.py (section 1).
# ----------------------------------------------------------------------
sect("6. (L0,L1) quartic: lambda=1, c=1, sigma1=0.5")
cq = 1.0
def quartic_run(eta, x0, T=200, N=100_000, seed=6):
    rng = np.random.default_rng(seed)
    x = np.full(N, x0)
    ms = [np.mean(x * x)]
    for t in range(T):
        Z = rng.standard_normal(N)
        s = lam + cq * x * x
        x = x * (1 - eta * s * (1 + s1 * Z))
        m = np.mean(x * x)
        ms.append(m)
        if not np.isfinite(m) or m > 1e12:
            return ms, True
    return ms, False
ms, div = quartic_run(0.3, 0.3)
ms = np.array(ms)
late = ms[100:151]
rate_late = np.mean(late[1:] / late[:-1])
r_pred = (1 - 0.3 * lam) ** 2 + 0.3**2 * s1**2 * lam**2
print(f"in-basin (eta=0.3, x0=0.3): late per-step ratio={rate_late:.4f}, "
      f"predicted r(lambda,eta)={r_pred:.4f} (paper: 0.50 emp, 0.5125 pred)")
early = ms[:10]
print("early ratios (should be faster than late):",
      np.round(early[1:6] / early[:5], 3))
ms2, div2 = quartic_run(0.8, 1.5, T=100)
print(f"out-of-basin (eta=0.8, x0=1.5): diverged = {div2} (paper: diverges)")
OUT["l0l1"] = dict(rate_late=float(rate_late), pred=float(r_pred), diverged=bool(div2))

# ----------------------------------------------------------------------
# 7. Normalized SGD in d=20: scale-invariant alignment + floor exponent
# ----------------------------------------------------------------------
sect("7. Normalized SGD d=20, log-spaced spectrum 1..1e-3, sigma1=0.5")
d = 20
lams = np.logspace(0, -3, d)
def alignment_at_radius(Rad, N=2_000_000, seed=7):
    rng = np.random.default_rng(seed)
    x = Rad * np.ones(d) / np.sqrt(d)
    g = lams * x
    Z = rng.standard_normal((N, d))
    ghat = g * (1 + s1 * Z)
    cos_g = (ghat @ g) / (np.linalg.norm(ghat, axis=1) * np.linalg.norm(g))
    cos_x = (ghat @ x) / (np.linalg.norm(ghat, axis=1) * np.linalg.norm(x))
    return np.mean(cos_g), np.mean(cos_x)
for Rad in [1.0, 0.1, 0.01]:
    cg, cx = alignment_at_radius(Rad)
    print(f"radius {Rad}: E[cos(ghat,grad)]={cg:.4f}  E[cos(ghat,x)]={cx:.4f}")
en = (lams / np.sqrt(d)) ** 2
deff = en.sum() ** 2 / (en**2).sum()
print(f"d_eff (participation ratio of gradient energy) = {deff:.3f}; "
      f"(1+sigma1^2/d_eff)^-1/2 = {(1 + s1**2 / deff) ** -0.5:.4f}")

def normsgd_floor(eta, T=150_000, N=100, burn=30_000, seed=8):
    rng = np.random.default_rng(seed)
    x = np.ones((N, d)) / np.sqrt(d)
    acc = 0.0; cnt = 0
    for t in range(T):
        g = lams[None, :] * x
        Z = rng.standard_normal((N, d))
        ghat = g * (1 + s1 * Z)
        nrm = np.linalg.norm(ghat, axis=1, keepdims=True)
        x = x - eta * ghat / np.maximum(nrm, 1e-300)
        if t >= burn:
            acc += np.mean(np.sum(0.5 * lams * x * x, axis=1)); cnt += 1
    return acc / cnt
fls = np.array([normsgd_floor(e) for e in [0.02, 0.04, 0.08]])
sl = np.polyfit(np.log([0.02, 0.04, 0.08]), np.log(fls), 1)[0]
print(f"normalized-SGD floor exponent = {sl:.3f} (paper: 2.00)")
OUT["normsgd"] = dict(exponent=float(sl))

# ----------------------------------------------------------------------
# 8. Momentum: heavy-ball vs sign-with-momentum (eta=0.02)
# ----------------------------------------------------------------------
sect("8. Momentum, beta=0.9, eta=0.02, sigma1=0.5, multiplicative")
def heavyball(eta, beta=0.9, T=25_000, N=20_000, seed=9):
    rng = np.random.default_rng(seed)
    logx = np.zeros(N); sgn = np.ones(N)
    # run in linear space but renormalize to avoid underflow: track log-scale
    x = np.ones(N); m = np.zeros(N); scale = np.zeros(N)
    for t in range(T):
        Z = rng.standard_normal(N)
        g = lam * x * (1 + s1 * Z)
        m = beta * m + (1 - beta) * g
        x = x - eta * m
        # renormalize
        mag = np.abs(x)
        big = mag > 0
        f = np.where(mag > 1e-100, mag, 1.0)
        x, m, scale = x / f, m / f, scale + np.log(f)
    l2 = 2 * scale + np.log(x * x + 1e-300)
    mean_log10_x2 = np.mean(l2) / np.log(10)
    return mean_log10_x2
ml = heavyball(0.02)
print(f"heavy-ball: mean log10(x^2) after 25k steps = {ml:.1f} -> ~ 10^{ml:.0f}"
      f"  (paper: ~ -587, still descending, no floor)")
def signmom(eta, beta=0.9, T=200_000, N=200, burn=50_000, seed=10):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 1.5, N); m = np.zeros(N)
    acc = 0.0; cnt = 0
    for t in range(T):
        Z = rng.standard_normal(N)
        g = lam * x * (1 + s1 * Z)
        m = beta * m + (1 - beta) * g
        x = x - eta * np.sign(m)
        if t >= burn:
            acc += np.mean(0.5 * lam * x * x); cnt += 1
    return acc / cnt
fl = signmom(0.02)
print(f"sign-with-momentum floor E[f] = {fl:.2e}  (paper: 4.4e-4)")
OUT["momentum"] = dict(hb_log10=float(ml), signmom_floor=float(fl))

# ----------------------------------------------------------------------
# 9. AdamW floor scaling; epsilon crossover
# ----------------------------------------------------------------------
sect("9. AdamW on the quadratic, multiplicative noise, sigma1=0.5")
def adamw_floor(eta, eps, wd=0.0, b1=0.9, b2=0.999, T=200_000, N=200,
                burn=50_000, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 1.5, N)
    m = np.zeros(N); v = np.zeros(N)
    acc = 0.0; cnt = 0
    for t in range(1, T + 1):
        Z = rng.standard_normal(N)
        g = lam * x * (1 + s1 * Z)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1**t); vh = v / (1 - b2**t)
        x = x - eta * (mh / (np.sqrt(vh) + eps) + wd * x)
        if t > burn:
            acc += np.mean(0.5 * lam * x * x); cnt += 1
    return acc / cnt
etas_a = np.array([0.005, 0.01, 0.02, 0.04])
for eps, wd, tag in [(1e-12, 0.0, "eps=1e-12 wd=0"),
                     (1e-12, 0.01, "eps=1e-12 wd=0.01"),
                     (1e-4, 0.0, "eps=1e-4  wd=0")]:
    fls = np.array([adamw_floor(e, eps, wd) for e in etas_a])
    slp = np.polyfit(np.log(etas_a), np.log(fls), 1)[0]
    print(f"{tag}: floors = " + ", ".join(f"{f:.2e}" for f in fls)
          + f"  exponent = {slp:.2f}  (paper: 2.00 / 2.01 / 2.18)")
    OUT[f"adamw_{tag}"] = dict(floors=[float(f) for f in fls], slope=float(slp))

# ----------------------------------------------------------------------
# 10. Heavy tails: Cauchy signSGD; SGD with t_1.5 multiplicative noise
# ----------------------------------------------------------------------
sect("10. Heavy-tailed noise")
fls = np.array([signsgd_floor(0.5, e, dist="cauchy") for e in etas])
slp = np.polyfit(np.log(etas), np.log(fls), 1)[0]
p_c = 0.5 + np.arctan(1 / 0.5) / np.pi
print(f"signSGD, Cauchy Z, sigma1=0.5: exponent={slp:.2f} (paper: 2.00); "
      f"p={p_c:.4f}, c range " + ", ".join(f"{f/e**2:.3f}" for f, e in zip(fls, etas))
      + f" exact {c_exact(p_c):.3f}")
OUT["cauchy_sign"] = dict(slope=float(slp))

def sgd_t15(eta=0.8, T=300, N=200_000, seed=12):
    rng = np.random.default_rng(12)
    logx = np.zeros(N)
    for t in range(T):
        Z = rng.standard_t(1.5, N)
        logx += np.log(np.abs(1 - eta * (1 + s1 * Z)) + 1e-300)
    l10 = logx / np.log(10)
    med = np.median(l10)
    # mean second moment via log-sum-exp of 2*logx
    two = 2 * logx
    mx = np.max(two)
    mean_m = mx + np.log(np.mean(np.exp(two - mx)))
    return med, mean_m / np.log(10)
med, meanm = sgd_t15()
print(f"SGD, t_1.5, eta=0.8: median |x_300| ~ 10^{med:.0f} (paper ~1e-135); "
      f"mean x^2 ~ 10^{meanm:.0f} (paper ~1e-193)")
OUT["t15"] = dict(median_log10=float(med), mean_log10=float(meanm))

with open(out_path("verify_results.json"), "w") as f:
    json.dump(OUT, f, indent=1, default=float)
print("\nDONE -> results/verify_results.json")
