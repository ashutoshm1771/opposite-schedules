"""One-step check of the SGD second-moment contraction factor (Proposition 1).

For one coordinate with lam = 1, sigma1 = 0.5 and Gaussian Z, the one-step
ratio E[x_{t+1}^2] / x_t^2 equals E[(1 - eta (1 + sigma1 Z))^2], which should
match r(eta) = (1 - eta)^2 + eta^2 sigma1^2. A single-step check is unbiased,
unlike long-horizon ratios, whose sample means are heavy tailed.

Output: results/sgd_one_step_results.json
"""
from __future__ import annotations

import json

import numpy as np

from common import out_path

s1 = 0.5

if __name__ == "__main__":
    r = lambda e: (1 - e) ** 2 + s1**2 * e**2
    rng = np.random.default_rng(42)
    rows, devs = [], []
    for e in [0.70, 0.75, 0.80, 0.85, 0.90]:
        Z = rng.standard_normal(20_000_000)
        emp = float(np.mean((1 - e * (1 + s1 * Z)) ** 2))
        devs.append(abs(emp - r(e)))
        rows.append(dict(eta=e, empirical=emp, theory=r(e)))
        print(f"eta={e}: one-step ratio={emp:.5f}  theory={r(e):.5f}")
    print("max abs deviation:", f"{max(devs):.5f}")
    with open(out_path("sgd_one_step_results.json"), "w") as f:
        json.dump(dict(rows=rows, max_dev=float(max(devs))), f, indent=1)
    print("DONE -> results/sgd_one_step_results.json")
