# Code for "Same Loss, Same Noise, Opposite Schedules: Noise Structure and Optimizer Normalization Jointly Determine Whether Learning-Rate Cooldown Helps"

Code and technical appendix for the paper of this title in the *Proceedings of
the AAAI Conference on Artificial Intelligence* (AAAI-27).

- **Technical appendix:** [`technical_appendix.pdf`](technical_appendix.pdf), with
  full proofs, the drift-diffusion comparison, and complete configurations for all
  experiments.
- **Code:** self-contained simulation code that reproduces **every number, table,
  and figure** in the paper and its technical appendix. Pure NumPy/SciPy/Matplotlib,
  with scikit-learn used only for the bundled `digits` dataset. No GPU, no network
  access, no external data.

## Requirements

- Python 3.10 or newer
- `numpy`, `scipy`, `scikit-learn`, `matplotlib`

```bash
pip install -r requirements.txt
```

Tested with Python 3.14.3 and `numpy` 2.4.3, `scipy` 1.17.1, `scikit-learn`
1.8.0, `matplotlib` 3.10.8.

## Quick start

Reproduce everything with one command:

```bash
bash run_all.sh
```

All artifacts (JSON results and `figure1.pdf`, `figure2.pdf`) are written to
`results/`. Everything runs on CPU, with no GPU or network access. The sweep
scripts `wsd_sweeps.py` and `deeplinear_paired.py` parallelize over CPU cores and
dominate the runtime (`wsd_sweeps.py` used about 73 CPU-minutes, or 7 minutes of
wall time with 16 worker processes). The scripts are
independent and may also be run individually, e.g. `python3 verify_claims.py`;
run the two `make_figure*.py` scripts after their data-producing scripts.

## Reproducibility

All randomness flows through NumPy's `Generator` API seeded deterministically by
`common.seed_from(...)`, which does **not** depend on `PYTHONHASHSEED`. Rerunning
any script reproduces its numbers bit for bit on any machine. The only quantities
that can vary in their last one or two significant digits are the real-data (MLP)
test accuracies, which depend on the BLAS/library build.

## What each script reproduces

| Script | Reproduces | Output |
|---|---|---|
| `verify_claims.py` | Stationary checks of the Numerical Verification section: closed-form `c(p)` vs Monte Carlo (Table 2), floor exponents, sign reliability, additive fixed point, `d=20` alignments, momentum, AdamW, heavy tails | `results/verify_results.json` |
| `verify_revisions.py` | Proposition 4 with bounded noise, the bounds of Remark 3 (intermediate noise), iterate averaging for signSGD, and the shared-rate example of Section 3 | `results/revision_checks.json` |
| `sgd_one_step.py` | One-step check of the SGD contraction factor `r(eta)` (Proposition 1) | `results/sgd_one_step_results.json` |
| `wsd_sweeps.py` | WSD sweeps on the anisotropic quadratic (multiplicative and mixed noise) and on the `(L0,L1)` quartic (Table 3, Fig. 1a-b) | `results/wsd_results.json` |
| `deeplinear_paired.py` | WSD sweep on the deep linear network, paired design (Table 3, Fig. 1c) | `results/deeplinear_results.json` |
| `mlp_realdata.py` | Real-data check (Fig. 2): MLP on digits, WSD sweep for SGD/signSGD/Adam, and the per-microbatch noise measurement | `results/mlp_results.json` |
| `adam_step_norm.py` | Adam update magnitude along constant-rate runs at `eta = 1e-3` and `3e-3` | `results/adam_step_norm_results.json` |
| `make_figure1.py` | Figure 1 (reads `wsd_results.json` and `deeplinear_results.json`) | `results/figure1.pdf` |
| `make_figure2.py` | Figure 2 (reads `mlp_results.json`) | `results/figure2.pdf` |

## Sweep protocol

- **SGD on the quadratic is computed exactly.** On the separable quadratic each
  coordinate's second moment obeys a closed recursion (Propositions 1 and 3), so
  `E f(x_T)` is evaluated without Monte Carlo error and the peak rate is
  optimized on a fine log grid (about 450 points per decade) followed by a
  bounded scalar refinement. Monte Carlo is avoided here because, near the
  stability limit, the sample mean of `x^2` under multiplicative noise is
  dominated by rare trajectories and is biased low.
- **All other sweeps tune, select, then re-evaluate.** The mean last-iterate
  loss is estimated at every rate of a log grid with ten points per decade, the
  best rate is selected, and the loss at that rate is re-estimated on an
  independent, larger set of runs with fresh seeds; the re-evaluated value is
  reported. Quadratic: 2048 tuning and 8192 evaluation chains. Quartic: 3 x 4000
  and 3 x 16000 chains. Deep linear network: 32 tuning and 32 evaluation runs.
  Every script records whether a selected rate lies at a grid edge; none does.
- **Deep linear network: paired design.** Each run fixes one teacher, one
  initialization and one noise stream, shared by every configuration, so
  differences between configurations of the same run come from the schedule
  alone. Paired cooldown gains are reported with 95% t-intervals.
- **Real data.** `mlp_realdata.py` uses coarse rate grids (four or five rates)
  and does not record the selected rates; its magnitudes are indicative.

## Repository layout

```
.
├── README.md              This file
├── technical_appendix.pdf Full proofs and configurations
├── requirements.txt       Python dependencies
├── LICENSE                MIT
├── run_all.sh             One-command full reproduction
├── common.py              Deterministic seeding, WSD schedule, output paths
├── mlp.py                 Shared two-layer MLP (model, data, loss/grad)
├── verify_claims.py       Stationary verification suite
├── verify_revisions.py    Bounded-noise, intermediate-noise, averaging checks
├── sgd_one_step.py        One-step SGD contraction check
├── wsd_sweeps.py          Quadratic + quartic WSD sweeps
├── deeplinear_paired.py   Deep linear WSD sweep (paired design)
├── mlp_realdata.py        Real-data sweep + noise measurement
├── adam_step_norm.py      Adam update-magnitude measurement
├── make_figure1.py        Renders Figure 1
├── make_figure2.py        Renders Figure 2
└── results/               Generated JSON results and figures (created on run)
```

## Notes

- Where the normalized methods' losses flatten into a plateau at large cooldown
  fractions, the exact argmin is not sharply determined; read Table 3 for the
  contrast between `cf* = 0` and a plateau at large `cf`.
- The quartic and quadratic signSGD runs use continuous initialization on
  purpose: an `x0` that is an integer multiple of the step size would place the
  absorbing point `0` on the lattice and give a spuriously low floor.
- Section 6 of `verify_claims.py` is the original `(L0,L1)` check with Gaussian
  noise, which lies outside the boundedness assumption of Proposition 4; the
  bounded-noise check reported in the paper is section 1 of
  `verify_revisions.py`.

## License

MIT (see `LICENSE`).
