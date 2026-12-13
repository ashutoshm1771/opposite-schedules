#!/usr/bin/env bash
# Reproduce every number, table, and figure in the paper from scratch.
#
#   bash run_all.sh
#
# All artifacts are written to results/. Everything runs on CPU; no GPU and no
# network access are required. The two sweep scripts run parallel worker processes.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"

echo "[1/9] Stationary verification (Numerical Verification section, Table 2)"
"$PY" verify_claims.py
echo "[2/9] Bounded-noise, intermediate-noise and averaging checks"
"$PY" verify_revisions.py
echo "[3/9] One-step SGD contraction check"
"$PY" sgd_one_step.py
echo "[4/9] WSD sweeps: anisotropic quadratic + quartic (Table 3, Fig. 1a-b)"
"$PY" wsd_sweeps.py
echo "[5/9] WSD sweep: deep linear network, paired design (Table 3, Fig. 1c)"
"$PY" deeplinear_paired.py
echo "[6/9] Real-data MLP: cooldown sweep + noise-structure measurement (Fig. 2)"
"$PY" mlp_realdata.py
echo "[7/9] Adam update-magnitude measurement"
"$PY" adam_step_norm.py
echo "[8/9] Render Figure 1"
"$PY" make_figure1.py
echo "[9/9] Render Figure 2"
"$PY" make_figure2.py

echo
echo "All done. JSON results and figure1.pdf / figure2.pdf are in results/."
