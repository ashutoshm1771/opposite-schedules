"""Figure 2: real-data check (MLP on digits): cooldown sweep + noise scaling.

Reads results/mlp_results.json and writes results/figure2.pdf.
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import out_path

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
})

D = json.load(open(out_path("mlp_results.json")))
sw, nz = D["sweep"], D["noise"]

C = {"sgd": "#0173B2", "sign": "#DE8F05", "adam": "#CC78BC"}
MK = {"sgd": "o", "sign": "s", "adam": "D"}
LS = {"sgd": "-", "sign": "--", "adam": ":"}
NAME = {"sgd": "SGD", "sign": "signSGD", "adam": "Adam"}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 3.75))

ax1.axhline(1.0, color="#aaaaaa", lw=0.7, ls="-", zorder=1)
for o in ["sgd", "sign", "adam"]:
    cf = np.array(sw[o]["cf"]); ls = np.array(sw[o]["loss"])
    sp = np.array(sw[o]["spread"])
    base = ls[0]
    ax1.fill_between(cf, sp[:, 0] / base, sp[:, 1] / base, color=C[o],
                     alpha=0.15, lw=0)
    ax1.plot(cf, ls / base, ls=LS[o], marker=MK[o], color=C[o], lw=1.1, ms=2.8,
             markeredgewidth=0, label=NAME[o], clip_on=False, zorder=3)
ax1.set_xlabel("cooldown fraction  cf", labelpad=1.5)
ax1.set_ylabel("final training loss\nrelative to cf $=$ 0", labelpad=2)
ax1.set_title("(a) WSD sweep, MLP on digits", fontsize=9, pad=3)
ax1.set_xlim(-0.02, 0.97)
ax1.set_ylim(0.3, 4.4)
ax1.set_xticks([0, 0.25, 0.5, 0.75, 0.95])
ax1.grid(axis="y", color="#dddddd", lw=0.5, zorder=0)
ax1.tick_params(length=2.5, pad=2)
ax1.annotate("cooldown hurts", xy=(0.03, 3.85), fontsize=9, color="#555555")
ax1.annotate("cooldown helps", xy=(0.03, 0.40), fontsize=9, color="#555555")
ax1.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62),
           handlelength=1.8, labelspacing=0.25)
for s in ["top", "right"]:
    ax1.spines[s].set_visible(False)

rows = nz["rows"]
G2 = np.array([r["G2"] for r in rows]); V = np.array([r["V"] for r in rows])
slope, intercept = np.polyfit(np.log(G2), np.log(V), 1)
xs = np.array([G2.min() / 2, G2.max() * 2])
ax2.plot(xs, np.exp(intercept) * xs**slope, ls="--", color="#888888", lw=0.9,
         label=f"fit: slope {slope:.2f}", zorder=2)
ax2.plot(xs, V[0] * (xs / G2[0]) ** 1.0, ls=":", color="#bbbbbb", lw=0.9,
         label=r"slope 1 ($\propto\|\nabla f\|^2$)", zorder=1)
ax2.plot(G2, V, color="#0173B2", lw=0.8, alpha=0.5, zorder=3)
ax2.scatter(G2, V, s=11, color="#0173B2", zorder=4, edgecolors="none")
ax2.annotate("start", xy=(G2[0], V[0]), xytext=(-24, -10),
             textcoords="offset points", fontsize=9, color="#333333")
ax2.annotate("end", xy=(G2[-1], V[-1]), xytext=(4, 2),
             textcoords="offset points", fontsize=9, color="#333333")
ax2.set_xscale("log"); ax2.set_yscale("log")
ax2.set_xlabel(r"full-batch gradient norm  $\|\nabla f\|^2$", labelpad=1.5)
ax2.set_ylabel("microbatch grad.\nvariance  $V$", labelpad=2)
ax2.set_title("(b) Noise variance vs. gradient norm", fontsize=9, pad=3)
ax2.grid(color="#dddddd", lw=0.5, zorder=0, which="major")
ax2.tick_params(length=2.5, pad=2)
ax2.legend(frameon=False, loc="lower right", handlelength=1.8, labelspacing=0.25,
           borderaxespad=0.2)
for s in ["top", "right"]:
    ax2.spines[s].set_visible(False)

fig.subplots_adjust(left=0.19, right=0.985, top=0.955, bottom=0.12, hspace=0.62)
fig.savefig(out_path("figure2.pdf"), bbox_inches="tight", pad_inches=0.02,
            metadata={"Creator": None, "Producer": None, "CreationDate": None})
print("wrote results/figure2.pdf; measured log-log slope =", round(float(slope), 3))
