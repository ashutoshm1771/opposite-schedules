"""Figure 1: last-iterate loss vs cooldown fraction across models/optimizers.

Reads results/wsd_results.json (quadratic) and results/deeplinear_results.json
(deep linear network) and writes results/figure1.pdf. One legend, shared by
all panels, is placed above them.
"""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import out_path

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "legend.fontsize": 9.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "black", "text.color": "black",
})

W = json.load(open(out_path("wsd_results.json")))
DL = json.load(open(out_path("deeplinear_results.json")))

C = {"sgd": "#0173B2", "sign": "#DE8F05", "norm": "#029E73"}
MK = {"sgd": "o", "sign": "s", "norm": "^"}
LS = {"sgd": "-", "sign": "--", "norm": "-."}
NAME = {"sgd": "SGD", "sign": "signSGD", "norm": "normalized SGD"}

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))

panels = [
    ("(a) Quadratic", W["quad_mult"], ["sgd", "sign", "norm"], 1.0),
    ("(b) Quadratic, mixed noise", W["quad_mixed"], ["sgd", "sign", "norm"], 1e3),
    ("(c) Deep linear network", DL, ["sgd", "sign"], 1.0),
]
for k, (ax, (title, data, opts, scale)) in enumerate(zip(axes, panels)):
    for o in opts:
        cf = np.array(data[o]["cf"]); ls = np.array(data[o]["loss"]) * scale
        ax.plot(cf, ls, ls=LS[o], marker=MK[o], color=C[o], lw=1.1, ms=2.8,
                markerfacecolor=C[o], markeredgewidth=0, clip_on=False, zorder=3)
    if k != 1:
        ax.set_yscale("log")
    ax.set_title(title, pad=4)
    ax.set_xlabel("cooldown fraction cf", labelpad=1.5)
    ax.set_xlim(-0.02, 0.97)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 0.95])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "0.95"])
    ax.grid(axis="y", color="#dddddd", lw=0.5, zorder=0)
    ax.tick_params(length=2.5, pad=2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"final loss  $\mathbb{E}\,f(x_T)$", labelpad=2)
axes[0].set_yticks([1e-13, 1e-11, 1e-9, 1e-7])
axes[0].minorticks_off()
# (b) has a narrow range: linear axis, in units of 1e-3
axes[1].set_ylim(2.45, 3.62)
axes[1].set_yticks([2.6, 2.8, 3.0, 3.2, 3.4, 3.6])
axes[1].text(0.98, 0.97, r"$\times10^{-3}$", transform=axes[1].transAxes,
             ha="right", va="top")
axes[2].set_ylim(3e-34, 3e-3)
axes[2].set_yticks([1e-30, 1e-20, 1e-10])
axes[2].minorticks_off()
axes[2].annotate("numerical zero", xy=(0.47, 2.5e-31), fontsize=9.5,
                 color="#0173B2", ha="center", va="bottom")

handles = [Line2D([], [], ls=LS[o], marker=MK[o], color=C[o], lw=1.1, ms=3.2,
                  markeredgewidth=0, label=NAME[o]) for o in ["sgd", "sign", "norm"]]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.0), handlelength=2.4, columnspacing=1.8,
           borderaxespad=0.1)

fig.subplots_adjust(left=0.085, right=0.975, top=0.80, bottom=0.19, wspace=0.30)
fig.savefig(out_path("figure1.pdf"),
            metadata={"Creator": None, "Producer": None, "CreationDate": None})
print("wrote results/figure1.pdf")
