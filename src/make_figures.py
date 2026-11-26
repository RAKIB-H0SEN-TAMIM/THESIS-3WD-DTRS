"""Paper figures from the confirmatory CSVs (same inputs as make_tables.py).
Usage: python make_figures.py <conf_tag> <outdir>"""
import glob, sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
TAG, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
a = pd.concat([pd.read_csv(f) for f in glob.glob(f"{TAG}_audit_*.csv")]); a = a[a.model != "rf"]
r = pd.concat([pd.read_csv(f) for f in glob.glob(f"{TAG}_rules_*.csv")]); r = r[(r.model != "rf") & r.feasible]
g = a.groupby(["data", "model"]).agg(base=("pi_F", "mean"), gap=("blind_gapFR", "mean"), sd=("blind_gapFR", "std")).reset_index()
fig, ax = plt.subplots(figsize=(4.6, 3.3))
for model, col in (("logreg", "tab:blue"), ("xgb", "tab:orange")):
    for kind, mk in (("sex", "o"), ("race", "s")):
        t = g[(g.model == model) & (g.data.str.startswith("race") == (kind == "race"))]
        ax.errorbar(100 * t.base, 100 * t.gap, yerr=100 * t.sd, fmt=mk, color=col, capsize=2, ms=4,
                    mfc=col if kind == "sex" else "white", label=f"{kind}, {'LR' if model == 'logreg' else 'XGB'}")
ax.axhline(0, color="k", lw=.7); ax.set_xlabel("protected-group base rate (%)"); ax.set_ylabel("FR gap, shared rule (pp)")
ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/fig_dose.pdf"); fig.savefig(f"{OUT}/fig_dose.png", dpi=200)
key = ["data", "model", "seed"]
x = r[(r.r_true == 0.9) & (r.b_true == 0.05)]
opt = x[x.rule == "opt"].set_index(key)
lab = {"C": "C: FR-parity", "D": "D: reviewer-aware point", "NH_D_d1": "NH point", "NH_RB_d1": "NH b-box", "NH_RN_d1": "NH r-box [0.8,0.9]"}
sty = {"C": ("tab:gray", "o"), "D": ("tab:purple", "v"), "NH_D_d1": ("tab:blue", "s"), "NH_RB_d1": ("tab:orange", "D"), "NH_RN_d1": ("tab:green", "^")}
fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
for rule, l in lab.items():
    t = x[x.rule == rule].set_index(key); o = opt.reindex(t.index)
    dF, dM = 100 * (t.evF - o.evF).mean(), 100 * (t.evM - o.evM).mean()
    rel = 100 * ((t.cost - o.cost) / o.cost).mean(); faP, faR = 100 * t.FA_F.mean(), 100 * t.FA_M.mean()
    c, m = sty[rule]
    ax[0].scatter(dF, dM, s=45, color=c, marker=m, label=l, zorder=3)
    ax[1].plot([rel, rel], [faP, faR], color=c, lw=1, zorder=2)
    ax[1].scatter(rel, faP, s=45, color=c, marker=m, zorder=3)                       # protected: filled
    ax[1].scatter(rel, faR, s=45, facecolors="white", edgecolors=c, marker=m, zorder=3)  # reference: open
ax[0].axhline(0, color="k", lw=.7); ax[0].axvline(0, color="k", lw=.7)
ax[0].set_xlabel("Δ eventual FR, protected (pp)"); ax[0].set_ylabel("Δ eventual FR, reference (pp)")
ax[1].set_xlabel("extra DTRS cost vs cost-optimal (%)"); ax[1].set_ylabel("false acceptance (%)")
ax[0].set_title("(a) who gains, who loses", fontsize=9); ax[1].set_title("(b) what it costs (filled: protected, open: reference)", fontsize=9)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=7.5, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(f"{OUT}/fig_rules.pdf"); fig.savefig(f"{OUT}/fig_rules.png", dpi=200)
print("figures written")
