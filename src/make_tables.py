"""Generate every LaTeX table (and in-text number macros) of the paper directly from the final CSVs.
Usage: python make_tables.py <conf_tag> <expl_tag> <outdir>
  <tag>_rules_*.csv and <tag>_audit_*.csv come from conf_pipeline.py.
  conf = confirmatory (main text), expl = exploratory, RF dropped (appendix).
Nothing in the paper is typed by hand: tables -> <outdir>/tab_*.tex, numbers -> <outdir>/numbers.tex.
"""
import glob, sys, os
import numpy as np, pandas as pd

CONF, EXPL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
PRIMARY = "d1"
NAME = {"adult": ("Adult", "sex", "\\$50K"), "adultNoProxy": ("Adult, no proxy", "sex", "\\$50K"),
        "acsCA35k": ("ACS CA", "sex", "\\$35K"), "acsCA50k": ("ACS CA", "sex", "\\$50K"), "acsCA75k": ("ACS CA", "sex", "\\$75K"),
        "acsCA100k": ("ACS CA", "sex", "\\$100K"), "acsCA125k": ("ACS CA", "sex", "\\$125K"), "acsTX50k": ("ACS TX", "sex", "\\$50K"),
        "acsNY50k": ("ACS NY", "sex", "\\$50K"), "acsNY100k": ("ACS NY", "sex", "\\$100K"), "acsFL50k": ("ACS FL", "sex", "\\$50K"),
        "acsFL100k": ("ACS FL", "sex", "\\$100K"), "raceCA50k": ("ACS CA", "race", "\\$50K"), "raceTX50k": ("ACS TX", "race", "\\$50K"),
        "raceNY50k": ("ACS NY", "race", "\\$50K"), "raceFL50k": ("ACS FL", "race", "\\$50K")}
ORDER = list(NAME)
MODEL = {"logreg": "LR", "xgb": "XGB"}
RULES = ["opt", "C", "D", f"NH_D_{PRIMARY}", f"NH_RB_{PRIMARY}", f"NH_RN_{PRIMARY}"]
RULES_ALL = RULES + [f"NH_R_{PRIMARY}"]
OWNBOX = {"D": [(0.9, 0.05)], f"NH_D_{PRIMARY}": [(0.9, 0.05)],
          f"NH_RB_{PRIMARY}": [(0.9, b) for b in (0.0, 0.05, 0.1)],
          f"NH_RN_{PRIMARY}": [(r, b) for r in (0.8, 0.9) for b in (0.0, 0.05, 0.1)],
          f"NH_R_{PRIMARY}": [(r, b) for r in (0.6, 0.8, 0.9) for b in (0.0, 0.05, 0.1)]}
RLAB = {"shared": "Shared (A)", "opt": "Group-optimal (B$'$)", "C": "FR-parity (C)", "D": "Reviewer-aware, point (D)",
        f"NH_D_{PRIMARY}": "NH, point", f"NH_RB_{PRIMARY}": "NH, $b\\in[0,0.1]$", f"NH_RN_{PRIMARY}": "NH, $r\\in[0.8,0.9]$",
        f"NH_R_{PRIMARY}": "NH, $r\\in[0.6,0.9]$"}
INBOX = [(r, b) for r in (0.6, 0.8, 0.9) for b in (0.0, 0.05, 0.1)]


def load(tag):
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{tag}_rules_*.csv"))])
    a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{tag}_audit_*.csv"))])
    r, a = r[r.model != "rf"], a[a.model != "rf"]
    return r, a


def pm(s, scale=100, signed=True, count=True):
    s = s.dropna(); m, sd = scale * s.mean(), scale * s.std(ddof=1) if len(s) > 1 else 0
    txt = f"${m:+.1f} \\pm {sd:.1f}$" if signed else f"${m:.1f} \\pm {sd:.1f}$"
    return txt + (f" ({(s > 0).sum()}/{len(s)})" if count else "")


def cfg(d):
    n, att, thr = NAME[d]; return f"{n} & {att} & {thr}"


def table(path, header, rows, colspec, caption, label, note=None):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\\small\n")
        f.write(f"\\caption{{{caption}}}\\label{{{label}}}\n")
        f.write(f"\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n")
        f.write(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n")
        if note:
            f.write(f"\\par\\smallskip\\parbox{{\\linewidth}}{{\\footnotesize {note}}}\n")
        f.write("\\end{table}\n")


def audit_table(r, a, tag, path, caption, label, attr):
    base = r[(r.r_true == 1.0) & (r.b_true == 0.0) & r.feasible]
    rows = []
    for d in [x for x in ORDER if x in set(a.data) and NAME[x][1] == attr]:
        for m in ["logreg", "xgb"]:
            x = a[(a.data == d) & (a.model == m)]
            if not len(x): continue
            gap = lambda rule: base[(base.data == d) & (base.model == m) & (base.rule == rule)].pipe(lambda t: t.FR_F - t.FR_M)
            rows.append(f"{NAME[d][0]} & {NAME[d][2]} & {MODEL[m]} & {100*x.pi_F.mean():.1f} / {100*x.pi_M.mean():.1f} & "
                        f"{pm(x.blind_gapFR)} & {pm(x.groupcal_gapFR)} & {pm(gap('opt'), count=False)} & {pm(gap('C'), count=False)}")
    table(path, "Data & Threshold & Model & Base rate P/R (\\%) & Shared (A) & Group-cal. (B) & Group-opt. (B$'$) & FR-parity (C)",
          rows, "llllrrrr", caption, label,
          "FR gap = protected $-$ reference false-rejection rate (pp), TEST, mean $\\pm$ SD over seeds; (k/n) = runs with a positive gap. "
          + ("Protected group: women; reference: men." if attr == "sex" else "Protected group: Black; reference: White applicants."))


def rule_summary(r, rules, truth=(0.9, 0.05)):
    f = r[r.feasible]
    key = ["data", "model", "seed", "r_true", "b_true"]
    opt = f[f.rule == "opt"].set_index(key)
    nruns = r[["data", "model", "seed"]].drop_duplicates().shape[0]
    out = {}
    for rule in rules:
        t = f[f.rule == rule].set_index(key)
        o = opt.reindex(t.index)
        t = t.assign(dF=t.evF - o.evF, dM=t.evM - o.evM, rel=(t.cost - o.cost) / o.cost)
        x = t.xs(truth, level=["r_true", "b_true"])
        within = {rb: 100 * (t.xs(rb, level=["r_true", "b_true"]).evGap.abs() <= .05).mean() for rb in INBOX}
        worse = {rb: 100 * ((t.xs(rb, level=["r_true", "b_true"])[["dF", "dM"]].max(axis=1)) > .02).mean() for rb in INBOX}
        own = OWNBOX.get(rule)
        out[rule] = dict(own=min(within[rb] for rb in own) if own else None, feas=x.shape[0], N=nruns, dF=100 * x.dF.mean(), dM=100 * x.dM.mean(), gap=100 * x.evGap.abs().mean(),
                         within=100 * (x.evGap.abs() <= .05).mean(), rel=100 * x.rel.mean(), DF=100 * x.DF.mean(),
                         FAF=100 * x.FA_F.mean(), FAM=100 * x.FA_M.mean(), worst=min(within.values()),
                         w08=min(within[(0.8, b)] for b in (0, .05, .1)), w06=min(within[(0.6, b)] for b in (0, .05, .1)),
                         harm=max(worse.values()))
    return out, opt.xs(truth, level=["r_true", "b_true"])


def main():
    rc, ac = load(CONF)
    re_, ae = load(EXPL)
    N = lambda a: a[["data", "model", "seed"]].drop_duplicates().shape[0]
    mac = {"Nconfigs": ac.data.nunique(), "NconfigsSex": sum(NAME[d][1] == "sex" for d in ac.data.unique()),
           "NconfigsRace": sum(NAME[d][1] == "race" for d in ac.data.unique()), "NconfRuns": N(ac), "NexplRuns": N(re_[["data", "model", "seed"]].drop_duplicates().assign(x=1))}
    for att, lab in (("sex", "Sex"), ("race", "Race")):
        audit_table(rc, ac, CONF, f"{OUT}/tab_audit_conf_{att}.tex",
                    f"Confirmatory audit, {att} (fresh splits). FR gap of the shared DTRS rule and of three alternative regimes.", f"tab:audit-{att}", att)
        audit_table(re_, ae, EXPL, f"{OUT}/tab_audit_expl_{att}.tex",
                    f"Exploratory audit, {att} (development splits, RF dropped). Reported for transparency only.", f"tab:audit-expl-{att}", att)
    sh = ac.blind_gapFR
    mac.update(confSharedPos=f"{(sh > 0).sum()}/{len(sh)}",
               confGroupcalPos=f"{(ac.groupcal_gapFR > 0).sum()}/{len(ac)}",
               confGroupcalWorse=f"{(ac.groupcal_gapFR > ac.blind_gapFR).sum()}/{len(ac)}",
               confBiasFgtM=f"{(ac.bias_F > ac.bias_M).sum()}/{len(ac)}")
    rows = []
    for d in [x for x in ORDER if x in set(ac.data)]:
        x = ac[ac.data == d]
        mass = np.log(x.mass_F / x.mass_M); mp = np.log(x.meanlow_F / x.meanlow_M); bs = -np.log(x.pi_F / x.pi_M)
        err = 100 * pd.concat([(x.ident_F - x.groupcal_FR_F).abs(), (x.ident_M - x.groupcal_FR_M).abs()])
        rows.append(f"{cfg(d)} & ${mass.mean():+.2f}$ & ${mp.mean():+.2f}$ & ${bs.mean():+.2f}$ & ${(mass+mp+bs).mean():+.2f}$ & {err.mean():.2f}")
    table(f"{OUT}/tab_decomp.tex", "Data & Attr. & Threshold & mass & mean score & base rate & total & $|$identity err.$|$ (pp)", rows,
          "lllrrrrr", "Proposition~1 decomposition of $\\log(\\mathrm{FR}_P/\\mathrm{FR}_R)$ under the group-calibrated score (confirmatory, models pooled).",
          "tab:decomp", "mass $=\\log$ ratio of $P(p\\le\\beta)$; mean score $=\\log$ ratio of $E[p\\mid p\\le\\beta]$; base rate $=-\\log(\\pi_P/\\pi_R)$.")
    base = rc[(rc.r_true == 1.0) & (rc.b_true == 0.0) & rc.feasible].copy()
    base["ratio"] = base.cal_b_M.clip(lower=1e-3) / base.cal_b_F.clip(lower=1e-3)
    rows = []
    for rule in ["opt", "C", "D", f"NH_D_{PRIMARY}", f"NH_RB_{PRIMARY}", f"NH_RN_{PRIMARY}"]:
        x = base[base.rule == rule].ratio
        rows.append(f"{RLAB[rule]} & {x.median():.2f} & {100*(x>1).mean():.0f} & {100*(x<1).mean():.0f}")
        if rule == "opt": mac["confImpliedOpt"] = f"{x.median():.2f}"
        if rule == "C": mac["confImpliedC"] = f"{x.median():.2f}"
    table(f"{OUT}/tab_implied.tex", "Rule & median ratio & \\% runs $>1$ & \\% runs $<1$", rows, "lrrr",
          "Implied false-rejection cost ratio $(\\lambda_{NP}/\\lambda_B)_P/(\\lambda_{NP}/\\lambda_B)_R=\\tilde\\beta_R/\\tilde\\beta_P$ on the calibrated scale (confirmatory).",
          "tab:implied", "Thresholds are mapped to calibrated probabilities with a per-group isotonic map fitted on VALIDATION before inverting Yao's formulas.")
    SA, o = rule_summary(rc, RULES_ALL); S = {k: SA[k] for k in RULES}
    mac.update(confOptEvF=f"{100*o.evF.mean():.1f}", confOptEvM=f"{100*o.evM.mean():.1f}")
    rows = [f"{RLAB[k]} & {v['feas']}/{v['N']} & ${v['dF']:+.1f}$ & ${v['dM']:+.1f}$ & {v['gap']:.1f} & {v['within']:.0f} & "
            f"{v['rel']:+.1f} & {v['DF']:.1f} & {v['FAF']:.2f} / {v['FAM']:.2f}" for k, v in S.items()]
    table(f"{OUT}/tab_rules.tex", "Rule & feasible & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & $|$gap$|$ & $\\le$5pp (\\%) & extra cost (\\%) & DF (\\%) & FA P/R (\\%)",
          rows, "lrrrrrrrr", f"Rules under a reviewer with $r=0.9$, $b=0.05$ (confirmatory, $\\delta={100*0.01:.0f}$\\,pp). "
          f"Cost-optimal reference: eventual FR {mac['confOptEvF']}\\% (P) / {mac['confOptEvM']}\\% (R).", "tab:rules",
          "$\\Delta$evFR: change in eventual false rejection vs.\\ the cost-optimal group rule (pp; negative = better). Extra cost relative to cost-optimal.")
    for k, v in SA.items():
        tag = k.replace("_", "").replace(PRIMARY, "")
        mac[f"conf{tag}dF"] = f"{v['dF']:+.1f}"; mac[f"conf{tag}dM"] = f"{v['dM']:+.1f}"; mac[f"conf{tag}rel"] = f"{v['rel']:.1f}"
        mac[f"conf{tag}FAF"] = f"{v['FAF']:.1f}"; mac[f"conf{tag}FAM"] = f"{v['FAM']:.1f}"; mac[f"conf{tag}within"] = f"{v['within']:.0f}"
    fmt = lambda v: "--" if v is None else f"{v:.0f}"
    mrow = lambda k, v: f"{RLAB[k]} & {v['within']:.0f} & {fmt(v['own'])} & {v['w08']:.0f} & {v['w06']:.0f} & {v['worst']:.0f} & {v['harm']:.1f}"
    hdr = "Rule & at $(0.9,0.05)$ & own-box worst & true $r=0.8$ & true $r=0.6$ & full-grid worst & group $>$2pp worse (\\%, max)"
    note = ("Own-box worst: minimum over the reviewer settings the rule was designed for (C models no reviewer). Columns 4--5: minimum over "
            "$b\\in\\{0,0.05,0.1\\}$. Full-grid worst: minimum over $r\\in\\{0.6,0.8,0.9\\}$, $b\\in\\{0,0.05,0.1\\}$ (the grid fixed in the analysis plan).")
    table(f"{OUT}/tab_misspec.tex", hdr, [mrow(k, v) for k, v in S.items() if k != "opt"], "lrrrrrr",
          "Robustness to reviewer misspecification (confirmatory): \\% runs with $|$eventual gap$|\\le 5$\\,pp.", "tab:misspec", note)
    k = f"NH_R_{PRIMARY}"; v = SA[k]
    table(f"{OUT}/tab_nhr.tex", "Rule & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & extra cost (\\%) & FA P/R (\\%) & " + hdr.split(" & ", 1)[1],
          [f"{RLAB[k]} & ${v['dF']:+.1f}$ & ${v['dM']:+.1f}$ & {v['rel']:+.1f} & {v['FAF']:.2f} / {v['FAM']:.2f} & " + mrow(k, v).split(" & ", 1)[1]],
          "lrrrrrrrrrr", "Robustness check: NH with the widest box $r\\in[0.6,0.9]$ (confirmatory; columns 2--6 at true $r=0.9$, $b=0.05$).",
          "tab:nhr", "Own-box worst: minimum over the reviewer settings this rule was designed for, here $r\\in\\{0.6,0.8,0.9\\}$, $b\\in\\{0,0.05,0.1\\}$. "
          "Columns 8--9: minimum over $b\\in\\{0,0.05,0.1\\}$ at the stated true $r$. Full-grid worst: minimum over the same grid as Table~\\ref{tab:misspec}; "
          "for this rule it coincides with the own-box worst. Last column: largest share of runs, over the grid, in which a group is more than 2\\,pp worse than under the cost-optimal rule.")
    for kk, vv in SA.items():
        if vv["own"] is not None:
            mac["conf" + kk.replace("_", "").replace(PRIMARY, "") + "own"] = f"{vv['own']:.0f}"
        mac["conf" + kk.replace("_", "").replace(PRIMARY, "") + "worst"] = f"{vv['worst']:.0f}"
    f_ = rc[rc.feasible & (rc.r_true == 0.9) & (rc.b_true == 0.05)].set_index(["data", "model", "seed"])
    oo = f_[f_.rule == "opt"]; rb = f_[f_.rule == f"NH_RB_{PRIMARY}"]; rn = f_[f_.rule == f"NH_RN_{PRIMARY}"]
    idx = rb.index.intersection(rn.index)
    dcost = 100 * ((rn.cost - rb.cost) / oo.cost).reindex(idx)
    mac.update(confPriceRmed=f"{dcost.median():.1f}", confPriceRqone=f"{dcost.quantile(.25):.1f}", confPriceRqthree=f"{dcost.quantile(.75):.1f}",
               confPriceRpos=f"{(dcost > 0).sum()}/{len(dcost)}")
    mac.update(confPriceR=f"{dcost.mean():.1f}", confPriceRsd=f"{dcost.std(ddof=1):.1f}", confPriceRn=f"{len(idx)}",
               confPriceFAF=f"{100*(rn.FA_F - rb.FA_F).reindex(idx).mean():+.2f}", confPriceFAM=f"{100*(rn.FA_M - rb.FA_M).reindex(idx).mean():+.2f}",
               confOptFAF=f"{100*oo.FA_F.mean():.2f}", confOptFAM=f"{100*oo.FA_M.mean():.2f}")
    rows = []
    for bx in ["D", "RB", "RN", "R"]:
        for dn, dl in (("d05", "0.5"), ("d1", "1 (locked)"), ("d2", "2")):
            Sx, _ = rule_summary(rc, [f"NH_{bx}_{dn}"]); v = Sx[f"NH_{bx}_{dn}"]
            rows.append(f"NH {bx} & {dl} & {v['feas']}/{v['N']} & ${v['dF']:+.1f}$ & ${v['dM']:+.1f}$ & {v['within']:.0f} & {v['rel']:+.1f} & {(v['FAF']+v['FAM'])/2:.2f}")
    table(f"{OUT}/tab_delta.tex", "Box & $\\delta$ (pp) & feasible & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & $\\le$5pp (\\%) & extra cost (\\%) & mean FA (\\%)",
          rows, "llrrrrrr", "Sensitivity to the no-harm tolerance $\\delta$ (confirmatory; $\\delta=1$\\,pp fixed in advance, others not used for selection).",
          "tab:delta")
    Se, _ = rule_summary(re_, RULES_ALL)
    # extra in-text macros (Results section): misspecification, harm, deferral; exploratory worst case
    for k, v in SA.items():
        t = k.replace("_", "").replace(PRIMARY, "")
        mac[f"conf{t}harm"] = f"{v['harm']:.0f}"; mac[f"conf{t}rEight"] = f"{v['w08']:.0f}"
        mac[f"conf{t}rSix"] = f"{v['w06']:.0f}"; mac[f"conf{t}DF"] = f"{v['DF']:.1f}"
    for k, v in Se.items():
        t = k.replace("_", "").replace(PRIMARY, "")
        mac[f"expl{t}worst"] = f"{v['worst']:.0f}"; mac[f"expl{t}dF"] = f"{v['dF']:+.1f}"
    sh_cfg = ac.groupby(["data", "model"]).blind_gapFR.mean()
    mac.update(confSharedCfgPos=f"{(sh_cfg > 0).sum()}/{len(sh_cfg)}",
               confCgapMax=f"{100*rc[(rc.rule=='C')&(rc.r_true==1.0)&(rc.b_true==0.0)&rc.feasible].pipe(lambda t:(t.FR_F-t.FR_M)).groupby([t for t in [rc.loc[(rc.rule=='C')&(rc.r_true==1.0)&(rc.b_true==0.0)&rc.feasible,'data'], rc.loc[(rc.rule=='C')&(rc.r_true==1.0)&(rc.b_true==0.0)&rc.feasible,'model']]]).mean().max():.1f}")
    rows = [f"{RLAB[k]} & {v['feas']}/{v['N']} & ${v['dF']:+.1f}$ & ${v['dM']:+.1f}$ & {v['within']:.0f} & {v['worst']:.0f} & {v['rel']:+.1f}" for k, v in Se.items()]
    table(f"{OUT}/tab_rules_expl.tex", "Rule & feasible & $\\Delta$evFR$_P$ & $\\Delta$evFR$_R$ & $\\le$5pp & full-grid worst & extra cost (\\%)", rows,
          "lrrrrrr", "Exploratory rule comparison (development splits, RF dropped).", "tab:rules-expl")
    with open(f"{OUT}/numbers.tex", "w") as f:
        f.write("% generated by make_tables.py -- do not edit by hand\n")
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k.replace('0','zero').replace('1','one').replace('2','two').replace('5','five')}}}{{{v}}}\n")
    print("wrote", sorted(os.listdir(OUT)))
    print(mac)


if __name__ == "__main__":
    main()
