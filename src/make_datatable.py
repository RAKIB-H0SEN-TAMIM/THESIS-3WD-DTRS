"""Dataset-size table (Section 6): records, protected-group share and base rates per configuration, from the same loaders
as fit_cache.py (after filtering and subsampling, before splitting). Usage: python make_datatable.py <outdir>"""
import os, sys
from fit_cache import load_adult, load_acs, load_acs_race

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CFG = [("Adult", "sex", "\\$50K", lambda: load_adult()), ("Adult, no proxy", "sex", "\\$50K", lambda: load_adult(drop_proxy=True))]
CFG += [("ACS " + s, "sex", f"\\${t // 1000}K", (lambda s=s, t=t: load_acs(t, s)))
        for s, t in [("CA", 35000), ("CA", 50000), ("CA", 75000), ("CA", 100000), ("CA", 125000), ("TX", 50000),
                     ("NY", 50000), ("NY", 100000), ("FL", 50000), ("FL", 100000)]]
CFG += [("ACS " + s, "race", "\\$50K", (lambda s=s: load_acs_race(50000, s))) for s in ("CA", "TX", "NY", "FL")]
rows = []
for name, att, thr, f in CFG:
    X, y, g = f(); P = g == "F"
    rows.append(f"{name} & {att} & {thr} & {len(y):,} & {100*P.mean():.1f} & {100*y[P].mean():.1f} / {100*y[~P].mean():.1f} & {int((y[P] == 1).sum()):,}")
    print(rows[-1], flush=True)
with open(f"{OUT}/tab_data.tex", "w") as fh:
    fh.write("\\begin{table}[t]\n\\centering\\small\n\\caption{Configurations: number of records after filtering, share of the protected group, "
             "base rates and number of qualified protected-group members (before the 60/20/20 split).}\\label{tab:data}\n"
             "\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{lllrrrr}\n\\toprule\n"
             "Data & Attr. & Threshold & $n$ & protected (\\%) & base rate P/R (\\%) & qualified P \\\\\n\\midrule\n")
    fh.write(" \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n"
             "\\par\\smallskip\\parbox{\\linewidth}{\\footnotesize Protected group: women (sex) or Black applicants (race); reference: men or White applicants. "
             "Race configurations contain only Black and White applicants.}\n\\end{table}\n")
