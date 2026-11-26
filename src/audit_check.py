"""Print the audit summary from <tag>_audit_*.csv and compare it with the values reported in the paper.
Usage: python audit_check.py conf          (full confirmatory set, 180 runs)
       python audit_check.py conf --adult  (Adult rows only; for the quick Colab check)
Exit code 0 if every reproduced value matches the paper (to the printed precision), 1 otherwise."""
import glob, sys
import pandas as pd

TAG = sys.argv[1]; ADULT_ONLY = "--adult" in sys.argv
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{TAG}_audit_*.csv"))])
if ADULT_ONLY:
    a = a[a.data.isin(["adult", "adultNoProxy"])]

# Values copied from Tables 4-5 and Section 7.1 of the paper (confirmatory runs).
PAPER_ROWS = {("adult", "logreg"): "+10.2 +- 1.3 (10/10)", ("adult", "xgb"): "+9.2 +- 1.6 (10/10)",
              ("adultNoProxy", "logreg"): "+8.9 +- 3.0 (10/10)", ("adultNoProxy", "xgb"): "+10.3 +- 2.7 (10/10)"}
PAPER_COUNTS = {"shared gap > 0": "173/180", "group calibration widens the gap": "163/180",
                "blind score over-predicts protected more": "176/180"}

ok = True
print(f"{'data':14s} {'model':7s} {'n':>3s}  shared-rule FR gap (pp)   paper")
for (d, m), x in a.groupby(["data", "model"]):
    g = 100 * x.blind_gapFR
    txt = f"{g.mean():+.1f} +- {g.std(ddof=1):.1f} ({(g > 0).sum()}/{len(g)})"
    ref = PAPER_ROWS.get((d, m), "")
    flag = "" if not ref else ("  OK" if txt == ref else "  MISMATCH")
    ok &= flag != "  MISMATCH"
    print(f"{d:14s} {m:7s} {len(g):3d}  {txt:24s} {ref}{flag}")

if not ADULT_ONLY:
    got = {"shared gap > 0": f"{(a.blind_gapFR > 0).sum()}/{len(a)}",
           "group calibration widens the gap": f"{(a.groupcal_gapFR > a.blind_gapFR).sum()}/{len(a)}",
           "blind score over-predicts protected more": f"{(a.bias_F > a.bias_M).sum()}/{len(a)}"}
    for k, v in got.items():
        flag = "OK" if v == PAPER_COUNTS[k] else "MISMATCH"; ok &= flag == "OK"
        print(f"{k:42s} {v:8s} paper {PAPER_COUNTS[k]:8s} {flag}")
print("\nALL MATCH" if ok else "\nSOME VALUES DIFFER: check library versions (requirements.txt) and seeds")
sys.exit(0 if ok else 1)
