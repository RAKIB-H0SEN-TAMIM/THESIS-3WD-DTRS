"""Stage 2: all analyses from cached probabilities. Rules chosen on VALIDATION, reported on TEST.
Decision rule: P (accept) if p >= alpha; N (reject) if p < beta ... precisely: N if p <= beta and not P; else B (defer).
Binary rule = alpha == beta = t  (P if p >= t else N).
"""
import glob, sys
import numpy as np, pandas as pd

GRID = np.round(np.arange(0, 1.0001, 0.02), 2)


def thresholds(PN, NP, B):
    """DTRS thresholds with lam_PP = lam_NN = 0, lam_BP = lam_BN = B."""
    alpha = (PN - B) / PN
    beta = B / NP
    return (alpha, beta) if beta < alpha else (PN / (PN + NP),) * 2     # boundary vanishes -> binary Bayes rule


def decide(p, a, b):
    d = np.full(len(p), "B")
    d[p >= a] = "P"
    d[(p <= b) & (p < a)] = "N"
    if a == b:
        d[p < a] = "N"
    return d


def metrics(d, y, PN, NP, B):
    pos, neg = y == 1, y == 0
    return dict(FR=(d[pos] == "N").mean(), FA=(d[neg] == "P").mean(), DF=(d == "B").mean(),
                DFpos=(d[pos] == "B").mean(), TPR=(d[pos] == "P").mean(), npos=pos.sum(),
                cost=(PN * ((d == "P") & neg) + NP * ((d == "N") & pos) + B * (d == "B")).mean())


def rule_table(p, y, PN, NP, B, binary_only=False):
    """cost / FR / DFpos for every (alpha, beta) on the grid with beta <= alpha (beta == alpha: binary)."""
    rows = []
    for a in GRID:
        for b in (GRID[GRID <= a] if not binary_only else [a]):
            m = metrics(decide(p, a, b), y, PN, NP, B)
            rows.append((a, b, m["cost"], m["FR"], m["DFpos"], m["npos"]))
    return np.array(rows)


def evaluate(p, y, g, thF, thM, PN, NP, B):
    d = np.full(len(p), "B")
    d[g == "F"] = decide(p[g == "F"], *thF)
    d[g == "M"] = decide(p[g == "M"], *thM)
    mF, mM = metrics(d[g == "F"], y[g == "F"], PN, NP, B), metrics(d[g == "M"], y[g == "M"], PN, NP, B)
    out = {f"{k}_{s}": v for s, m in (("F", mF), ("M", mM)) for k, v in m.items()}
    out["cost"] = metrics(d, y, PN, NP, B)["cost"]
    out["DF"] = (d == "B").mean()
    out["gapFR"] = mF["FR"] - mM["FR"]
    out["seFR"] = np.sqrt(mF["FR"] * (1 - mF["FR"]) / mF["npos"] + mM["FR"] * (1 - mM["FR"]) / mM["npos"])
    return out
