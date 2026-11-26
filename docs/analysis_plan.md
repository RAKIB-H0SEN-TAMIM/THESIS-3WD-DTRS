# Confirmatory analysis plan

**Status of this document.** The plan below was written on 20 November 2026 (about 20:40, Asia/Dhaka), before any confirmatory split was fitted or evaluated. It was **not publicly registered** (no OSF or similar registry). It was added to this repository on 27 November 2026, after the confirmatory analysis, so the repository timestamp does not prove when it was written. The text is reproduced unchanged except for formatting.

Analyses added after the confirmatory runs and therefore **not** covered by this plan: the cluster-bootstrap confidence intervals (`src/bootstrap_ci.py`) and the loss-matrix sensitivity (`src/sens_loss.py`, `src/sens_analyse.py`). Both are labelled post hoc in the paper.

---

## Why
The rule designs (C → D → R → NH) were developed after looking at TEST results on the exploratory runs.
To avoid test-set reuse, every number in the paper's main tables comes from fresh random splits that were never looked at.
Exploratory results (180 runs, RF dropped) are reported only in an appendix, labelled exploratory.

## Data and splits
Same datasets and features as exploratory. Fresh split seeds (exploratory used ACS 0–4 and Adult 0–9):
- ACS sex: CA 35K/50K/75K/100K/125K, TX 50K, NY 50K/100K, FL 50K/100K; race (White vs Black): CA/TX/NY/FL 50K → seeds **5–9**
- Adult and Adult no-proxy → seeds **10–19**
- Models: logreg, xgb (RF dropped everywhere). Total: 14 × 2 × 5 + 2 × 2 × 10 = **180 confirmatory runs**.
- Honest caveat: these are new random splits of the same underlying data, not new data.

## Fixed settings (no tuning)
Cost matrix λPN = 4, λNP = 2, λB = 0.5 (α = 0.875, β = 0.25); threshold grid 0.02; ε = 0.05, k = 1.645; thresholds chosen on VALIDATION, everything reported on TEST.

## Rules (all locked)
- `shared` (blind score, Yao thresholds); `groupcal` (per-group isotonic on validation + shared thresholds)
- `opt` (cost-optimal group thresholds); `C` (FR-parity); `D` (eventual-FR parity at r = 0.9, b = 0.05, no no-harm)
- NH family (eventual-FR parity robust over a box + no-harm vs opt), **with the SE-supremum correction** (Prop 2 holds exactly for the finite-sample constraint):
  - `NH_D` point (0.9, 0.05); `NH_RB` r = 0.9, b ∈ [0, 0.1]; `NH_RN` r ∈ [0.8, 0.9], b ∈ [0, 0.1]; `NH_R` r ∈ [0.6, 0.9], b ∈ [0, 0.1]
- **Primary δ = 1pp** (both groups). δ = 0.5pp and 2pp are **sensitivity only** and never used to pick a rule.

## Primary outcomes (decided now)
1. Audit: shared-rule FR gap (protected − reference) per configuration, mean ± SD over seeds, sign count.
2. Regime comparison: FR gap for shared / groupcal / opt / C.
3. Rule comparison at true reviewer r = 0.9, b = 0.05: Δ eventual FR per group vs opt, |eventual gap|, % runs with |gap| ≤ 5pp, relative extra cost, deferral rate, FA per group.
4. Misspecification: worst-case % runs within 5pp over true r ∈ {0.6, 0.8, 0.9}, b ∈ {0, 0.05, 0.1}; % runs where a group is > 2pp worse than opt.
5. Prop 1 decomposition (group-calibrated score) and calibrated implied FR-cost ratio (opt, C, NH_RB).

## Reporting rule
All confirmatory numbers are reported whatever they turn out to be. If a confirmatory result contradicts an exploratory one, the paper reports the confirmatory one and states the discrepancy.
