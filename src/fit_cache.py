"""Stage 1: load a configuration, split 60/20/20 (stratified by group x label), fit LR / XGB on TRAIN and cache
validation and test scores as <CACHE_DIR>/<name>__<model>__<seed>.npz. The group label is never a model feature.
Usage: CACHE_DIR=cache_conf python fit_cache.py acs:CA:50000 logreg,xgb 5-9
       (also: adult, adult_noproxy, race:NY:50000; seeds "5-9" or a count "5" meaning 0..4)"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")


def load_adult(drop_proxy=False):
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=1590, as_frame=True, data_home="data").frame.dropna()
    y = (df["class"].astype(str).str.strip() == ">50K").astype(int).values
    g = np.where(df["sex"].astype(str).str.strip() == "Female", "F", "M")
    X = df.drop(columns=["class", "sex", "fnlwgt"] + (["relationship", "marital-status"] if drop_proxy else []))
    return X, y, g


def load_acs(threshold, state="CA", add_sex=False, n_max=200_000, seed=0):
    ca = pd.read_pickle(f"data/{state.lower()}2018.pkl")
    ca = ca[(ca.AGEP > 16) & (ca.PINCP > 100) & (ca.WKHP > 0) & (ca.PWGTP >= 1)]
    feats = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "RAC1P"]
    ca = ca[feats + ["SEX", "PINCP"]].dropna()
    if len(ca) > n_max:
        ca = ca.sample(n_max, random_state=seed)
    y = (ca.PINCP > threshold).astype(int).values
    g = np.where(ca.SEX == 2, "F", "M")
    X = ca[feats + (["SEX"] if add_sex else [])].copy()
    for c in ["COW", "MAR", "OCCP", "POBP", "RELP", "RAC1P"]:
        X[c] = X[c].astype(int).astype(str)
    return X, y, g


def load_acs_race(threshold, state="CA", n_max=200_000, seed=0):
    ca = pd.read_pickle(f"data/{state.lower()}2018.pkl")
    ca = ca[(ca.AGEP > 16) & (ca.PINCP > 100) & (ca.WKHP > 0) & (ca.PWGTP >= 1)]
    ca = ca[ca.RAC1P.isin([1, 2])]
    feats = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX"]
    ca = ca[feats + ["RAC1P", "PINCP"]].dropna()
    if len(ca) > n_max:
        ca = ca.sample(n_max, random_state=seed)
    y = (ca.PINCP > threshold).astype(int).values
    g = np.where(ca.RAC1P == 2, "F", "M")
    X = ca[feats].copy()
    for c in ["COW", "MAR", "OCCP", "POBP", "RELP", "SEX"]:
        X[c] = X[c].astype(int).astype(str)
    return X, y, g


def build(model, X):
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    pre = ColumnTransformer([("n", StandardScaler(), num),
                             ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), cat)])
    est = {"logreg": LogisticRegression(max_iter=3000),
           "xgb": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)}[model]
    return make_pipeline(pre, est)


def run(name, X, y, g, models, seeds):
    strat = np.char.add(g, y.astype(str))
    cdir = os.environ.get("CACHE_DIR", "cache"); os.makedirs(cdir, exist_ok=True)
    for seed in seeds:
        idx = np.arange(len(y))
        tr, rest = train_test_split(idx, test_size=0.4, stratify=strat, random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=strat[rest], random_state=seed)
        for m in models:
            out_path = f"{cdir}/{name}__{m}__{seed}.npz"
            if os.path.exists(out_path):
                continue
            t0 = time.time()
            full = build(m, X).fit(X.iloc[tr], y[tr])
            out = dict(y_va=y[va], g_va=g[va], y_te=y[te], g_te=g[te],
                       p_va=full.predict_proba(X.iloc[va])[:, 1], p_te=full.predict_proba(X.iloc[te])[:, 1])
            np.savez_compressed(out_path, **out)
            print(f"{name} {m} seed{seed} n={len(y)} n_tr={len(tr)} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    which, models = sys.argv[1], sys.argv[2].split(",")
    sp = sys.argv[3]
    seeds = range(int(sp.split("-")[0]), int(sp.split("-")[1]) + 1) if "-" in sp else range(int(sp))
    if which == "adult":
        run("adult", *load_adult(), models, seeds)
    elif which == "adult_noproxy":
        run("adultNoProxy", *load_adult(drop_proxy=True), models, seeds)
    elif which.startswith("race:"):
        _, state, thr = which.split(":")
        run(f"race{state}{int(thr)//1000}k", *load_acs_race(int(thr), state), models, seeds)
    else:
        parts = which.split(":")
        state, thr, sx = parts[1], int(parts[2]), len(parts) > 3
        run(f"acs{state}{thr//1000}k{'+sex' if sx else ''}", *load_acs(thr, state, sx), models, seeds)
