"""Step 05 (RQ4): rider-fatality prediction with a strict temporal split.

Train 2019-2023, select on 2024 (log loss), refit on 2019-2024, test 2025 ONCE.
A lock file prevents any second evaluation of the test year.
Outputs: outputs/tables/T10_model_selection.csv, T11_test_metrics.csv, T11b_test_by_group.csv,
         outputs/reports/TEST_LOCK.json, outputs/models/final_model.txt, final_test_pred.parquet
"""
from __future__ import annotations

import itertools
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from common import CATEGORICAL, CFG, MAIN_FEATURES, MOD, REP, TAB, assert_no_leakage
from s03_aipw import load

FEATS = MAIN_FEATURES + ["eassist"]
NUM = ["year", "month", "hour", "eassist"]
LOCK = REP / "TEST_LOCK.json"


def to_cat(X: pd.DataFrame, levels: dict | None = None):
    X = X.copy()
    levels = levels or {c: sorted(X[c].astype(str).unique()) for c in X if c not in NUM}
    for c in levels:
        X[c] = pd.Categorical(X[c].astype(str), categories=levels[c])  # unseen -> NaN
    return X, levels


def calib(y, p):
    lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    m = LogisticRegression(C=1e9, max_iter=1000).fit(lp[:, None], y)
    slope = m.coef_[0, 0]
    # calibration-in-the-large: observed minus mean predicted on log-odds scale
    citl = np.log(y.mean() / (1 - y.mean())) - np.log(p.mean() / (1 - p.mean()))
    return slope, citl


def metrics(y, p) -> dict:
    s, c = calib(y, p)
    return {"n": len(y), "events": int(y.sum()), "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "cal_slope": s, "cal_in_large": c, "mean_pred_pct": 100 * p.mean(), "obs_pct": 100 * y.mean()}


def logit_fit(Xtr, ytr, Xev):
    cats = [c for c in Xtr if c not in NUM]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True)
    A = sparse.hstack([enc.fit_transform(Xtr[cats].astype(str)), sparse.csr_matrix(Xtr[NUM].to_numpy(float))]).tocsr()
    mu, sd = Xtr[NUM].mean().to_numpy(), Xtr[NUM].std().to_numpy()
    A = sparse.hstack([enc.transform(Xtr[cats].astype(str)), sparse.csr_matrix((Xtr[NUM].to_numpy(float) - mu) / sd)]).tocsr()
    B = sparse.hstack([enc.transform(Xev[cats].astype(str)), sparse.csr_matrix((Xev[NUM].to_numpy(float) - mu) / sd)]).tocsr()
    m = LogisticRegression(C=1.0, max_iter=5000).fit(A, ytr)
    return m.predict_proba(B)[:, 1]


def main() -> None:
    assert not LOCK.exists(), "Test year already evaluated; refusing to run again (see TEST_LOCK.json)."
    r = load()
    assert_no_leakage(MAIN_FEATURES)
    sp = CFG["split"]
    tr, va, te = (r[r.year.isin(sp[k])].reset_index(drop=True) for k in ("train", "valid", "test"))
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not set(a.crash_id) & set(b.crash_id)
    assert tr.year.max() < va.year.min() < te.year.min()

    Xtr, lev = to_cat(tr[FEATS]); Xva, _ = to_cat(va[FEATS], lev)
    rows = []
    # logistic regression
    rows.append({"model": "logistic", "params": "C=1", **metrics(va.y.to_numpy(), logit_fit(tr[FEATS], tr.y, va[FEATS]))})
    # LightGBM grid with early stopping on validation
    g = CFG["lgbm_predict_grid"]
    best = None
    for lr, nl, mcs in itertools.product(g["learning_rate"], g["num_leaves"], g["min_child_samples"]):
        m = lgb.LGBMClassifier(n_estimators=5000, learning_rate=lr, num_leaves=nl, min_child_samples=mcs,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                               random_state=CFG["seed"], verbose=-1)
        m.fit(Xtr, tr.y, eval_set=[(Xva, va.y)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        p = m.predict_proba(Xva)[:, 1]
        res = {"model": "lightgbm", "params": f"lr={lr},leaves={nl},mcs={mcs},iters={m.best_iteration_}", **metrics(va.y.to_numpy(), p)}
        rows.append(res)
        if best is None or res["log_loss"] < best[0]:
            best = (res["log_loss"], dict(learning_rate=lr, num_leaves=nl, min_child_samples=mcs, n_estimators=m.best_iteration_))
    # CatBoost
    cb = CFG["catboost_predict"]
    cat_idx = [i for i, c in enumerate(FEATS) if c not in NUM]
    to_str = lambda X: X.assign(**{c: X[c].astype(str) for c in X if c not in NUM})
    m = CatBoostClassifier(iterations=cb["iterations"], learning_rate=cb["learning_rate"], depth=cb["depth"],
                           random_seed=CFG["seed"], verbose=0, cat_features=cat_idx, thread_count=-1)
    m.fit(to_str(tr[FEATS]), tr.y, eval_set=(to_str(va[FEATS]), va.y), early_stopping_rounds=cb["early_stopping_rounds"])
    rows.append({"model": "catboost", "params": f"iters={m.get_best_iteration()}",
                 **metrics(va.y.to_numpy(), m.predict_proba(to_str(va[FEATS]))[:, 1])})
    sel = pd.DataFrame(rows)
    sel.to_csv(TAB / "T10_model_selection.csv", index=False)
    print(sel[["model", "params", "log_loss", "pr_auc", "roc_auc", "brier", "cal_slope"]].round(4).to_string(index=False))

    winner = sel.loc[sel["log_loss"].idxmin()]
    print("selected:", winner["model"], winner["params"])

    # refit on 2019-2024 and evaluate 2025 once
    full = pd.concat([tr, va], ignore_index=True)
    Xf, levf = to_cat(full[FEATS]); Xte, _ = to_cat(te[FEATS], levf)
    if winner["model"] == "lightgbm":
        fm = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                random_state=CFG["seed"], verbose=-1, **best[1]).fit(Xf, full.y)
        pte = fm.predict_proba(Xte)[:, 1]
        fm.booster_.save_model(str(MOD / "final_model.txt"))
    elif winner["model"] == "logistic":
        pte = logit_fit(full[FEATS], full.y, te[FEATS])
    else:
        fm = CatBoostClassifier(iterations=int(m.get_best_iteration() * 1.1) + 1, learning_rate=cb["learning_rate"],
                                depth=cb["depth"], random_seed=CFG["seed"], verbose=0, cat_features=cat_idx)
        fm.fit(to_str(full[FEATS]), full.y)
        pte = fm.predict_proba(to_str(te[FEATS]))[:, 1]
        fm.save_model(str(MOD / "final_model.cbm"))
    # always also keep a LightGBM explanation model refit on 2019-2024 with the best grid settings
    xm = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                            random_state=CFG["seed"], verbose=-1, **best[1]).fit(Xf, full.y)
    xm.booster_.save_model(str(MOD / "explain_lgbm.txt"))
    pd.to_pickle(levf, MOD / "explain_levels.pkl")
    p_x = xm.predict_proba(Xte)[:, 1]

    test = metrics(te.y.to_numpy(), pte)
    test_x = metrics(te.y.to_numpy(), p_x)
    out = pd.DataFrame([{"model": f"{winner['model']} (selected)", **test}, {"model": "lightgbm (explanation model)", **test_x}])
    out.to_csv(TAB / "T11_test_metrics.csv", index=False)
    te.assign(p=pte, p_lgbm=p_x)[["crash_id", "year", "eassist", "age_band", "cp_group", "y", "p", "p_lgbm"]].to_parquet(
        MOD / "final_test_pred.parquet")
    grp = []
    for var in ("eassist", "age_band"):
        for lev_, d in te.assign(p=pte).groupby(var):
            if d.y.sum() >= 10:
                grp.append({"group": var, "level": lev_, **metrics(d.y.to_numpy(), d.p.to_numpy())})
    pd.DataFrame(grp).to_csv(TAB / "T11b_test_by_group.csv", index=False)
    LOCK.write_text(json.dumps({"evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selected": winner["model"],
                                "params": winner["params"], "test_years": sp["test"],
                                "metrics": {k: float(v) for k, v in test.items()}}, indent=1))
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
