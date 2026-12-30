"""Step 03: doubly robust (cross-fitted AIPW) effect of e-assist vs conventional bicycle on rider death.

Main run + protocol sensitivity runs. Influence-function variances are clustered by crash.
Outputs: outputs/tables/T03_effects.csv, T04_subgroups.csv, outputs/models/aipw_main_nuisance.parquet
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from common import CATEGORICAL, CFG, MAIN_FEATURES, MOD, PROC, TAB, assert_no_leakage

RARE_CP = {"other_light", "escooter", "special", "train_tram", "other"}


def load() -> pd.DataFrame:
    r = pd.read_parquet(PROC / "riders.parquet")
    r["cp_group"] = r["cp_group"].where(~r["cp_group"].isin(RARE_CP), "other")
    return r


def prep(r: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = r[feats].copy()
    for c in feats:
        if c in CATEGORICAL or c in ("rider_impact", "cp_impact", "rider_role_A", "cp_supportcar"):
            X[c] = X[c].astype(str).astype("category")
    return X


def fit_predict(kind: str, Xtr, ytr, Xte):
    if kind == "lgbm":
        m = lgb.LGBMClassifier(random_state=CFG["seed"], **CFG["lgbm_nuisance"])
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    # logistic nuisance: one-hot everything categorical, numeric as is
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    nums = [c for c in Xtr.columns if c not in cats]
    enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=True)
    from scipy.sparse import hstack, csr_matrix
    A = hstack([enc.fit_transform(Xtr[cats].astype(str)), csr_matrix(Xtr[nums].to_numpy(float))]).tocsr()
    B = hstack([enc.transform(Xte[cats].astype(str)), csr_matrix(Xte[nums].to_numpy(float))]).tocsr()
    m = LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs")
    m.fit(A, ytr)
    return m.predict_proba(B)[:, 1]


def cross_fit(r: pd.DataFrame, feats: list[str], kind: str = "lgbm") -> pd.DataFrame:
    assert_no_leakage([f for f in feats if f not in ALLOWED_EXTRA])
    X = prep(r, feats)
    T, Y = r["eassist"].to_numpy(), r["y"].to_numpy()
    g = r["crash_id"].to_numpy()
    strat = T * 2 + Y
    out = pd.DataFrame(index=r.index, columns=["e", "mu0", "mu1"], dtype=float)
    skf = StratifiedGroupKFold(n_splits=CFG["aipw"]["folds"], shuffle=True, random_state=CFG["seed"])
    for k, (tr, te) in enumerate(skf.split(X, strat, g)):
        assert not set(g[tr]) & set(g[te]), "crash shared across folds"
        out.iloc[te, 0] = fit_predict(kind, X.iloc[tr], T[tr], X.iloc[te])
        Xo_tr = X.iloc[tr].assign(T=T[tr])
        X1 = X.iloc[te].assign(T=1)
        X0 = X.iloc[te].assign(T=0)
        if kind == "lgbm":
            m = lgb.LGBMClassifier(random_state=CFG["seed"], **CFG["lgbm_nuisance"]).fit(Xo_tr, Y[tr])
            out.iloc[te, 2] = m.predict_proba(X1)[:, 1]
            out.iloc[te, 1] = m.predict_proba(X0)[:, 1]
        else:
            out.iloc[te, 2] = fit_predict(kind, Xo_tr, Y[tr], X1)
            out.iloc[te, 1] = fit_predict(kind, Xo_tr, Y[tr], X0)
        print(f"  fold {k + 1} done", flush=True)
    return out


def clustered_se(phi: np.ndarray, groups: np.ndarray) -> float:
    s = pd.Series(phi - phi.mean()).groupby(groups).sum().to_numpy()
    return float(np.sqrt((s ** 2).sum()) / len(phi))


def aipw(r: pd.DataFrame, nu: pd.DataFrame, trim=(0.01, 0.99)) -> dict:
    keep = nu["e"].between(*trim).to_numpy()
    T, Y = r["eassist"].to_numpy()[keep], r["y"].to_numpy()[keep]
    e, m0, m1 = (nu[c].to_numpy()[keep] for c in ("e", "mu0", "mu1"))
    g = r["crash_id"].to_numpy()[keep]
    p1 = m1 + T * (Y - m1) / e
    p0 = m0 + (1 - T) * (Y - m0) / (1 - e)
    E1, E0 = p1.mean(), p0.mean()
    z = stats.norm.ppf(0.975)
    rd_phi = p1 - p0
    se_rd = clustered_se(rd_phi, g)
    # log RR via delta method
    lrr_phi = (p1 - E1) / E1 - (p0 - E0) / E0
    se_lrr = clustered_se(lrr_phi, g)
    # ATT
    pt = T.mean()
    att_phi = (T * (Y - m0) - (1 - T) * e * (Y - m0) / (1 - e)) / pt
    att = att_phi.mean()
    se_att = clustered_se(att_phi - (T / pt) * att + att, g)
    rr = E1 / E0
    return {
        "n": int(keep.sum()), "n_trimmed": int((~keep).sum()), "n_treated": int(T.sum()), "deaths": int(Y.sum()),
        "risk_eassist_pct": 100 * E1, "risk_conv_pct": 100 * E0,
        "ate_rd_pp": 100 * rd_phi.mean(), "ate_rd_lo": 100 * (rd_phi.mean() - z * se_rd),
        "ate_rd_hi": 100 * (rd_phi.mean() + z * se_rd), "ate_rd_p": float(2 * stats.norm.sf(abs(rd_phi.mean() / se_rd))),
        "ate_rr": rr, "ate_rr_lo": rr * np.exp(-z * se_lrr), "ate_rr_hi": rr * np.exp(z * se_lrr),
        "att_rd_pp": 100 * att, "att_rd_lo": 100 * (att - z * se_att), "att_rd_hi": 100 * (att + z * se_att),
    }


def evalue(rr: float, lo: float) -> tuple[float, float]:
    f = lambda x: x + np.sqrt(x * (x - 1)) if x > 1 else 1.0
    return f(rr), f(lo)


ALLOWED_EXTRA = {"rider_role_A", "rider_impact", "cp_impact", "cp_supportcar"}

RUNS = {
    "main": dict(feats=MAIN_FEATURES),
    "s_a_role_impact": dict(feats=MAIN_FEATURES + ["rider_role_A", "rider_impact", "cp_impact"]),
    "s_b_no_counterpart": dict(feats=[f for f in MAIN_FEATURES if not f.startswith("cp_")]),
    # RQ3 total effect: no crash-configuration variables (counterpart, crash class, collision location)
    "rq3_total_effect": dict(feats=[f for f in MAIN_FEATURES
                                    if not f.startswith("cp_") and f not in ("crash_class", "collision_loc")]),
    "s_c_excl_2020_2021": dict(feats=MAIN_FEATURES, filt=lambda r: ~r["year"].isin([2020, 2021])),
    "s_f_logistic_nuisance": dict(feats=MAIN_FEATURES, kind="logit"),
    "s_g_2022_2025_supportcar": dict(feats=MAIN_FEATURES + ["cp_supportcar"], filt=lambda r: r["year"] >= 2022),
}


def subgroup_table(r: pd.DataFrame, nu: pd.DataFrame) -> pd.DataFrame:
    rows = []
    r = r.copy()
    r["speed_grp"] = r["cp_speed_limit"].map(
        {1: "<=30", 2: "<=30", 3: "40", 4: "50", 5: "60+", 6: "60+", 7: "60+", 8: "60+", 11: "60+", 12: "60+"}
    ).fillna("none/unsigned")
    r["light_grp"] = r["light"].map({12: "day", 11: "twilight", 13: "twilight", 21: "twilight", 23: "twilight", 22: "night"})
    r["terrain_grp"] = r["terrain"].map({1: "urban dense", 2: "urban other", 3: "non-urban"})
    r["crash_grp"] = np.where(r["cp_group"] == "none_object", "single bicycle",
                     np.where(r["cp_group"].isin(["bicycle", "eassist", "pedestrian"]), "with bicycle/pedestrian",
                              "with motor vehicle"))
    r["period"] = np.where(r["year"] <= 2021, "2019-2021", "2022-2025")
    r["sex_age"] = r["age_band"]
    for var in ["age_band", "crash_grp", "cp_group", "speed_grp", "light_grp", "terrain_grp", "period"]:
        for lev, idx in r.groupby(var).groups.items():
            sub = r.loc[idx]
            if sub["eassist"].sum() < 200 or sub["y"].sum() < 20:
                continue
            res = aipw(sub, nu.loc[idx])
            rows.append({"variable": var, "level": lev, **res})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    a = ap.parse_args()
    r_all = load()
    results = []
    for name in a.runs:
        spec = RUNS[name]
        r = r_all[spec["filt"](r_all)].reset_index(drop=True) if "filt" in spec else r_all
        print(f"== {name}: n={len(r)}", flush=True)
        nu = cross_fit(r, spec["feats"], spec.get("kind", "lgbm"))
        res = aipw(r, nu)
        res["ev_point"], res["ev_ci"] = evalue(res["ate_rr"], res["ate_rr_lo"])
        results.append({"run": name, **res})
        if name == "main":
            nu.assign(crash_id=r["crash_id"].values, eassist=r["eassist"].values, y=r["y"].values).to_parquet(
                MOD / "aipw_main_nuisance.parquet")
            res5 = aipw(r, nu, tuple(CFG["aipw"]["trim_sensitivity"]))
            res5["ev_point"], res5["ev_ci"] = evalue(res5["ate_rr"], res5["ate_rr_lo"])
            results.append({"run": "s_e_trim_05_95", **res5})
            sg = subgroup_table(r, nu)
            sg.to_csv(TAB / "T04_subgroups.csv", index=False)
            # overlap summary
            ov = nu.assign(T=r["eassist"].values).groupby("T")["e"].describe(percentiles=[.01, .05, .5, .95, .99])
            ov.to_csv(TAB / "T03b_propensity_overlap.csv")
        print(json.dumps(results[-1], indent=1, default=float), flush=True)
    out = pd.DataFrame(results)
    path = TAB / "T03_effects.csv"
    if path.exists() and set(a.runs) != set(RUNS):
        old = pd.read_csv(path)
        out = pd.concat([old[~old["run"].isin(out["run"])], out], ignore_index=True)
    out.to_csv(path, index=False)
    print(out[["run", "n", "risk_eassist_pct", "risk_conv_pct", "ate_rd_pp", "ate_rd_lo", "ate_rd_hi",
               "ate_rr", "ate_rr_lo", "ate_rr_hi", "att_rd_pp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
