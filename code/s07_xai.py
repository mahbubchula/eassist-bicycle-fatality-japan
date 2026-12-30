"""Step 07 (RQ2): explainable ML on the LightGBM explanation model (refit 2019-2024).

SHAP values are computed with LightGBM's native TreeSHAP (pred_contrib), which handles native
categorical splits exactly. Explanations are computed on a random sample of 2019-2025 involvements
plus all deaths (deaths up-weighted back in summaries via sampling weights).
Outputs: T13_shap_global.csv, T14_eassist_shap_by_context.csv, T15_shap_interaction_age.csv,
         outputs/models/shap_sample.parquet
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import CFG, MAIN_FEATURES, MOD, TAB
from s03_aipw import load
from s05_predict import FEATS, to_cat

RNG = np.random.default_rng(CFG["seed"])


def main() -> None:
    r = load()
    booster = lgb.Booster(model_file=str(MOD / "explain_lgbm.txt"))
    lev = pd.read_pickle(MOD / "explain_levels.pkl")
    deaths = r[r.y == 1]
    alive = r[r.y == 0].sample(n=120_000, random_state=CFG["seed"])
    s = pd.concat([deaths, alive]).reset_index(drop=True)
    s["w"] = np.where(s.y == 1, 1.0, (r.y == 0).sum() / len(alive))
    X, _ = to_cat(s[FEATS], lev)
    contrib = booster.predict(X, pred_contrib=True)
    sh = pd.DataFrame(contrib[:, :-1], columns=FEATS)
    sh["_base"] = contrib[:, -1]
    s["p"] = booster.predict(X)

    glob = (sh[FEATS].abs().mul(s["w"], axis=0).sum() / s["w"].sum()).sort_values(ascending=False)
    glob.rename("mean_abs_shap_logodds").to_csv(TAB / "T13_shap_global.csv")
    print(glob.round(4).head(15))

    # e-assist SHAP contribution (log-odds) among e-assist riders, by context
    s["shap_eassist"] = sh["eassist"].values
    e = s[s.eassist == 1]
    rows = []
    s["speed_grp"] = s["cp_speed_limit"].map({1: "<=30", 2: "<=30", 3: "40", 4: "50", 5: "60+", 6: "60+", 7: "60+", 8: "60+"}).fillna("none/unsigned")
    e = s[s.eassist == 1]
    for var in ["age_band", "cp_group", "speed_grp", "light", "terrain", "crash_class", "road_shape", "alignment"]:
        for lev_, d in e.groupby(var):
            if len(d) < 150:
                continue
            w = d["w"]
            rows.append({"variable": var, "level": lev_, "n": len(d),
                         "mean_shap_eassist": np.average(d.shap_eassist, weights=w),
                         "odds_multiplier": float(np.exp(np.average(d.shap_eassist, weights=w))),
                         "q25": d.shap_eassist.quantile(.25), "q75": d.shap_eassist.quantile(.75)})
    pd.DataFrame(rows).to_csv(TAB / "T14_eassist_shap_by_context.csv", index=False)

    # interaction check: model-implied death probability, e-assist on vs off, by age band (others held as observed)
    X1, X0 = X.copy(), X.copy()
    X1["eassist"], X0["eassist"] = 1, 0
    s["p1"], s["p0"] = booster.predict(X1), booster.predict(X0)
    ia = s.groupby("age_band").apply(lambda d: pd.Series({
        "p_eassist_pct": 100 * np.average(d.p1, weights=d.w), "p_conv_pct": 100 * np.average(d.p0, weights=d.w)}))
    ia["ratio"] = ia.p_eassist_pct / ia.p_conv_pct
    ia["diff_pp"] = ia.p_eassist_pct - ia.p_conv_pct
    ia.to_csv(TAB / "T15_model_contrast_by_age.csv")
    print(ia.round(3))
    keep = ["crash_id", "year", "eassist", "y", "w", "p", "p1", "p0", "age_band", "dow", "road_shape", "alignment", "weather", "surface", "cp_group", "lat", "lon", "speed_grp",
            "light", "terrain", "hour", "crash_class"]
    out = pd.concat([s[keep], sh.add_prefix("shap_")], axis=1)
    out.to_parquet(MOD / "shap_sample.parquet")


if __name__ == "__main__":
    main()
