"""Step 08: spatial description.

- Prefecture-level AIPW risk difference (from the main cross-fitted nuisance; pseudo-outcome means),
  empirical-Bayes shrunk toward the national estimate for mapping.
- Moran's I (k = 4 nearest prefecture centroids, row-standardized, 9,999 permutations).
- Outputs: T16_prefecture.csv, T16b_moran.csv, data/processed/pref_geo.gpkg, fatal_points.parquet
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from esda.moran import Moran
from libpysal.weights import KNN

from common import MOD, PROC, RAW, TAB
from s03_aipw import load

POLICE_TO_JIS = {**{c: 1 for c in range(10, 15)}, 20: 2, 21: 3, 22: 4, 23: 5, 24: 6, 25: 7, 30: 13,
                 40: 8, 41: 9, 42: 10, 43: 11, 44: 12, 45: 14, 46: 15, 47: 19, 48: 20, 49: 22,
                 50: 16, 51: 17, 52: 18, 53: 21, 54: 23, 55: 24, 60: 25, 61: 26, 62: 27, 63: 28, 64: 29, 65: 30,
                 70: 31, 71: 32, 72: 33, 73: 34, 74: 35, 80: 36, 81: 37, 82: 38, 83: 39,
                 90: 40, 91: 41, 92: 42, 93: 43, 94: 44, 95: 45, 96: 46, 97: 47}


def main() -> None:
    r = load()
    nu = pd.read_parquet(MOD / "aipw_main_nuisance.parquet")
    keep = nu["e"].between(0.01, 0.99).to_numpy()
    T, Y = r["eassist"].to_numpy(), r["y"].to_numpy()
    e, m0, m1 = nu["e"].to_numpy(), nu["mu0"].to_numpy(), nu["mu1"].to_numpy()
    psi = m1 - m0 + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e)
    r["jis"] = r["pref"].astype(int).map(POLICE_TO_JIS)
    assert r["jis"].notna().all()
    d = r.assign(psi=psi)[keep]
    g = d.groupby("jis")
    pref = pd.DataFrame({
        "n": g.size(), "n_eassist": g["eassist"].sum(), "deaths": g["y"].sum(),
        "rd": g["psi"].mean(),
        "se": g.apply(lambda x: (x.groupby("crash_id")["psi"].sum() - x["psi"].mean() * x.groupby("crash_id").size()).pow(2).sum() ** 0.5 / len(x)),
    })
    allr = r.groupby("jis").agg(eassist_share=("eassist", "mean"),
                                eassist_deaths=("y", lambda s: int(s[r.loc[s.index, "eassist"] == 1].sum())))
    pref = pref.join(allr)
    # empirical Bayes (normal-normal, method of moments)
    mu = np.average(pref.rd, weights=1 / pref.se ** 2)
    tau2 = max(0.0, np.var(pref.rd, ddof=1) - np.mean(pref.se ** 2))
    pref["rd_eb"] = mu + tau2 / (tau2 + pref.se ** 2) * (pref.rd - mu)
    pref["tau"] = np.sqrt(tau2)
    pref[["rd", "se", "rd_eb"]] *= 100  # percentage points
    gdf = gpd.read_file(RAW / "geo" / "jpn_adm1.geojson")
    gdf["jis"] = gdf["shapeISO"].str[3:].astype(int)
    gdf = gdf.merge(pref.reset_index(), on="jis", how="left")
    assert gdf["n"].notna().all() and len(gdf) == 47
    gdf.to_file(PROC / "pref_geo.gpkg", driver="GPKG")
    pref.reset_index().merge(gdf[["jis", "shapeName"]], on="jis").to_csv(TAB / "T16_prefecture.csv", index=False)

    cent = gdf.to_crs(6677).centroid
    w = KNN.from_array(np.c_[cent.x, cent.y], k=4)
    w.transform = "r"
    res = []
    for var in ("rd_eb", "eassist_share"):
        m = Moran(gdf[var].to_numpy(), w, permutations=9999)
        res.append({"variable": var, "moran_I": m.I, "p_sim": m.p_sim, "z_sim": m.z_sim})
    pd.DataFrame(res).to_csv(TAB / "T16b_moran.csv", index=False)
    print(pd.DataFrame(res).round(4))
    print(pref.sort_values("rd_eb", ascending=False)[["n_eassist", "eassist_deaths", "rd", "se", "rd_eb", "eassist_share"]].round(3).head(10))
    print("national mu", round(100 * mu, 3), "tau", round(100 * np.sqrt(tau2), 3))

    # 8-region AIPW (prefecture estimates are too unstable after trimming; see PROTOCOL amendment)
    from s03_aipw import aipw
    region = pd.cut(r["jis"], [0, 1, 7, 14, 23, 30, 35, 39, 47],
                    labels=["Hokkaido", "Tohoku", "Kanto", "Chubu", "Kinki", "Chugoku", "Shikoku", "Kyushu-Okinawa"])
    reg = []
    for lev in region.cat.categories:
        idx = region == lev
        res = aipw(r[idx].reset_index(drop=True), nu[idx.to_numpy()].reset_index(drop=True))
        reg.append({"region": lev, **res})
    reg = pd.DataFrame(reg)
    reg.to_csv(TAB / "T16c_region_aipw.csv", index=False)
    print(reg[["region", "n", "n_treated", "deaths", "risk_eassist_pct", "risk_conv_pct", "ate_rd_pp",
               "ate_rd_lo", "ate_rd_hi", "ate_rr", "ate_rr_lo", "ate_rr_hi"]].round(3).to_string(index=False))

    pts = r[(r.y == 1)][["eassist", "age_band", "lat", "lon", "year", "cp_group"]].dropna(subset=["lat"])
    pts.to_parquet(PROC / "fatal_points.parquet")


if __name__ == "__main__":
    main()
