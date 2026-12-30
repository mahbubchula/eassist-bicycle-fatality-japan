"""Step 10: extra descriptive/effect tables used by the figures.

T17_cell_aipw.csv   AIPW risk difference and ratio by rider age group x crash type (main nuisance)
T19_hour_type.csv   crude fatality by hour band x bicycle type
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import MOD, TAB
from s03_aipw import aipw, load

AGE3 = {"0-24": "<45", "25-34": "<45", "35-44": "<45", "45-54": "45-64", "55-64": "45-64", "65-74": "65-74", "75+": "75+"}


def ctx(r):
    cg = r["cp_group"]
    return pd.Series(np.select(
        [cg.eq("none_object"), cg.isin(["car", "light_car"]), cg.isin(["light_truck", "small_truck"]),
         cg.isin(["large_truck", "bus"])],
        ["Single bicycle", "Car", "Small/light truck", "Large truck/bus"], "Other party"), index=r.index)


def main():
    r = load()
    nu = pd.read_parquet(MOD / "aipw_main_nuisance.parquet")
    r["age3"] = r["age_band"].map(AGE3)
    r["ctx"] = ctx(r)
    rows = []
    for (a, c), idx in r.groupby(["age3", "ctx"]).groups.items():
        sub = r.loc[idx].reset_index(drop=True)
        n1 = sub["eassist"].sum()
        res = aipw(sub, nu.loc[idx].reset_index(drop=True))
        rows.append({"age3": a, "ctx": c, **res, "n_eassist_all": int(n1)})
    pd.DataFrame(rows).to_csv(TAB / "T17_cell_aipw.csv", index=False)
    r["hour_band"] = pd.cut(r["hour"], [-1, 5, 8, 11, 14, 17, 20, 23],
                            labels=["0-5", "6-8", "9-11", "12-14", "15-17", "18-20", "21-23"])
    h = r.groupby(["hour_band", "eassist"], observed=True)["y"].agg(n="size", deaths="sum").reset_index()
    h.to_csv(TAB / "T19_hour_type.csv", index=False)
    print(pd.DataFrame(rows)[["age3", "ctx", "n_treated", "deaths", "ate_rd_pp", "ate_rr"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
