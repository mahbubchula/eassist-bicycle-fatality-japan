"""Step 06: descriptive tables.

T02_sample_by_type.csv   characteristics by bicycle type (column %)
T02b_year_type.csv       involvements, deaths, crude fatality by year and type
T12_config_agestd.csv    crash configuration composition by type, directly age-standardized
                         to the conventional-rider age distribution (RQ3 descriptive)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import TAB
from s03_aipw import load

LABELS = {
    "terrain": {1: "Urban, densely inhabited", 2: "Urban, other", 3: "Non-urban"},
    "light": {12: "Day", 11: "Dawn (day)", 13: "Dusk (day)", 21: "Dusk (night)", 22: "Night", 23: "Dawn (night)"},
    "weather": {1: "Clear", 2: "Cloudy", 3: "Rain", 4: "Fog", 5: "Snow"},
    "surface": {1: "Paved, dry", 2: "Paved, wet", 3: "Paved, frozen", 4: "Paved, snow", 5: "Unpaved"},
}


def config(r: pd.DataFrame) -> pd.Series:
    cg = r["cp_group"]
    return pd.Series(np.select(
        [cg.eq("none_object"), cg.isin(["large_truck"]), cg.isin(["small_truck", "light_truck"]), cg.isin(["bus"]),
         cg.isin(["car", "light_car"]), cg.isin(["motorcycle", "moped"]), cg.isin(["bicycle", "eassist"]),
         cg.eq("pedestrian")],
        ["Single bicycle", "Large or medium truck", "Small or light truck", "Bus", "Car (incl. light car)",
         "Motorcycle or moped", "Bicycle", "Pedestrian"], "Other"), index=r.index)


def main() -> None:
    r = load()
    r["config"] = config(r)
    rows = []
    for var in ["age_band", "config", "terrain", "light", "weather", "surface"]:
        ct = pd.crosstab(r[var], r["eassist"], normalize="columns") * 100
        for lev, v in ct.iterrows():
            rows.append({"variable": var, "level": LABELS.get(var, {}).get(lev, lev),
                         "conventional_pct": v.get(0), "eassist_pct": v.get(1)})
    pd.DataFrame(rows).to_csv(TAB / "T02_sample_by_type.csv", index=False)

    yt = r.groupby(["year", "eassist"])["y"].agg(involvements="size", deaths="sum").reset_index()
    yt["fatality_pct"] = 100 * yt.deaths / yt.involvements
    yt.to_csv(TAB / "T02b_year_type.csv", index=False)

    # direct age standardization of crash configuration (standard = conventional riders' age distribution)
    std = r[r.eassist == 0]["age_band"].value_counts(normalize=True)
    out = []
    for t in (0, 1):
        d = r[r.eassist == t]
        within = pd.crosstab(d["config"], d["age_band"], normalize="columns")
        share = (within * std.reindex(within.columns)).sum(axis=1) * 100
        fat = d.groupby(["config", "age_band"])["y"].mean().unstack()
        fat_std = (fat * std.reindex(fat.columns)).sum(axis=1) * 100
        for c in share.index:
            out.append({"eassist": t, "config": c, "share_agestd_pct": share[c], "fatality_agestd_pct": fat_std.get(c),
                        "n": int((d["config"] == c).sum()), "deaths": int(d.loc[d["config"] == c, "y"].sum())})
    o = pd.DataFrame(out)
    o.to_csv(TAB / "T12_config_agestd.csv", index=False)
    print(o.pivot(index="config", columns="eassist", values=["share_agestd_pct", "fatality_agestd_pct"]).round(2))
    print(yt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
