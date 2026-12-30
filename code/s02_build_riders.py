"""Step 02: build the rider-involvement dataset (one row per bicycle or e-assist party A/B).

Inputs : data/raw/<year>/honhyo_<year>.csv (cp932)
Outputs: data/processed/crashes.parquet  (all crashes, harmonized core fields + decoded coordinates)
         data/processed/riders.parquet   (analysis sample)
         outputs/tables/T01_sample_flow.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import AGE_LABEL, CFG, PROC, RAW, TAB, counterpart_group

S = "　　"
CORE = {
    "都道府県コード": "pref", "警察署等コード": "station", "本票番号": "record",
    "事故内容": "crash_severity", "死者数": "n_dead", "負傷者数": "n_injured",
    "市区町村コード": "municipality",
    f"発生日時{S}年": "yy", f"発生日時{S}月": "month", f"発生日時{S}日": "day",
    f"発生日時{S}時": "hour", f"発生日時{S}分": "minute",
    "昼夜": "light", "天候": "weather", "地形": "terrain", "路面状態": "surface",
    "道路形状": "road_shape", "信号機": "signal", "車道幅員": "carriage_width", "道路線形": "alignment",
    "衝突地点": "collision_loc", "ゾーン規制": "zone30", "中央分離帯施設等": "median",
    "歩車道区分": "footway_sep", "事故類型": "crash_class",
    "地点　緯度（北緯）": "lat_raw", "地点　経度（東経）": "lon_raw",
    "曜日(発生年月日)": "dow", "祝日(発生年月日)": "holiday",
}
PARTY = {  # suffix (当事者A)/(当事者B)
    "一時停止規制　標識": "stop_sign", "一時停止規制　表示": "stop_mark",
    "年齢": "age", "当事者種別": "ptype", "用途別": "use",
    "速度規制（指定のみ）": "speed_limit", "車両の衝突部位": "impact",
    "車両の損壊程度": "damage", "エアバッグの装備": "airbag", "サイドエアバッグの装備": "side_airbag",
    "人身損傷程度": "injury",
}
EXTRA_2022 = {"サポカー": "supportcar"}


def dms_to_deg(v: pd.Series, deg_digits: int) -> pd.Series:
    """Packed DMS (e.g. 430607590 = 43 deg 06 min 07.590 sec) -> decimal degrees."""
    s = pd.to_numeric(v, errors="coerce")
    deg = np.floor(s / 10 ** 7)
    rest = s - deg * 10 ** 7
    mins = np.floor(rest / 10 ** 5)
    secs = (rest - mins * 10 ** 5) / 1000.0
    out = deg + mins / 60 + secs / 3600
    return out.where((mins < 60) & (secs < 60))


def load_year(y: int) -> pd.DataFrame:
    d = pd.read_csv(RAW / str(y) / f"honhyo_{y}.csv", encoding="cp932", low_memory=False)
    cols = {k: v for k, v in CORE.items()}
    for jp, en in PARTY.items():
        cols[f"{jp}（当事者A）"] = f"A_{en}"
        cols[f"{jp}（当事者B）"] = f"B_{en}"
    if y >= 2022:
        for jp, en in EXTRA_2022.items():
            cols[f"{jp}（当事者A）"] = f"A_{en}"
            cols[f"{jp}（当事者B）"] = f"B_{en}"
    missing = [c for c in cols if c not in d.columns]
    assert not missing, (y, missing)
    d = d[list(cols)].rename(columns=cols)
    d["year"] = y
    d["crash_id"] = (str(y) + "_" + d["pref"].astype(str) + "_" + d["station"].astype(str)
                     + "_" + d["record"].astype(str))
    d["lat"] = dms_to_deg(d["lat_raw"], 2)
    d["lon"] = dms_to_deg(d["lon_raw"], 3)
    ok = d["lat"].between(20, 46) & d["lon"].between(122, 154)
    d.loc[~ok, ["lat", "lon"]] = np.nan
    return d


def main() -> None:
    crashes = pd.concat([load_year(y) for y in CFG["years"]], ignore_index=True)
    assert crashes["crash_id"].is_unique, "crash key not unique"
    crashes.to_parquet(PROC / "crashes.parquet", index=False)

    flow = [("Police-recorded injury crashes, 2019-2025", len(crashes), None)]
    rows = []
    for me, other in (("A", "B"), ("B", "A")):
        m = crashes[f"{me}_ptype"].isin([51, 52])
        sub = crashes.loc[m].copy()
        r = pd.DataFrame({
            "crash_id": sub["crash_id"], "year": sub["year"], "rider_role_A": int(me == "A"),
            "eassist": (sub[f"{me}_ptype"] == 52).astype(int),
            "rider_injury": sub[f"{me}_injury"], "age_code": sub[f"{me}_age"],
            "rider_stop_sign": sub[f"{me}_stop_sign"], "rider_stop_mark": sub[f"{me}_stop_mark"],
            "rider_impact": sub[f"{me}_impact"],
            "cp_ptype": sub[f"{other}_ptype"], "cp_age_code": sub[f"{other}_age"],
            "cp_use": sub[f"{other}_use"], "cp_speed_limit": sub[f"{other}_speed_limit"],
            "cp_stop_sign": sub[f"{other}_stop_sign"], "cp_stop_mark": sub[f"{other}_stop_mark"],
            "cp_impact": sub[f"{other}_impact"], "cp_injury": sub[f"{other}_injury"],
            "cp_supportcar": sub.get(f"{other}_supportcar"),
        })
        for c in ["crash_class", "collision_loc", "terrain", "road_shape", "carriage_width", "alignment",
                  "median", "footway_sep", "signal", "zone30", "weather", "surface", "light",
                  "month", "dow", "holiday", "hour", "pref", "municipality", "lat", "lon",
                  "crash_severity"]:
            r[c] = sub[c].values
        rows.append(r)
    riders = pd.concat(rows, ignore_index=True)
    flow.append(("Rider involvements (party A or B, bicycle or e-assist)", len(riders), riders["crash_id"].nunique()))

    riders = riders[riders["rider_injury"].isin([1, 2, 4])]
    flow.append(("  with valid rider injury code (1, 2 or 4)", len(riders), riders["crash_id"].nunique()))
    riders = riders[riders["age_code"].isin([1, 25, 35, 45, 55, 65, 75])]
    flow.append(("  with known rider age band (analysis sample)", len(riders), riders["crash_id"].nunique()))

    riders["y"] = (riders["rider_injury"] == 1).astype(int)
    riders["age_band"] = riders["age_code"].map(AGE_LABEL)
    riders["cp_age_band"] = riders["cp_age_code"].map(AGE_LABEL).fillna("unknown")
    riders["cp_group"] = riders["cp_ptype"].map(counterpart_group)
    riders["hour"] = pd.to_numeric(riders["hour"], errors="coerce").clip(0, 23)
    riders = riders.reset_index(drop=True)
    riders.to_parquet(PROC / "riders.parquet", index=False)

    ft = pd.DataFrame(flow, columns=["step", "rows", "crashes"])
    ft.to_csv(TAB / "T01_sample_flow.csv", index=False)
    print(ft.to_string(index=False))
    print(riders.groupby(["year", "eassist"])["y"].agg(["size", "sum", "mean"]).unstack())
    print("coord valid share", riders[["lat", "lon"]].notna().all(axis=1).mean().round(4),
          "lat range", riders.lat.min(), riders.lat.max(), "lon range", riders.lon.min(), riders.lon.max())


if __name__ == "__main__":
    main()
