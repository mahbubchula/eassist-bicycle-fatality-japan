"""Shared paths, code maps and leakage guards for P7."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
REP = ROOT / "outputs" / "reports"
MOD = ROOT / "outputs" / "models"
for _p in (PROC, TAB, FIG, REP, MOD):
    _p.mkdir(parents=True, exist_ok=True)

CFG = yaml.safe_load(open(ROOT / "configs" / "p7.yaml"))

# Party type (当事者種別) -> counterpart group
def counterpart_group(code: int) -> str:
    if code in (0, 75, 76):
        return "none_object"
    if code == 61:
        return "pedestrian"
    if code == 51:
        return "bicycle"
    if code == 52:
        return "eassist"
    if code == 59:
        return "other_light"
    if code == 43:
        return "escooter"
    if code == 36:
        return "moped"
    if 31 <= code <= 35:
        return "motorcycle"
    if code in (3, 5, 7):
        return "car"
    if code == 4:
        return "light_car"
    if code in (1, 2):
        return "bus"
    if code == 14:
        return "light_truck"
    if code in (13, 17):
        return "small_truck"
    if code in (11, 12):
        return "large_truck"
    if 21 <= code <= 24:
        return "special"
    if code in (41, 42):
        return "train_tram"
    return "other"


AGE_LABEL = {1: "0-24", 25: "25-34", 35: "35-44", 45: "45-54", 55: "55-64", 65: "65-74", 75: "75+", 0: "unknown"}

# Columns that must never enter a feature matrix (outcome-derived or post-crash).
FORBIDDEN = {
    "y", "rider_injury", "crash_severity", "n_dead", "n_injured", "cp_injury",
    "rider_damage", "cp_damage", "cp_airbag", "cp_side_airbag",
}
# Held out of the main set; sensitivity analyses only.
SENSITIVITY_ONLY = {"rider_role_A", "rider_impact", "cp_impact"}

MAIN_FEATURES = [
    "age_band", "rider_stop_sign", "rider_stop_mark",
    "cp_group", "cp_age_band", "cp_use", "cp_speed_limit", "cp_stop_sign", "cp_stop_mark",
    "crash_class", "collision_loc",
    "terrain", "road_shape", "carriage_width", "alignment", "median", "footway_sep", "signal", "zone30",
    "weather", "surface", "light",
    "year", "month", "dow", "holiday", "hour", "pref",
]
CATEGORICAL = [c for c in MAIN_FEATURES if c not in ("year", "month", "hour")]


def assert_no_leakage(cols) -> None:
    bad = set(cols) & (FORBIDDEN | SENSITIVITY_ONLY)
    assert not bad, f"forbidden columns in feature matrix: {bad}"
