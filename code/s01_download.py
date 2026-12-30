"""Step 01: download the National Police Agency (Japan) traffic-accident open data, 2019-2025.

Files per year: honhyo (main record, one row per crash), hojuhyo (supplementary, per party),
kosokuhyo (expressway), codebook and file definition. A SHA-256 manifest is written so the
analysis can be reproduced against identical inputs.

Licence: Public Data License 1.0 (compatible with CC BY 4.0). Also downloads the geoBoundaries
ADM1 prefecture boundaries for Japan (CC BY 4.0).
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://www.npa.go.jp/publications/statistics/koutsuu/opendata"
YEARS = range(2019, 2026)
GEO_URL = ("https://github.com/wmgeolab/geoBoundaries/raw/main/releaseData/gbOpen/JPN/ADM1/"
           "geoBoundaries-JPN-ADM1_simplified.geojson")


def files_for(year: int) -> list[str]:
    names = [f"honhyo_{year}.csv", f"hojuhyo_{year}.csv", f"kosokuhyo_{year}.csv"]
    names.append(f"codebook_{year}.pdf")
    if year >= 2023:
        names.append(f"codebook_{year}.xlsx")
    return names


def fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "research-download/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    manifest = {}
    for y in YEARS:
        d = RAW / str(y)
        d.mkdir(parents=True, exist_ok=True)
        for name in files_for(y):
            dest = d / name
            if not dest.exists() or dest.stat().st_size == 0:
                try:
                    fetch(f"{BASE}/{y}/{name}", dest)
                    time.sleep(1)
                except Exception as e:  # codebook xlsx may not exist for every year
                    print(f"skip {y}/{name}: {e}")
                    dest.unlink(missing_ok=True)
                    continue
            manifest[f"{y}/{name}"] = {"bytes": dest.stat().st_size, "sha256": sha256(dest)}
            print(y, name, dest.stat().st_size)
    # prefecture boundaries (geoBoundaries gbOpen ADM1, CC BY 4.0) used by the spatial step
    geo = RAW / "geo" / "jpn_adm1.geojson"
    geo.parent.mkdir(parents=True, exist_ok=True)
    if not geo.exists():
        fetch(GEO_URL, geo)
    manifest["geo/jpn_adm1.geojson"] = {"bytes": geo.stat().st_size, "sha256": sha256(geo)}
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
