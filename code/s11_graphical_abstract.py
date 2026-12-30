"""Step 11: graphical abstract (landscape story strip, harbor theme).

Where (map) -> what was compared (balance) -> what we found (x RR, icon array, age curve) -> take-home ribbon.
All numbers are read from saved tables. Output: outputs/figures/<fmt>/GraphicalAbstract.*
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).parent / "figstudio"))
import fstudio as F  # noqa: E402

from common import FIG, PROC, TAB  # noqa: E402

F.use_theme("harbor")
mpl.rcParams.update({"font.weight": "bold"})
CONV, EAS, TEAL, GOLD = F.G0, F.G1, F.C6[2], F.C6[3]
INK, INK2 = F.INK, F.INK2
W, H = 180, 76


def T(ax, x, y, s, size=7, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.1, zorder=10, **kw)


def bicycle(ax, cx, cy, color, s=1.0, bolt=False, lw=1.5):
    for dx in (-2.3 * s, 2.3 * s):
        ax.add_patch(Circle((cx + dx, cy), 1.55 * s, fc="white", ec=color, lw=lw, zorder=6))
    pts = np.array([[-2.3, 0], [-0.4, 0], [0.9, 2.1], [-0.9, 2.1], [-0.4, 0], [2.3, 0], [0.9, 2.1], [1.1, 2.7]]) * s
    ax.plot(cx + pts[:, 0], cy + pts[:, 1], color=color, lw=lw, zorder=7, solid_capstyle="round")
    ax.plot([cx - 1.3 * s, cx - 0.5 * s], [cy + 2.6 * s, cy + 2.6 * s], color=color, lw=lw + 0.3, zorder=7)
    if bolt:
        b = np.array([[0.2, 1.9], [-0.5, 0.6], [0.05, 0.6], [-0.3, -0.4], [0.6, 0.95], [0.05, 0.95], [0.45, 1.9]]) * s * 1.1
        ax.add_patch(Polygon(np.c_[cx + 0.2 * s + b[:, 0], cy - 1.2 * s + b[:, 1]], closed=True, fc=GOLD, ec=INK,
                             lw=0.5, zorder=8))


def person(ax, cx, cy, color, s=1.0, frac=1.0):
    col = color if frac >= 1 else F.tint(color, 0.7)
    ax.add_patch(Circle((cx, cy + 1.55 * s), 0.62 * s, fc=col, ec="none", zorder=6))
    ax.add_patch(FancyBboxPatch((cx - 0.75 * s, cy - 0.9 * s), 1.5 * s, 1.95 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.55*s}", fc=col, ec="none", zorder=6))


def chevron(ax, x, y, h, color):
    ax.add_patch(Polygon([[x, y - h / 2], [x + 3.2, y], [x, y + h / 2], [x + 1.6, y + h / 2], [x + 4.8, y],
                          [x + 1.6, y - h / 2]], closed=True, fc=color, ec="none", zorder=3))


def zone(ax, x, y, w, h, color, title, num):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", fc=F.tint(color, 0.93),
                                ec="none", zorder=1))
    ax.add_patch(Circle((x + 4.2, y + h - 4.2), 2.3, fc=color, ec="white", lw=1.0, zorder=5))
    T(ax, x + 4.2, y + h - 4.2, str(num), 7.5, "white")
    T(ax, x + 8.0, y + h - 4.2, title, 8.4, INK, ha="left")


def main():
    eff = pd.read_csv(TAB / "T03_effects.csv").set_index("run").loc["main"]
    sg = pd.read_csv(TAB / "T04_subgroups.csv")
    r = pd.read_parquet(PROC / "riders.parquet", columns=["eassist", "y"])
    flow = pd.read_csv(TAB / "T01_sample_flow.csv")
    pts = pd.read_parquet(PROC / "fatal_points.parquet")
    geo = gpd.read_file(PROC / "pref_geo.gpkg").to_crs(4326)
    ages = ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
    a = sg[sg.variable == "age_band"].set_index("level").reindex(ages)
    n_rider, n1 = len(r), int(r.eassist.sum())
    k0, k1 = 10 * eff.risk_conv_pct, 10 * eff.risk_eassist_pct

    fig = plt.figure(figsize=(F.mm(W), F.mm(H)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.set_axis_off()

    # title band
    T(ax, 3, 72.2, "Are e-assist bicycle crashes deadlier?  Evidence from every police-recorded injury crash in Japan, 2019–2025",
      8.0, INK, ha="left")

    # ---- zone 1: where
    zone(ax, 2, 13, 48, 55, CONV, "Nationwide crash data", 1)
    im = fig.add_axes([3 / W, 14 / H, 32 / W, 46 / H])
    geo.plot(ax=im, color="#DDE2EA", edgecolor="white", linewidth=0.25)
    p0, p1 = pts[pts.eassist == 0], pts[pts.eassist == 1]
    im.scatter(p0.lon, p0.lat, s=0.5, color=CONV, alpha=0.45, lw=0)
    im.scatter(p1.lon, p1.lat, s=2.4, color=EAS, alpha=0.95, lw=0)
    im.set_xlim(129.2, 146.0); im.set_ylim(30.9, 45.6); im.set_aspect(1.25); im.set_axis_off()
    T(ax, 42.5, 49, f"{flow.rows.iloc[0]/1e6:.1f} M", 12.5, CONV)
    T(ax, 42.5, 44.6, "crashes", 6.6, INK2)
    T(ax, 42.5, 37.5, f"{n_rider/1e3:.0f} k", 12.5, INK)
    T(ax, 42.5, 33.1, "riders", 6.6, INK2)
    ax.add_patch(Circle((38.3, 25.2), 0.9, fc=EAS, ec="none", zorder=6)); T(ax, 40, 25.2, "e-assist\ndeath", 5.6, INK2, ha="left")
    ax.add_patch(Circle((38.3, 19.6), 0.6, fc=CONV, ec="none", zorder=6)); T(ax, 40, 19.6, "conven-\ntional", 5.6, INK2, ha="left")

    chevron(ax, 51.2, 40.5, 9, F.tint(INK2, 0.5))

    # ---- zone 2: balance comparison
    zone(ax, 57, 13, 50, 55, TEAL, "Same crash, which bike?", 2)
    cx, py0 = 82, 43
    ax.add_patch(Polygon([[cx - 4.5, 27.5], [cx + 4.5, 27.5], [cx, py0 - 1]], closed=True, fc=INK2, ec="none", zorder=4))
    tilt = np.deg2rad(-9)
    L = 19
    xl, yl = cx - L * np.cos(tilt), py0 - L * np.sin(tilt)
    xr, yr = cx + L * np.cos(tilt), py0 + L * np.sin(tilt)
    ax.plot([xl, xr], [yl, yr], color=INK, lw=2.4, zorder=5, solid_capstyle="round")
    ax.add_patch(Circle((cx, py0), 1.1, fc=INK, zorder=6))
    for (px, py), col, bolt in (((xl, yl), CONV, False), ((xr, yr), EAS, True)):
        ax.plot([px - 5, px, px + 5], [py - 6.5, py, py - 6.5], color=INK2, lw=0.7, zorder=4)
        ax.add_patch(FancyBboxPatch((px - 6.5, py - 7.6), 13, 1.6, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=INK2, ec="none", zorder=5))
        bicycle(ax, px, py - 4.2, col, 1.05, bolt)
    T(ax, xl, yl - 10, "conventional", 6.6, CONV)
    T(ax, xr, yr - 10, "e-assist", 6.6, EAS)
    T(ax, cx, 25.2, "compared under the same crash conditions", 5.6, INK2)
    chips = ["28 pre-crash\nfactors", "doubly robust\nAIPW", "explainable\nML (SHAP)"]
    for i, c in enumerate(chips):
        x0 = 59.5 + i * 15.6
        ax.add_patch(FancyBboxPatch((x0, 15.5), 14.6, 5.2, boxstyle="round,pad=0,rounding_size=1.2", fc="white",
                                    ec=TEAL, lw=0.9, zorder=4))
        T(ax, x0 + 7.3, 18.1, c, 5.3, INK)

    chevron(ax, 108.2, 40.5, 9, F.tint(INK2, 0.5))

    # ---- zone 3: findings
    zone(ax, 114, 13, 64, 55, EAS, "Deadlier outcomes", 3)
    T(ax, 128, 52.5, f"×{eff.ate_rr:.1f}", 24, EAS)
    T(ax, 128, 44.5, "adjusted risk\nof rider death", 6.4, INK2)
    # icon array: deaths per 1,000 crash-involved riders
    T(ax, 158.5, 59.6, "deaths per 1,000 riders", 6.3, INK2)
    for row, (k, col, lab) in enumerate(((k0, CONV, "conv."), (k1, EAS, "e-assist"))):
        y = 53.5 - row * 7.2
        T(ax, 144.6, y + 0.4, lab, 5.8, col, ha="right")
        full = int(np.floor(k)); frac = k - full
        for i in range(13):
            f = 1.0 if i < full else (frac if i == full else 0)
            if f > 0:
                person(ax, 146.0 + i * 2.0, y, col, 0.88, f if f < 1 else 1.0)
            else:
                person(ax, 146.0 + i * 2.0, y, "#E3E6EC", 0.88)
        T(ax, 177.4, y + 0.4, f"{k:.1f}", 6.8, col, ha="right")
    # age curve
    ac = fig.add_axes([119 / W, 17 / H, 55 / W, 20 / H])
    x = np.arange(7)
    ac.fill_between(x, a.ate_rd_lo.clip(lower=0), a.ate_rd_hi, color=EAS, alpha=0.18, lw=0)
    ac.plot(x, a.ate_rd_pp, color=EAS, lw=2.0, marker="o", ms=3.2, mec="white", mew=0.5)
    ac.set_xticks(x, ["<25", "25", "35", "45", "55", "65", "75+"], fontsize=5.6)
    ac.tick_params(axis="y", labelsize=5.6, length=2); ac.tick_params(axis="x", length=0)
    ac.set_ylim(0, 3.8); ac.set_yticks([0, 1, 2, 3])
    ac.set_ylabel("extra deaths\nper 100", fontsize=5.6, labelpad=1)
    for s_ in ("top", "right"):
        ac.spines[s_].set_visible(False)
    ac.set_facecolor("none")
    ac.annotate(f"+{a.ate_rd_pp.iloc[-1]:.1f}", xy=(6, a.ate_rd_pp.iloc[-1]), xytext=(4.6, 3.2), fontsize=6.6, color=EAS,
                arrowprops=dict(arrowstyle="-", color=EAS, lw=0.6))
    ac.text(0.02, 0.92, "excess grows with age", transform=ac.transAxes, fontsize=5.8, color=INK2)

    # ---- take-home ribbon
    ax.add_patch(FancyBboxPatch((2, 2.2), 176, 8.6, boxstyle="round,pad=0,rounding_size=4.3", fc=EAS, ec="none", zorder=3))
    T(ax, 90, 6.5, "Same crashes, deadlier outcomes: e-assist riders die about twice as often, "
      "and the absolute toll falls on older riders", 7.4, "white")

    out = FIG / "GraphicalAbstract"
    for fmt in ("png", "tiff", "pdf", "svg"):
        p = out.parent / fmt / f"{out.name}.{fmt}"
        p.parent.mkdir(parents=True, exist_ok=True)
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}
        fig.savefig(p, dpi=600, **kw)
    plt.close(fig)
    print("wrote", out.name, f"k0={k0:.2f} k1={k1:.2f}")


if __name__ == "__main__":
    main()
