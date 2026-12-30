"""Step 09: manuscript figures (project theme `harbor`: Arial bold, badge letters, white panels, 600 dpi).

Built only from saved tables, processed data and saved predictions; no model is refit here.
Usage: python s09_figures.py [--only fig01 ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).parent / "figstudio"))
import fstudio as F  # noqa: E402
import plots as P  # noqa: E402

from common import FIG, MOD, PROC, TAB  # noqa: E402

F.use_theme("harbor")
mpl.rcParams.update({"font.weight": "bold"})
CONV, EAS = F.G0, F.G1
LAND, COAST = "#E4E6EA", "#FFFFFF"
AGES = ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
AGE_LAB = ["0–24", "25–34", "35–44", "45–54", "55–64", "65–74", "75+"]
EMBER = LinearSegmentedColormap.from_list("ember", ["#FFF6EC", "#FCD3A6", "#F5975E", "#E0523A", "#9E1F45", "#43123F"])
MAKO = LinearSegmentedColormap.from_list("mako", ["#F3FAF8", "#C4E6E0", "#77C3BA", "#2F94A1", "#1D5C96", "#16284A"])
CP_LAB = {"none_object": "No other party", "car": "Car", "light_car": "Light car", "light_truck": "Light truck",
          "small_truck": "Small truck", "large_truck": "Medium/large truck", "bus": "Bus",
          "motorcycle": "Motorcycle", "moped": "Moped", "bicycle": "Bicycle", "eassist": "E-assist bicycle",
          "pedestrian": "Pedestrian", "other": "Other"}
REGION_OF = {**{j: "Hokkaido" for j in [1]}, **{j: "Tohoku" for j in range(2, 8)}, **{j: "Kanto" for j in range(8, 15)},
             **{j: "Chubu" for j in range(15, 24)}, **{j: "Kinki" for j in range(24, 31)},
             **{j: "Chugoku" for j in range(31, 36)}, **{j: "Shikoku" for j in range(36, 40)},
             **{j: "Kyushu-Okinawa" for j in range(40, 48)}}
MAIN_EXTENT = (128.6, 146.0, 30.8, 45.7)
KANTO = (138.85, 140.95, 34.95, 36.45)
KINKI = (134.75, 136.35, 34.15, 35.25)


def t(name):
    return pd.read_csv(TAB / name)


def legend_types(ax, **kw):
    h = [Line2D([], [], marker="o", ls="", color=CONV, ms=5.5, label="Conventional"),
         Line2D([], [], marker="o", ls="", color=EAS, ms=5.5, label="E-assist")]
    ax.legend(handles=h, **kw)


def geo_aspect(ax, lat0=36.5):
    ax.set_aspect(1 / np.cos(np.deg2rad(lat0)))


def map_frame(ax, ext, box=False):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); geo_aspect(ax, (ext[2] + ext[3]) / 2)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(box); s.set_color(F.INK); s.set_linewidth(1.0)


def scale_bar(ax, lon, lat, km, label):
    dlon = km / (111.32 * np.cos(np.deg2rad(lat)))
    ax.plot([lon, lon + dlon], [lat, lat], color=F.INK, lw=1.6, solid_capstyle="butt")
    ax.text(lon + dlon / 2, lat + 0.06 * (ax.get_ylim()[1] - ax.get_ylim()[0]) / 6, label, ha="center", va="bottom",
            fontsize=6.6)


def hbar_cb(fig, ax, cmap, vmin, vmax, label, rect=(0.55, 0.08, 0.4, 0.035), ticks=None, norm=None):
    cax = ax.inset_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm or Normalize(vmin, vmax), cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=6.6, labelpad=2)
    cb.ax.tick_params(labelsize=6.2, length=2)
    cb.outline.set_linewidth(0.4)
    if ticks is not None:
        cb.set_ticks(ticks)
    return cb


def forest_rows(ax, labels, est, lo, hi, colors=None, ref=1.0, ticks=(0.5, 1, 2, 4), xlab="Risk ratio",
                values=True, header_rows=()):
    n = len(labels)
    y = np.arange(n)[::-1]
    colors = colors or [EAS] * n
    for i, yy in enumerate(y):
        if labels[i] in header_rows:
            ax.axhspan(yy - 0.5, yy + 0.5, color=F.tint(CONV, 0.9), lw=0, zorder=0)
        elif i % 2 == 0:
            ax.axhspan(yy - 0.5, yy + 0.5, color=F.tint(F.INK, 0.965), lw=0, zorder=0)
    for i in range(n):
        if labels[i] in header_rows:
            continue
        ax.hlines(y[i], lo[i], hi[i], color=colors[i], lw=1.8, zorder=2, capstyle="round")
        ax.scatter(est[i], y[i], marker="D", s=26, color=colors[i], ec="white", lw=0.7, zorder=3)
        if values:
            ax.text(1.01, y[i], f"{est[i]:.2f} ({lo[i]:.2f}–{hi[i]:.2f})", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=6.9, color=F.INK)
    ax.axvline(ref, color=F.INK2, lw=0.8, zorder=1, ls=(0, (3, 2)))
    ax.set_xscale("log"); F.plain_log(ax, list(ticks))
    ax.set_yticks(y, labels)
    for lab, tl in zip(labels, ax.get_yticklabels()):
        if lab in header_rows:
            tl.set_color(CONV); tl.set_fontsize(8.2)
    F.clean_left(ax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel(xlab)
    F.ygrid(ax, "x")


def heat(ax, M, rows, cols, cmap, vmin, vmax, fmt, mask=None, sub=None):
    ax.imshow(np.where(np.isnan(M), vmin, M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if mask is not None and mask[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="#F2F3F5", ec="white", lw=1.5, hatch="////", zorder=2))
                ax.text(j, i, "n<300", ha="center", va="center", fontsize=6, color=F.INK2, zorder=3)
                continue
            v = M[i, j]
            col = F.text_on(cmap((v - vmin) / (vmax - vmin)))
            ax.text(j, i - (0.13 if sub is not None else 0), fmt.format(v), ha="center", va="center", fontsize=7.4,
                    color=col, zorder=3)
            if sub is not None:
                ax.text(j, i + 0.23, sub[i][j], ha="center", va="center", fontsize=5.9, color=col, zorder=3)
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True); ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)


def load_geo():
    g = gpd.read_file(PROC / "pref_geo.gpkg").to_crs(4326)
    g["region"] = g["jis"].map(REGION_OF)
    return g


# =========================================================================== Fig01
def fig01():
    yt = t("T02b_year_type.csv"); st = t("T02_sample_by_type.csv"); cfg = t("T12_config_agestd.csv")
    hr = t("T19_hour_type.csv")
    r = pd.read_parquet(PROC / "riders.parquet", columns=["eassist", "age_band", "y", "year", "cp_group"])
    fig = F.new_figure(180, 222)
    outer = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.05])
    top = outer[0].subgridspec(1, 3, width_ratios=[1.1, 1, 1])
    mid = outer[1].subgridspec(1, 3, width_ratios=[1, 1, 1])
    bot = outer[2].subgridspec(1, 2, width_ratios=[1.35, 1])

    # a: stacked e-assist involvements by age group
    ax = fig.add_subplot(top[0])
    grp = {"0-24": "<35", "25-34": "<35", "35-44": "35–54", "45-54": "35–54", "55-64": "55–74", "65-74": "55–74", "75+": "75+"}
    e = r[r.eassist == 1].assign(g=lambda d: d.age_band.map(grp)).groupby(["year", "g"]).size().unstack()[["<35", "35–54", "55–74", "75+"]] / 1000
    yrs = e.index.to_numpy()
    ax.stackplot(yrs, e.T.to_numpy(), colors=F.ORD, alpha=0.95, lw=0.6, edgecolor="white", labels=e.columns)
    tot = r.groupby(["year", "eassist"]).size().unstack()
    share = 100 * tot[1] / tot.sum(axis=1)
    for x, v, s in zip(yrs, e.sum(axis=1), share):
        ax.text(x, v + 0.35, f"{s:.1f}%", ha="center", va="bottom", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(2018.6, 2025.4); ax.set_ylim(0, 9.0)
    ax.set_xticks(yrs, [f"’{str(x)[2:]}" for x in yrs])
    ax.set_ylabel("E-assist riders (thousands)")
    ax.legend(loc="upper left", fontsize=6.3, title="Rider age", title_fontsize=6.3, ncol=2, columnspacing=0.8,
              handlelength=1.0, reverse=True)
    ax.text(0.98, 0.02, "% = share of all\nbicycle riders", transform=ax.transAxes, ha="right", fontsize=6.0, color=F.INK2)
    F.ygrid(ax); F.panel(fig, ax, "a", "E-assist growth")

    # b: crude fatality trend
    ax = fig.add_subplot(top[1])
    for tp, col in ((0, CONV), (1, EAS)):
        d = yt[yt.eassist == tp]
        _, lo, hi = F.wilson(d.deaths.to_numpy(), d.involvements.to_numpy())
        ax.fill_between(d.year, 100 * lo, 100 * hi, color=col, alpha=0.16, lw=0)
        ax.plot(d.year, d.fatality_pct, color=col, lw=2.0, marker="o", ms=4, mec="white", mew=0.7)
    rr = (yt[yt.eassist == 1].fatality_pct.to_numpy() / yt[yt.eassist == 0].fatality_pct.to_numpy())
    for x, v in zip(yrs, rr):
        ax.text(x, 3.08, f"×{v:.1f}", ha="center", fontsize=6.2, color=F.INK2)
    ax.set_xticks(yrs, [f"’{str(x)[2:]}" for x in yrs]); ax.set_ylim(0, 3.3); ax.set_xlim(2018.5, 2025.5)
    ax.set_ylabel("Rider fatality (%)")
    legend_types(ax, loc="center right", fontsize=6.6)
    F.ygrid(ax); F.panel(fig, ax, "b", "Crude fatality")

    # c: pyramid
    ax = fig.add_subplot(top[2])
    a = st[st.variable == "age_band"].set_index("level").reindex(AGES)
    y = np.arange(len(AGES))
    ax.barh(y, -a.conventional_pct, color=CONV, height=0.72, zorder=2)
    ax.barh(y, a.eassist_pct, color=EAS, height=0.72, zorder=2)
    for yy, v0, v1 in zip(y, a.conventional_pct, a.eassist_pct):
        ax.text(-v0 - 1.2, yy, f"{v0:.0f}", ha="right", va="center", fontsize=6.4)
        ax.text(v1 + 1.2, yy, f"{v1:.0f}", ha="left", va="center", fontsize=6.4)
    ax.set_yticks(y, AGE_LAB, fontsize=7.4); ax.axvline(0, color=F.INK, lw=0.8)
    ax.set_xlim(-48, 40); ax.set_ylim(-0.6, len(AGES) + 0.4)
    ax.set_xticks([-40, -20, 0, 20, 40], ["40", "20", "0", "20", "40"]); ax.set_xlabel("Share of riders (%)")
    ax.text(0.03, 0.985, "Conventional", transform=ax.transAxes, color=CONV, fontsize=7, va="top")
    ax.text(0.97, 0.985, "E-assist", transform=ax.transAxes, color=EAS, fontsize=7, ha="right", va="top")
    F.ygrid(ax, "x"); F.panel(fig, ax, "c", "Rider age")

    # d: fatality by age (log)
    ax = fig.add_subplot(mid[0])
    g = r.groupby(["age_band", "eassist"])["y"].agg(["sum", "size"]).reset_index()
    for tp, col, off in ((0, CONV, -0.14), (1, EAS, 0.14)):
        d = g[g.eassist == tp].set_index("age_band").reindex(AGES)
        _, lo, hi = F.wilson(d["sum"].to_numpy(), d["size"].to_numpy())
        x = np.arange(len(AGES)) + off
        ax.vlines(x, 100 * lo, 100 * hi, color=col, lw=1.6)
        ax.scatter(x, 100 * d["sum"] / d["size"], color=col, s=24, zorder=3, ec="white", lw=0.6)
    d0 = g[g.eassist == 0].set_index("age_band").reindex(AGES); d1 = g[g.eassist == 1].set_index("age_band").reindex(AGES)
    for i, v in enumerate((d1["sum"] / d1["size"]) / (d0["sum"] / d0["size"])):
        ax.text(i, 7.4, f"×{v:.1f}", ha="center", fontsize=6.2, color=F.INK2)
    ax.set_yscale("log"); F.plain_log(ax, [0.05, 0.1, 0.5, 1, 5], axis="y"); ax.set_ylim(0.04, 11)
    ax.set_xticks(range(len(AGES)), AGE_LAB, rotation=40, ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_ylabel("Rider fatality (%, log)")
    F.ygrid(ax); F.panel(fig, ax, "d", "Fatality by age")

    # e: hour of day profile
    ax = fig.add_subplot(mid[1])
    bands = ["0-5", "6-8", "9-11", "12-14", "15-17", "18-20", "21-23"]
    for tp, col in ((0, CONV), (1, EAS)):
        d = hr[hr.eassist == tp].set_index("hour_band").reindex(bands)
        _, lo, hi = F.wilson(d.deaths.to_numpy(), d.n.to_numpy())
        x = np.arange(len(bands))
        ax.fill_between(x, 100 * lo, 100 * hi, color=col, alpha=0.16, lw=0)
        ax.plot(x, 100 * d.deaths / d.n, color=col, lw=2.0, marker="o", ms=3.8, mec="white", mew=0.6)
    ax.set_xticks(range(len(bands)), ["0–5", "6–8", "9–11", "12–14", "15–17", "18–20", "21–23"], rotation=40,
                  ha="right", rotation_mode="anchor", fontsize=7)
    ax.set_ylabel("Rider fatality (%)"); ax.set_ylim(0, None)
    F.ygrid(ax); F.panel(fig, ax, "e", "Time of day")

    # f: waffle of e-assist deaths by crash type
    ax = fig.add_subplot(mid[2])
    cg = r[(r.eassist == 1) & (r.y == 1)].cp_group
    cats = {"Car": cg.isin(["car", "light_car"]).sum(), "Truck/bus": cg.isin(["light_truck", "small_truck", "large_truck", "bus"]).sum(),
            "No other party": (cg == "none_object").sum(),
            "Other": cg.isin(["motorcycle", "moped", "bicycle", "eassist", "pedestrian", "other"]).sum()}
    P.waffle(ax, list(cats.values()), list(cats.keys()),
             colors=[CONV, EAS, F.C6[2], F.C6[3]], ncol=20)
    F.panel(fig, ax, "f", f"{len(cg)} e-assist deaths")

    # g: config dumbbell (age-standardized)
    ax = fig.add_subplot(bot[0])
    order = ["Large or medium truck", "Bus", "Single bicycle", "Small or light truck", "Car (incl. light car)",
             "Motorcycle or moped", "Pedestrian", "Bicycle"]
    lab = {"Car (incl. light car)": "Car", "Small or light truck": "Small/light truck", "Bicycle": "Bicycle",
           "Single bicycle": "No other party", "Motorcycle or moped": "Motorcycle/moped",
           "Pedestrian": "Pedestrian", "Large or medium truck": "Medium/large truck", "Bus": "Bus"}
    pv = cfg.pivot(index="config", columns="eassist", values=["share_agestd_pct", "fatality_agestd_pct"]).reindex(order)
    yy = np.arange(len(order))[::-1]
    f0, f1 = pv[("fatality_agestd_pct", 0)].clip(lower=0.01), pv[("fatality_agestd_pct", 1)].clip(lower=0.01)
    ax.hlines(yy, f0, f1, color=F.tint(EAS, 0.55), lw=4, zorder=1, capstyle="round")
    ax.scatter(f0, yy, s=34, color=CONV, zorder=3, ec="white", lw=0.7)
    ax.scatter(f1, yy, s=34, color=EAS, zorder=3, ec="white", lw=0.7)
    for i in range(len(order)):
        ax.text(20, yy[i], f"{pv[('share_agestd_pct', 0)].iloc[i]:.1f} | {pv[('share_agestd_pct', 1)].iloc[i]:.1f}",
                va="center", fontsize=6.6)
        ax.text(max(f1.iloc[i], f0.iloc[i]) * 1.25, yy[i] + 0.28, f"×{f1.iloc[i] / f0.iloc[i]:.1f}", fontsize=6.3,
                color=EAS)
    ax.text(20, len(order) - 0.35, "share of crashes (%)\nconv. | e-assist", fontsize=6.2, color=F.INK2, va="bottom")
    ax.set_xscale("log"); F.plain_log(ax, [0.01, 0.1, 1, 10]); ax.set_xlim(0.008, 70)
    ax.set_yticks(yy, [lab[o] for o in order], fontsize=7.4)
    ax.set_xlabel("Age-standardized rider fatality (%)")
    legend_types(ax, loc="upper left", fontsize=6.6)
    F.clean_left(ax); F.ygrid(ax, "x"); F.panel(fig, ax, "g", "Same crashes, deadlier")

    # h: Japan map of fatal points
    ax = fig.add_subplot(bot[1])
    geo = load_geo()
    pts = pd.read_parquet(PROC / "fatal_points.parquet")
    geo.plot(ax=ax, color=LAND, edgecolor=COAST, linewidth=0.35)
    p0, p1 = pts[pts.eassist == 0], pts[pts.eassist == 1]
    ax.scatter(p0.lon, p0.lat, s=1.0, color=CONV, alpha=0.45, lw=0)
    ax.scatter(p1.lon, p1.lat, s=3.6, color=EAS, alpha=0.9, lw=0)
    map_frame(ax, MAIN_EXTENT)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CONV, ms=3, label=f"Conventional ({len(p0):,})"),
                       Line2D([], [], marker="o", ls="", color=EAS, ms=4, label=f"E-assist ({len(p1):,})")],
              loc="lower right", fontsize=6.5, title="Rider deaths, 2019–2025", title_fontsize=6.5)
    F.panel(fig, ax, "h", "Where riders died")
    F.save(fig, FIG / "Fig01_descriptive")


# =========================================================================== Fig02
def fig02():
    eff = t("T03_effects.csv").set_index("run"); orr = t("T06_logit_or.csv").iloc[0]
    att = t("T05_att_upper.csv").iloc[0]
    bias = t("T07_bias_analysis.csv"); qstar = t("T07b_bias_qstar.csv").iloc[0, 0]
    nu = pd.read_parquet(MOD / "aipw_main_nuisance.parquet")
    m = eff.loc["main"]
    fig = F.new_figure(180, 190)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.12])
    top = outer[0].subgridspec(1, 3, width_ratios=[0.85, 1.15, 1])
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.45, 0.82, 0.82])

    # a: adjusted risks (per 1,000) with excess bracket
    ax = fig.add_subplot(top[0])
    vals = [10 * m.risk_conv_pct, 10 * m.risk_eassist_pct]
    ax.bar([0, 1], vals, color=[CONV, EAS], width=0.62, zorder=2)
    for x_, v in enumerate(vals):
        ax.text(x_, v / 2, f"{v:.1f}", ha="center", va="center", fontsize=9, color="white")
    yb = vals[1] + 1.6
    ax.plot([0, 0, 1, 1], [vals[0] + 0.6, yb, yb, vals[1] + 0.6], color=F.INK, lw=1.0)
    ax.text(0.5, yb + 0.4, f"+{10*m.ate_rd_pp:.1f} per 1,000\n(95% CI {10*m.ate_rd_lo:.1f}–{10*m.ate_rd_hi:.1f})\nRR {m.ate_rr:.2f}",
            ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks([0, 1], ["Conven-\ntional", "E-assist"]); ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 21); ax.set_ylabel("Adjusted deaths per 1,000 riders")
    F.ygrid(ax); F.panel(fig, ax, "a", "AIPW risks")

    # b: overlap mirrored density
    ax = fig.add_subplot(top[1])
    bins = np.logspace(np.log10(5e-4), 0, 48)
    for tp, col, sgn in ((0, CONV, -1), (1, EAS, 1)):
        h, edges = np.histogram(nu.e[nu.eassist == tp], bins=bins)
        h = h / h.sum()
        ax.bar(edges[:-1], sgn * h, width=np.diff(edges), align="edge", color=col, alpha=0.9, lw=0)
    ax.axvspan(5e-4, 0.01, color=F.tint(F.INK, 0.93), zorder=0, lw=0)
    ax.axvspan(0.99, 1, color=F.tint(F.INK, 0.93), zorder=0, lw=0)
    ax.set_xscale("log"); F.plain_log(ax, [0.001, 0.01, 0.1, 1]); ax.set_xlim(5e-4, 1)
    ax.axhline(0, color=F.INK, lw=0.7)
    ax.set_xlabel("Propensity of riding e-assist"); ax.set_ylabel("Share of riders")
    ax.set_ylim(-0.085, 0.085); ax.set_yticks([-0.08, -0.04, 0, 0.04, 0.08], ["0.08", "0.04", "0", "0.04", "0.08"])
    ax.text(0.98, 0.95, "E-assist", transform=ax.transAxes, color=EAS, fontsize=7.2, va="top", ha="right")
    ax.text(0.98, 0.05, "Conventional", transform=ax.transAxes, color=CONV, fontsize=7.2, ha="right")
    ax.text(0.0022, 0.045, "trimmed\n(p < 0.01)", fontsize=6.0, color=F.INK2, ha="center")
    F.ygrid(ax); F.panel(fig, ax, "b", "Common support")

    # c: misclassification
    ax = fig.add_subplot(top[2])
    q = 100 * bias.q_misclassified_nonfatal_eassist
    ax.axvspan(0, 20, color=F.tint(CONV, 0.88), lw=0, zorder=0)
    ax.text(10, 0.7, "plausible\nrange", ha="center", fontsize=6.3, color=CONV)
    ax.plot(q, bias.mh_rr_age_adjusted, color=EAS, lw=2.0, marker="o", ms=3.4, mec="white", mew=0.5)
    ax.axhline(1, color=F.INK2, lw=0.8, ls=(0, (3, 2)))
    ax.axvline(100 * qstar, color=F.INK, lw=0.9)
    ax.annotate(f"null only if\nq = {100*qstar:.0f}%", xy=(100 * qstar, 1), xytext=(51, 1.75), fontsize=6.6,
                arrowprops=dict(arrowstyle="->", color=F.INK, lw=0.8))
    ax.set_xlim(0, 62); ax.set_ylim(0.6, 2.3)
    ax.set_xlabel("Non-fatal e-assist riders\nrecorded as conventional (%)"); ax.set_ylabel("Age-adjusted risk ratio")
    F.ygrid(ax, "both"); F.panel(fig, ax, "c", "Misclassification")

    # d: robustness forest
    ax = fig.add_subplot(bot[0])
    spec = [("Main AIPW", "main", EAS), ("Trim 0.05–0.95", "s_e_trim_05_95", EAS),
            ("Logistic nuisances", "s_f_logistic_nuisance", EAS), ("+ party order, impact", "s_a_role_impact", EAS),
            ("Excl. 2020–2021", "s_c_excl_2020_2021", EAS), ("2022–25 + car ADAS", "s_g_2022_2025_supportcar", EAS),
            ("No counterpart", "s_b_no_counterpart", F.INK2), ("Total effect", "rq3_total_effect", F.INK2)]
    labs = [s_[0] for s_ in spec] + ["ATT (upper trim)", "Adjusted logistic (OR)"]
    est = [eff.loc[s_[1], "ate_rr"] for s_ in spec] + [att.att_rr, orr["or"]]
    lo = [eff.loc[s_[1], "ate_rr_lo"] for s_ in spec] + [np.nan, orr.lo]
    hi = [eff.loc[s_[1], "ate_rr_hi"] for s_ in spec] + [np.nan, orr.hi]
    obs1 = att.risk_eassist_obs_pct
    lo[-2] = obs1 / (obs1 - att.lo); hi[-2] = obs1 / (obs1 - att.hi)
    cols = [s_[2] for s_ in spec] + [EAS, CONV]
    forest_rows(ax, labs, est, lo, hi, colors=cols, ticks=(1, 1.5, 2, 3, 4), xlab="Risk ratio (last row: odds ratio)")
    ax.set_xlim(0.85, 4.3)
    F.panel(fig, ax, "d", "Robustness")

    # e: E-value contour (filled)
    ax = fig.add_subplot(bot[1])
    xx, yy_ = np.meshgrid(np.linspace(1.001, 10, 300), np.linspace(1.001, 10, 300))
    B = xx * yy_ / (xx + yy_ - 1)
    ax.contourf(xx, yy_, B, levels=[1, m.ate_rr_lo, m.ate_rr, 50], colors=[F.tint(CONV, 0.9), F.tint(EAS, 0.75), F.tint(EAS, 0.45)])
    ax.contour(xx, yy_, B, levels=[m.ate_rr_lo, m.ate_rr], colors=[F.INK2, EAS], linewidths=1.6)
    ax.scatter([m.ev_point], [m.ev_point], color=EAS, s=22, zorder=4, ec="white")
    ax.scatter([m.ev_ci], [m.ev_ci], color=F.INK2, s=22, zorder=4, ec="white")
    ax.text(m.ev_point + 0.35, m.ev_point + 0.35, f"E = {m.ev_point:.2f}", fontsize=6.6, color=EAS)
    ax.text(m.ev_ci + 0.35, m.ev_ci - 0.75, f"E(CI) = {m.ev_ci:.2f}", fontsize=6.6, color=F.INK2)
    ax.text(1.25, 1.35, "too weak to\nexplain away", fontsize=6.0, color=CONV)
    ax.set_xlim(1, 10); ax.set_ylim(1, 10)
    ax.set_xlabel("Confounder–exposure RR"); ax.set_ylabel("Confounder–outcome RR")
    F.panel(fig, ax, "e", "E-value")

    # f: decomposition
    ax = fig.add_subplot(bot[2])
    tot, dirc = eff.loc["rq3_total_effect", "ate_rd_pp"], m.ate_rd_pp
    ax.bar([0], [dirc], color=EAS, width=0.8, zorder=2)
    ax.bar([0], [tot - dirc], bottom=[dirc], color=F.tint(EAS, 0.6), width=0.8, zorder=2, hatch="///", ec="white")
    ax.text(0, dirc / 2, f"within\nsame crash\ntype\n+{dirc:.2f} pp\n({100*dirc/tot:.0f}%)", ha="center", va="center",
            fontsize=6.2, color="white")
    ax.text(0, dirc + (tot - dirc) / 2, f"crash mix\n+{tot-dirc:.2f}", ha="center", va="center", fontsize=6.1, color=F.INK)
    tl, th_ = eff.loc['rq3_total_effect', 'ate_rd_lo'], eff.loc['rq3_total_effect', 'ate_rd_hi']
    ax.errorbar([0.58], [tot], yerr=[[tot - tl], [th_ - tot]], fmt="o", color=F.INK, ms=3.5, capsize=2, lw=1)
    ax.text(0.58, th_ + 0.03, f"total\n+{tot:.2f}", fontsize=6.2, va="bottom", ha="center")
    ax.set_xlim(-0.5, 0.85); ax.set_ylim(0, 1.45); ax.set_xticks([])
    ax.set_ylabel("Excess fatality (pp)")
    F.ygrid(ax); F.panel(fig, ax, "f", "Decomposition")
    F.save(fig, FIG / "Fig02_main_effect")


# =========================================================================== Fig03
def fig03():
    sg = t("T04_subgroups.csv"); reg = t("T16c_region_aipw.csv"); cell = t("T17_cell_aipw.csv")
    fig = F.new_figure(180, 222)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.12, 1])
    left = outer[0].subgridspec(1, 1)
    right = outer[1].subgridspec(4, 1, height_ratios=[0.85, 0.95, 0.95, 1.55])

    ax = fig.add_subplot(left[0])
    lab_map = {"age_band": ("Rider age", dict(zip(AGES, AGE_LAB))),
               "crash_grp": ("Crash type", {"single bicycle": "No other party", "with motor vehicle": "With motor vehicle"}),
               "cp_group": ("Other party", CP_LAB),
               "speed_grp": ("Vehicle speed limit", {"<=30": "≤30 km/h", "40": "40 km/h", "50": "50 km/h", "60+": "≥60 km/h",
                                                      "none/unsigned": "Not designated"}),
               "light_grp": ("Light", {"day": "Day", "twilight": "Twilight", "night": "Night"}),
               "terrain_grp": ("Area", {"urban dense": "Urban, dense", "urban other": "Urban, other", "non-urban": "Non-urban"}),
               "period": ("Period", {"2019-2021": "2019–2021", "2022-2025": "2022–2025"})}
    order_lv = {"age_band": AGES, "speed_grp": ["<=30", "40", "50", "60+", "none/unsigned"],
                "light_grp": ["day", "twilight", "night"], "terrain_grp": ["urban dense", "urban other", "non-urban"]}
    labs, est, lo, hi, heads = [], [], [], [], []
    for var, (head, lm) in lab_map.items():
        d = sg[sg.variable == var].copy()
        if var in order_lv:
            d = d.assign(o=d.level.map({k: i for i, k in enumerate(order_lv[var])})).sort_values("o")
        elif var == "cp_group":
            d = d.sort_values("ate_rr", ascending=False)
        labs.append(head); est.append(1); lo.append(1); hi.append(1); heads.append(head)
        for _, rw in d.iterrows():
            labs.append(lm.get(rw.level, str(rw.level))); est.append(rw.ate_rr); lo.append(rw.ate_rr_lo); hi.append(rw.ate_rr_hi)
    forest_rows(ax, labs, est, lo, hi, ticks=(0.5, 1, 2, 4, 8), header_rows=heads)
    ax.set_xlim(0.35, 9)
    F.panel(fig, ax, "a", "Relative excess by subgroup")

    ax = fig.add_subplot(right[0])
    a = sg[sg.variable == "age_band"].set_index("level").reindex(AGES)
    x = np.arange(len(AGES))
    ax.fill_between(x, a.ate_rd_lo, a.ate_rd_hi, color=EAS, alpha=0.18, lw=0)
    ax.plot(x, a.ate_rd_pp, color=EAS, lw=2.2, marker="o", ms=4.5, mec="white", mew=0.7)
    ax.axhline(0, color=F.INK2, lw=0.8)
    for xi, v in zip(x, a.ate_rd_pp):
        ax.text(xi, v + 0.38, f"+{v:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(x, AGE_LAB, fontsize=7, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Excess (pp)"); ax.set_ylim(-0.4, 4.2); ax.set_xlim(-0.4, 6.5)
    F.ygrid(ax); F.panel(fig, ax, "b", "Absolute excess by age")

    ax = fig.add_subplot(right[1])
    rows_ = ["Single bicycle", "Car", "Small/light truck"]
    cols_ = ["<45", "45-64", "65-74", "75+"]
    piv = cell.pivot(index="ctx", columns="age3", values="ate_rd_pp").reindex(index=rows_, columns=cols_)
    rrp = cell.pivot(index="ctx", columns="age3", values="ate_rr").reindex(index=rows_, columns=cols_)
    nt = cell.pivot(index="ctx", columns="age3", values="n_treated").reindex(index=rows_, columns=cols_)
    mask = (nt < 300).to_numpy()
    sub = [[f"RR {v:.1f}" for v in row] for row in rrp.to_numpy()]
    heat(ax, piv.to_numpy(), ["No other party", "Car", "Small/light truck"], ["<45", "45–64", "65–74", "75+"],
         EMBER, 0, 6, "+{:.1f}", mask=mask, sub=sub)
    ax.set_xlabel("Rider age")
    F.panel(fig, ax, "c", "Excess (pp), age × crash")

    ax = fig.add_subplot(right[2])
    d = sg[sg.variable == "cp_group"].sort_values("ate_rd_pp")
    yy = np.arange(len(d))
    ax.hlines(yy, d.ate_rd_lo, d.ate_rd_hi, color=EAS, lw=1.8)
    ax.scatter(d.ate_rd_pp, yy, color=EAS, s=24, zorder=3, ec="white", lw=0.6, marker="D")
    ax.axvline(0, color=F.INK2, lw=0.8, ls=(0, (3, 2)))
    ax.set_yticks(yy, [CP_LAB.get(v, v) for v in d.level], fontsize=7)
    ax.set_xlabel("Excess fatality (pp)")
    F.clean_left(ax); F.ygrid(ax, "x"); F.panel(fig, ax, "d", "Absolute excess by party")

    ax = fig.add_subplot(right[3])
    geo = load_geo()
    regs = geo.dissolve("region").reset_index().merge(reg, on="region", how="left")
    ok = (regs.n_treated >= 500) & (regs.region != "Tohoku")
    norm = Normalize(1, 3)
    regs[~ok].plot(ax=ax, color="#F2F3F5", edgecolor="#B8BDC7", linewidth=0.5, hatch="////")
    regs[ok].plot(ax=ax, column="ate_rr", cmap=EMBER, norm=norm, edgecolor="white", linewidth=0.6)
    lab_xy = {"Kanto": (142.4, 35.3), "Kinki": (136.6, 33.2), "Chubu": (136.6, 38.4), "Chugoku": (131.4, 36.1),
              "Kyushu-Okinawa": (129.2, 30.9), "Tohoku": (142.6, 39.4), "Hokkaido": (143.2, 45.0), "Shikoku": (133.4, 32.2)}
    for _, rw in regs.iterrows():
        x0, y0 = lab_xy[rw.region]
        txt = f"{rw.region}\n{rw.ate_rr:.2f}" if bool(ok[_]) else f"{rw.region}\nimprecise"
        ax.text(x0, y0, txt, fontsize=5.8, ha="center", va="center", color=F.INK)
    map_frame(ax, (127.6, 146.2, 30.2, 45.8))
    hbar_cb(fig, ax, EMBER, 1, 3, "AIPW risk ratio", rect=(0.04, 0.88, 0.36, 0.03), ticks=[1, 2, 3])
    F.panel(fig, ax, "e", "Regions")
    F.save(fig, FIG / "Fig03_heterogeneity")


# =========================================================================== Fig04
FEAT_LAB = {"age_band": "Rider age", "cp_group": "Other party", "pref": "Prefecture", "carriage_width": "Carriageway width",
            "cp_speed_limit": "Vehicle speed limit", "median": "Median/centerline", "light": "Light condition",
            "cp_stop_sign": "Stop sign (other)", "footway_sep": "Footway separation", "hour": "Hour of day",
            "crash_class": "Crash class", "terrain": "Urban/non-urban", "road_shape": "Road shape",
            "cp_age_band": "Other party age", "eassist": "E-assist bicycle", "cp_use": "Vehicle use",
            "rider_stop_sign": "Stop sign (rider)", "collision_loc": "Collision location", "year": "Year",
            "month": "Month", "dow": "Day of week", "signal": "Signal", "alignment": "Alignment/gradient",
            "weather": "Weather", "surface": "Road surface", "zone30": "Zone 30", "holiday": "Holiday",
            "rider_stop_mark": "Stop marking (rider)", "cp_stop_mark": "Stop marking (other)"}


def fig04():
    glr = t("T13_shap_global.csv"); gl = glr.set_index(glr.columns[0]).iloc[:, 0]
    by = t("T14_eassist_shap_by_context.csv")
    mc = t("T15_model_contrast_by_age.csv").set_index("age_band").reindex(AGES)
    sh = pd.read_parquet(MOD / "shap_sample.parquet")
    rng = np.random.default_rng(1)
    fig = F.new_figure(180, 225)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.12, 1.12, 1.0])
    top = outer[0].subgridspec(1, 2, width_ratios=[0.95, 1.2])
    mid = outer[1].subgridspec(1, 3, width_ratios=[1, 1.05, 0.95])
    bot = outer[2].subgridspec(1, 3, width_ratios=[1, 1, 0.95])

    ax = fig.add_subplot(top[0])
    g = gl.head(15)[::-1]
    grp_col = {"age_band": F.C6[4], "cp_age_band": F.C6[4], "eassist": EAS, "cp_group": F.C6[2], "cp_speed_limit": F.C6[2],
               "cp_stop_sign": F.C6[2], "crash_class": F.C6[2], "hour": F.C6[3], "light": F.C6[3], "pref": CONV,
               "terrain": CONV}
    cols = [grp_col.get(k, "#6B7385") for k in g.index]
    yy = np.arange(len(g))
    ax.barh(yy, g.values, color=cols, height=0.62, zorder=2)
    for yv, v in zip(yy, g.values):
        ax.text(v + 0.012, yv, f"{v:.2f}", va="center", fontsize=6.4)
    ax.set_yticks(yy, [FEAT_LAB.get(k, k) for k in g.index], fontsize=7.2)
    ax.set_xlabel("Mean |SHAP| (log-odds)"); ax.set_xlim(0, max(g.values) * 1.2)
    ax.legend(handles=[Patch(color=F.C6[4], label="Age"), Patch(color=F.C6[2], label="Other party / crash"),
                       Patch(color=F.C6[3], label="Time / light"), Patch(color=CONV, label="Place"),
                       Patch(color="#6B7385", label="Road"), Patch(color=EAS, label="E-assist")],
              loc="lower right", fontsize=6.2)
    F.clean_left(ax); F.ygrid(ax, "x"); F.panel(fig, ax, "a", "Global importance")

    ax = fig.add_subplot(top[1])
    from scipy.stats import gaussian_kde
    e = sh[sh.eassist == 1]
    cmap = LinearSegmentedColormap.from_list("ag", [F.tint(EAS, 0.55), EAS, "#9E1F45"])
    for i, a in enumerate(AGES):
        v = np.exp(e.loc[e.age_band == a, "shap_eassist"].to_numpy())
        y0 = len(AGES) - 1 - i
        col = cmap(i / (len(AGES) - 1))
        kx = np.linspace(1.25, 2.75, 220)
        k = gaussian_kde(v, bw_method=0.35)(kx)
        ax.fill_between(kx, y0, y0 + 0.5 * k / k.max(), color=col, alpha=0.55, lw=0)
        ax.plot(kx, y0 + 0.5 * k / k.max(), color=col, lw=0.9)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.hlines(y0 - 0.12, q1, q3, color=F.INK, lw=3.2)
        ax.scatter([q2], [y0 - 0.12], color="white", ec=F.INK, s=15, zorder=4)
        js = rng.choice(len(v), min(170, len(v)), replace=False)
        ax.scatter(v[js], y0 - 0.32 + rng.uniform(-0.07, 0.07, len(js)), s=1.8, color=col, alpha=0.6, lw=0)
        ax.text(2.82, y0 + 0.05, f"×{q2:.2f}", va="bottom", fontsize=6.6)
    ax.set_yticks(range(len(AGES))[::-1], AGE_LAB)
    ax.set_xlim(1.2, 3.02); ax.set_ylim(-0.55, len(AGES) - 0.35)
    ax.set_xlabel("Odds multiplier from e-assist (exp SHAP)"); ax.set_ylabel("Rider age")
    F.ygrid(ax, "x"); F.panel(fig, ax, "b", "E-assist effect by age")

    ax = fig.add_subplot(mid[0])
    lines = {}
    for tp, col in ((1, EAS), (0, CONV)):
        d = sh[sh.eassist == tp]
        js = rng.choice(len(d), min(2500, len(d)), replace=False)
        ax.scatter(d.hour.to_numpy()[js] + rng.uniform(-0.3, 0.3, len(js)), d.shap_hour.to_numpy()[js], s=1.4,
                   color=col, alpha=0.22, lw=0)
        lines[tp] = d.groupby("hour").apply(lambda z: np.average(z.shap_hour, weights=z.w))
    ax.plot(lines[1].index, lines[1].values, color="white", lw=4.6)
    ax.plot(lines[1].index, lines[1].values, color=EAS, lw=2.4)
    ax.plot(lines[0].index, lines[0].values, color=CONV, lw=1.6, ls=(0, (3, 1.5)))
    ax.axhline(0, color=F.INK2, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("Hour of day"); ax.set_ylabel("SHAP, hour"); ax.set_xticks([0, 6, 12, 18, 23])
    ax.legend(handles=[Line2D([], [], color=CONV, lw=1.6, ls=(0, (3, 1.5)), label="Conventional"),
                       Line2D([], [], color=EAS, lw=2.4, label="E-assist")], loc="upper right", fontsize=6.2)
    ax.text(0.97, 0.55, "same hour\nprofile for\nboth types", transform=ax.transAxes, ha="right", fontsize=6.0, color=F.INK2)
    F.ygrid(ax); F.panel(fig, ax, "c", "Hour × rider")

    sh["hb"] = pd.cut(sh.hour, [-1, 5, 8, 11, 14, 17, 20, 23], labels=["0–5", "6–8", "9–11", "12–14", "15–17", "18–20", "21–23"])
    S = {}
    for key in ("p1", "p0"):
        S[key] = sh.groupby(["age_band", "hb"], observed=True).apply(lambda z: 100 * np.average(z[key], weights=z.w)).unstack().reindex(AGES)
    vmax = max(S["p1"].to_numpy().max(), S["p0"].to_numpy().max())
    norm = mpl.colors.LogNorm(0.05, vmax)
    heat_axes = []
    for spec, key, letter, title in ((mid[1], "p0", "d", "Model: conventional"), (mid[2], "p1", "e", "Model: e-assist")):
        ax = fig.add_subplot(spec); heat_axes.append(ax)
        M = S[key].to_numpy()
        ax.imshow(M, cmap=EMBER, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.1f}" if M[i, j] >= 1 else f"{M[i, j]:.2f}"[1:], ha="center", va="center",
                        fontsize=5.6, color=F.text_on(EMBER(norm(M[i, j]))))
        ax.set_xticks(range(7), S[key].columns, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.4)
        ax.set_yticks(range(7), AGE_LAB if letter == "d" else [""] * 7, fontsize=6.8)
        ax.tick_params(length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.set_xlabel("Hour of day")
        F.panel(fig, ax, letter, title)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=EMBER), ax=heat_axes, location="bottom", shrink=0.85,
                      fraction=0.06, pad=0.02, aspect=40)
    cb.set_ticks([0.1, 0.3, 1, 3, 10]); cb.set_ticklabels(["0.1", "0.3", "1", "3", "10"])
    cb.set_label("Model-predicted rider fatality (%), d and e", fontsize=6.6, labelpad=2)
    cb.ax.tick_params(labelsize=6.2, length=2); cb.outline.set_linewidth(0.4)

    ax = fig.add_subplot(bot[0])
    yy = np.arange(len(AGES))[::-1]
    ax.hlines(yy, mc.p_conv_pct, mc.p_eassist_pct, color=F.tint(EAS, 0.55), lw=4, capstyle="round")
    ax.scatter(mc.p_conv_pct, yy, color=CONV, s=30, zorder=3, ec="white", lw=0.7)
    ax.scatter(mc.p_eassist_pct, yy, color=EAS, s=30, zorder=3, ec="white", lw=0.7)
    for yv, rr, pe in zip(yy, mc.ratio, mc.p_eassist_pct):
        ax.text(pe * 1.25, yv, f"×{rr:.2f}", va="center", fontsize=6.4)
    ax.set_xscale("log"); F.plain_log(ax, [0.1, 0.5, 1, 5]); ax.set_xlim(0.07, 11)
    ax.set_yticks(yy, AGE_LAB, fontsize=7)
    ax.set_xlabel("Model-implied fatality (%)")
    legend_types(ax, loc="center right", fontsize=6.3)
    F.clean_left(ax); F.ygrid(ax, "x"); F.panel(fig, ax, "f", "Counterfactual contrast")

    ax = fig.add_subplot(bot[1])
    e = sh[sh.eassist == 1].copy()
    e["ctx"] = np.select([e.cp_group.eq("none_object"), e.cp_group.isin(["car", "light_car"]),
                          e.cp_group.isin(["light_truck", "small_truck", "large_truck", "bus"])],
                         ["No other party", "Car", "Truck/bus"], "Other")
    e["age3"] = pd.cut(e.age_band.map({a: i for i, a in enumerate(AGES)}), [-1, 2, 4, 6], labels=["<45", "45–64", "65+"])
    H = np.exp(e.groupby(["ctx", "age3"], observed=True)["shap_eassist"].mean().unstack().reindex(["No other party", "Car", "Truck/bus", "Other"]))
    heat(ax, H.to_numpy(), list(H.index), ["<45", "45–64", "65+"], MAKO, 1.4, 2.15, "×{:.2f}")
    ax.set_xlabel("Rider age")
    F.panel(fig, ax, "g", "Multiplier, age × crash")

    ax = fig.add_subplot(bot[2])
    d = by[by.variable == "cp_group"].sort_values("odds_multiplier")
    yy = np.arange(len(d))
    ax.hlines(yy, np.exp(d.q25), np.exp(d.q75), color=F.tint(EAS, 0.5), lw=3.4, capstyle="round")
    ax.scatter(d.odds_multiplier, yy, color=EAS, s=24, zorder=3, ec="white", lw=0.6)
    ax.set_yticks(yy, [CP_LAB.get(v, v) for v in d.level], fontsize=6.6)
    ax.set_xlabel("Odds multiplier"); ax.set_xlim(1.4, 2.15)
    F.clean_left(ax); F.ygrid(ax, "x"); F.panel(fig, ax, "h", "By other party")
    F.save(fig, FIG / "Fig04_xai")


# =========================================================================== Fig05
def fig05():
    sel = t("T10_model_selection.csv"); tm = t("T11_test_metrics.csv").iloc[0]; tg = t("T11b_test_by_group.csv")
    pr = pd.read_parquet(MOD / "final_test_pred.parquet")
    y, p = pr.y.to_numpy(), pr.p.to_numpy()
    fig = F.new_figure(180, 160)
    outer = fig.add_gridspec(2, 1, height_ratios=[1, 1.05])
    top = outer[0].subgridspec(1, 3)
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.3, 0.9, 0.9])

    ax = fig.add_subplot(top[0])
    for tp, col in ((0, CONV), (1, EAS)):
        mk = pr.eassist == tp
        f_, tp_, _ = roc_curve(y[mk], p[mk]); ax.plot(f_, tp_, color=col, lw=1.8)
    f_, tp_, _ = roc_curve(y, p); ax.plot(f_, tp_, color=F.INK, lw=1.2, ls=(0, (4, 2)))
    ax.plot([0, 1], [0, 1], color=F.RULE, lw=0.8)
    a0 = tg[(tg.group == "eassist") & (tg.level.astype(str) == "0")].roc_auc.iloc[0]
    a1 = tg[(tg.group == "eassist") & (tg.level.astype(str) == "1")].roc_auc.iloc[0]
    ax.legend(handles=[Line2D([], [], color=F.INK, ls=(0, (4, 2)), label=f"All {tm.roc_auc:.3f}"),
                       Line2D([], [], color=CONV, label=f"Conventional {a0:.3f}"),
                       Line2D([], [], color=EAS, label=f"E-assist {a1:.3f}")], loc="lower right", fontsize=6.4,
              title="ROC-AUC, 2025", title_fontsize=6.4)
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    F.ygrid(ax, "both"); F.panel(fig, ax, "a", "Discrimination")

    ax = fig.add_subplot(top[1])
    pr_, rc_, _ = precision_recall_curve(y, p)
    ax.fill_between(rc_, 0, pr_, color=F.tint(CONV, 0.85), lw=0, step="post")
    ax.plot(rc_, pr_, color=CONV, lw=1.6)
    ax.axhline(y.mean(), color=EAS, lw=1.0, ls=(0, (3, 2)))
    ax.text(0.97, 0.93, f"PR-AUC {tm.pr_auc:.3f}\nbase rate {100*y.mean():.2f}%\n= {tm.pr_auc / y.mean():.0f}× chance",
            ha="right", va="top", fontsize=6.8, transform=ax.transAxes)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)
    F.ygrid(ax, "both"); F.panel(fig, ax, "b", "Precision–recall")

    ax = fig.add_subplot(top[2])
    edges = np.quantile(p, [0, .5, .8, .9, .95, .98, .99, .995, 1.0])
    qg = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    cal = pd.DataFrame({"p": p, "y": y, "q": qg}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"), k=("y", "sum"))
    _, lo, hi = F.wilson(cal.k.to_numpy(), cal.n.to_numpy())
    ax.plot([0.005, 100], [0.005, 100], color=F.RULE, lw=0.8)
    floor = 0.012
    ax.vlines(100 * cal.p, np.maximum(100 * lo, floor), 100 * hi, color=CONV, lw=1.3)
    ax.scatter(100 * cal.p, np.maximum(100 * cal.y, floor), color=CONV, s=[12 + v / 400 for v in cal.n], zorder=3, ec="white", lw=0.5)
    for xv, yv, k in zip(100 * cal.p, np.maximum(100 * cal.y, floor), cal.k):
        ax.text(xv * 1.18, yv / 1.6, f"{k}", fontsize=5.8, color=F.INK2)
    ax.set_xscale("log"); ax.set_yscale("log")
    F.plain_log(ax, [0.01, 0.1, 1, 10]); F.plain_log(ax, [0.01, 0.1, 1, 10], axis="y")
    ax.set_xlim(0.008, 80); ax.set_ylim(0.008, 80)
    ax.set_xlabel("Predicted (%)"); ax.set_ylabel("Observed (%)")
    ax.text(0.03, 0.97, f"slope {tm.cal_slope:.2f}\n{tm.mean_pred_pct:.3f}% vs {tm.obs_pct:.3f}%\nlabel = deaths",
            transform=ax.transAxes, va="top", fontsize=6.4)
    F.ygrid(ax, "both"); F.panel(fig, ax, "c", "Calibration")

    ax = fig.add_subplot(bot[0])
    s = sel.copy()
    s["name"] = np.where(s.model == "lightgbm", "LGBM " + s.params.str.replace(r",iters=\d+", "", regex=True)
                         .str.replace("lr=", "").str.replace("leaves=", "L").str.replace("mcs=", "m"), s.model.str.capitalize())
    s = pd.concat([s[s.model == "lightgbm"].sort_values("log_loss").head(5), s[s.model != "lightgbm"]]).sort_values("log_loss")
    M = s[["log_loss", "pr_auc", "roc_auc", "brier"]].to_numpy()
    better_low = [True, False, False, True]
    R = np.zeros_like(M)
    for j in range(M.shape[1]):
        rk = pd.Series(M[:, j]).rank(ascending=better_low[j]).to_numpy()
        R[:, j] = (len(M) - rk) / (len(M) - 1)
    ax.imshow(R, cmap=MAKO, aspect="auto", vmin=-0.1, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.4f}" if j in (0, 3) else f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.4,
                    color=F.text_on(MAKO((R[i, j] + 0.1) / 1.1)))
    ax.set_xticks(range(4), ["Log loss", "PR-AUC", "ROC-AUC", "Brier"], fontsize=7); ax.xaxis.tick_top()
    ax.set_yticks(range(len(s)), s.name, fontsize=6.4); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, len(s)), minor=True)
    ax.grid(which="minor", color="white", lw=1.4); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    F.panel(fig, ax, "d", "Model selection, 2024")

    ax = fig.add_subplot(bot[1])
    a = tg[tg.group == "age_band"].set_index("level").reindex(AGES)
    x = np.arange(len(AGES))
    ax.bar(x, a.pr_auc, color=[F.tint(CONV, 0.6 - 0.08 * i) for i in range(7)], width=0.66, zorder=2)
    ax.scatter(x, a.events / a.n, color=EAS, marker="_", s=110, lw=2.2, zorder=3)
    for xi, v, auc in zip(x, a.pr_auc, a.roc_auc):
        ax.text(xi, v + 0.012, f"{auc:.2f}", ha="center", fontsize=5.8)
    ax.set_xticks(x, AGE_LAB, fontsize=6.4, rotation=40, ha="right", rotation_mode="anchor"); ax.set_ylim(0, 0.46)
    ax.set_ylabel("PR-AUC (label: ROC-AUC)")
    ax.legend(handles=[Patch(color=CONV, label="PR-AUC"), Line2D([], [], color=EAS, lw=2.2, label="Base rate")],
              loc="upper left", fontsize=6.2)
    F.ygrid(ax); F.panel(fig, ax, "e", "Test by age")

    ax = fig.add_subplot(bot[2])
    th = np.linspace(0.001, 0.08, 120)
    n = len(y)
    nb = [((p >= h) & (y == 1)).sum() / n - ((p >= h) & (y == 0)).sum() / n * h / (1 - h) for h in th]
    nb_all = [y.mean() - (1 - y.mean()) * h / (1 - h) for h in th]
    ax.plot(100 * th, 1000 * np.array(nb), color=CONV, lw=1.9, label="Model")
    ax.plot(100 * th, 1000 * np.array(nb_all), color=F.MUTED, lw=1.1, ls=(0, (3, 2)), label="Treat all")
    ax.axhline(0, color=F.INK2, lw=0.8, label="Treat none")
    ax.set_ylim(-1, 4.6); ax.set_xlim(0, 8)
    ax.set_xlabel("Risk threshold (%)"); ax.set_ylabel("Net benefit (per 1,000)")
    ax.legend(loc="upper right", fontsize=6.2)
    F.ygrid(ax); F.panel(fig, ax, "f", "Decision curve")
    F.save(fig, FIG / "Fig05_prediction")


# =========================================================================== Fig06
def fig06():
    from libpysal.weights import KNN
    from s08_spatial import POLICE_TO_JIS
    geo = load_geo()
    r = pd.read_parquet(PROC / "riders.parquet", columns=["pref", "eassist", "age_band", "y"])
    r["jis"] = r["pref"].astype(int).map(POLICE_TO_JIS)
    old = r[r.eassist == 1].groupby("jis")["age_band"].apply(lambda s: (s.isin(["65-74", "75+"])).mean())
    geo = geo.merge(old.rename("old_share").reset_index(), on="jis", how="left")
    pts = pd.read_parquet(PROC / "fatal_points.parquet")
    p1 = pts[pts.eassist == 1]; p0 = pts[pts.eassist == 0]
    mor = t("T16b_moran.csv").set_index("variable")
    fig = F.new_figure(180, 225)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.95, 1.0])
    top = outer[0].subgridspec(1, 2)
    zoom = outer[1].subgridspec(1, 2)
    bot = outer[2].subgridspec(1, 2)

    ax = fig.add_subplot(top[0])
    vmax = np.ceil(geo.eassist_share.max() * 100)
    geo.assign(v=geo.eassist_share * 100).plot(ax=ax, column="v", cmap=MAKO, vmin=0, vmax=vmax, edgecolor="white", linewidth=0.35)
    for ext, lab in ((KANTO, "c"), (KINKI, "d")):
        ax.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fill=False, ec=F.INK, lw=0.9))
        ax.text(ext[1] + 0.15, ext[3] + 0.05, lab, fontsize=7, color=F.INK)
    map_frame(ax, MAIN_EXTENT)
    hbar_cb(fig, ax, MAKO, 0, vmax, "E-assist share of riders (%)", rect=(0.55, 0.13, 0.4, 0.03))
    ax.text(0.03, 0.97, f"Moran’s I {mor.loc['eassist_share','moran_I']:.2f}\np = {mor.loc['eassist_share','p_sim']:.3f}",
            transform=ax.transAxes, va="top", fontsize=6.8)
    scale_bar(ax, 142.2, 34.0, 200, "200 km")
    F.panel(fig, ax, "a", "E-assist share")

    ax = fig.add_subplot(top[1])
    bv = [["#E8E8E8", "#E4ACAC", "#C85A5A"], ["#B0D5DF", "#AD9EA5", "#985356"], ["#64ACBE", "#627F8C", "#574249"]]
    qa = pd.qcut(geo.eassist_share, 3, labels=False); qb = pd.qcut(geo.old_share, 3, labels=False)
    geo["bv"] = [bv[a_][b_] for a_, b_ in zip(qa, qb)]
    geo.plot(ax=ax, color=geo["bv"], edgecolor="white", linewidth=0.35)
    map_frame(ax, MAIN_EXTENT)
    lax = ax.inset_axes([0.08, 0.6, 0.22, 0.22])
    for i in range(3):
        for j in range(3):
            lax.add_patch(Rectangle((j, i), 1, 1, color=bv[i][j], ec="white", lw=1))
    lax.set_xlim(0, 3); lax.set_ylim(0, 3); lax.set_aspect("equal"); lax.set_xticks([]); lax.set_yticks([])
    for s_ in lax.spines.values():
        s_.set_visible(False)
    lax.set_xlabel("Riders 65+ →", fontsize=6.0, labelpad=1); lax.set_ylabel("E-assist →", fontsize=6.0, labelpad=1)
    F.panel(fig, ax, "b", "Share × older riders")

    for spec, ext, letter, title, bar in ((zoom[0], KANTO, "c", "Greater Tokyo", (139.0, 35.05, 20)),
                                          (zoom[1], KINKI, "d", "Osaka–Kyoto–Kobe", (134.9, 34.25, 20))):
        ax = fig.add_subplot(spec)
        geo.plot(ax=ax, color=LAND, edgecolor="white", linewidth=0.6)
        inb = lambda d: d[(d.lon.between(ext[0], ext[1])) & (d.lat.between(ext[2], ext[3]))]
        a0, a1 = inb(p0), inb(p1)
        ax.scatter(a0.lon, a0.lat, s=5, color=CONV, alpha=0.55, lw=0)
        ax.scatter(a1.lon, a1.lat, s=16, color=EAS, alpha=0.95, ec="white", lw=0.4)
        map_frame(ax, ext, box=True)
        ax.text(0.03, 0.97, f"E-assist deaths {len(a1)}\nConventional {len(a0)}", transform=ax.transAxes, va="top",
                fontsize=6.4, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=F.RULE, lw=0.5))
        scale_bar(ax, bar[0], bar[1], bar[2], f"{bar[2]} km")
        F.panel(fig, ax, letter, title)

    ax = fig.add_subplot(bot[0])
    dd = r.groupby("jis").apply(lambda d: pd.Series({"share_riders": 100 * d.eassist.mean(),
                                                    "share_deaths": 100 * d.loc[d.y == 1, "eassist"].mean() if d.y.sum() else np.nan,
                                                    "deaths": d.y.sum()}))
    dd = dd.join(geo.set_index("jis")["region"])
    reg_col = dict(zip(["Hokkaido", "Tohoku", "Kanto", "Chubu", "Kinki", "Chugoku", "Shikoku", "Kyushu-Okinawa"],
                       [F.C6[4], F.C6[5], CONV, F.C6[2], EAS, F.C6[3], "#6B7385", "#2B2F3A"]))
    ax.plot([0, 30], [0, 30], color=F.RULE, lw=0.8); ax.plot([0, 15], [0, 30], color=F.tint(EAS, 0.5), lw=0.8, ls=(0, (3, 2)))
    ax.text(12.6, 27.5, "2×", fontsize=6.4, color=EAS)
    ax.text(14.6, 14.0, "1×", fontsize=6.4, color=F.INK2)
    for reg_, d in dd.groupby("region"):
        ax.scatter(d.share_riders, d.share_deaths, s=8 + d.deaths / 4, color=reg_col[reg_], alpha=0.85, ec="white", lw=0.5, label=reg_)
    ax.set_xlim(0, 16); ax.set_ylim(0, 32)
    ax.set_xlabel("E-assist share of riders (%)"); ax.set_ylabel("E-assist share of deaths (%)")
    ax.legend(loc="lower right", fontsize=6.0, ncol=2, columnspacing=0.6, handletextpad=0.2, markerscale=0.8,
              title="Region (size = deaths)", title_fontsize=6.0)
    F.ygrid(ax, "both"); F.panel(fig, ax, "e", "Deaths vs riders")

    ax = fig.add_subplot(bot[1])
    g2 = geo.sort_values("jis").reset_index(drop=True)
    cent = g2.to_crs(6677).centroid
    w = KNN.from_array(np.c_[cent.x, cent.y], k=4); w.transform = "r"
    z = ((g2.eassist_share - g2.eassist_share.mean()) / g2.eassist_share.std()).to_numpy()
    lag = np.array([np.mean(z[w.neighbors[i]]) for i in range(len(z))])
    quad = np.where((z > 0) & (lag > 0), "HH", np.where((z < 0) & (lag < 0), "LL", "mixed"))
    qc = {"HH": EAS, "LL": CONV, "mixed": F.MUTED}
    for qd in ("LL", "mixed", "HH"):
        mk = quad == qd
        ax.scatter(z[mk], lag[mk], s=22, color=qc[qd], ec="white", lw=0.5, label={"HH": "High–high", "LL": "Low–low", "mixed": "Mixed"}[qd])
    b = np.polyfit(z, lag, 1)
    xs = np.linspace(z.min(), z.max(), 10)
    ax.plot(xs, np.polyval(b, xs), color=F.INK, lw=1.2)
    ax.axhline(0, color=F.RULE, lw=0.8); ax.axvline(0, color=F.RULE, lw=0.8)
    for nm in ("Osaka Prefecture", "Tokyo Metropolis", "Nara Prefecture"):
        i = g2.index[g2.shapeName == nm]
        if len(i):
            i = i[0]; ax.text(z[i] + 0.1, lag[i], nm.split()[0], fontsize=5.8)
    ax.set_xlabel("E-assist share (z)"); ax.set_ylabel("Neighbors’ mean (z)")
    ax.legend(loc="upper left", fontsize=6.0)
    ax.text(0.97, 0.04, f"I = {mor.loc['eassist_share','moran_I']:.2f}", transform=ax.transAxes, ha="right", fontsize=6.6)
    F.ygrid(ax, "both"); F.panel(fig, ax, "f", "Spatial clustering")
    F.save(fig, FIG / "Fig06_spatial")


ALL = {"fig01": fig01, "fig02": fig02, "fig03": fig03, "fig04": fig04, "fig05": fig05, "fig06": fig06}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(ALL))
    for k in ap.parse_args().only:
        print("drawing", k, flush=True)
        ALL[k]()
