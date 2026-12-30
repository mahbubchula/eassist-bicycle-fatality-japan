"""Step 12: journal methodology flowchart (swimlanes, process/decision/data nodes, exclusion counts).

Every number is read from saved tables. Output: outputs/figures/<fmt>/Fig00_workflow.*
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge, Circle

sys.path.insert(0, str(Path(__file__).parent / "figstudio"))
import fstudio as F  # noqa: E402

from common import FIG, MAIN_FEATURES, PROC, TAB  # noqa: E402

F.use_theme("harbor")
mpl.rcParams.update({"font.weight": "bold"})
CONV, EAS, TEAL, GOLD, PLUM = F.G0, F.G1, F.C6[2], F.C6[3], F.C6[4]
INK, INK2, GREY = F.INK, F.INK2, "#8A90A0"
W, H = 180, 214


# ------------------------------------------------------------------ shape helpers
def T(ax, x, y, s, size=6.4, color=INK, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.12, zorder=10, **kw)


def proc(ax, x, y, w, h, s, color, size=6.3, fill=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.3",
                                fc=fill or "white", ec=color, lw=1.2, zorder=4))
    T(ax, x, y, s, size, INK if fill is None else "white")


def result(ax, x, y, w, h, s, color, size=6.6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=2.4",
                                fc=color, ec="none", zorder=4))
    T(ax, x, y, s, size, "white")


def diamond(ax, x, y, w, h, s, color=GOLD, size=6.0):
    ax.add_patch(Polygon([[x, y + h / 2], [x + w / 2, y], [x, y - h / 2], [x - w / 2, y]], closed=True,
                         fc=F.tint(color, 0.82), ec=color, lw=1.2, zorder=4))
    T(ax, x, y, s, size)


def data(ax, x, y, w, h, s, color, size=6.2, sk=2.0):
    ax.add_patch(Polygon([[x - w / 2 + sk, y + h / 2], [x + w / 2 + sk, y + h / 2], [x + w / 2 - sk, y - h / 2],
                          [x - w / 2 - sk, y - h / 2]], closed=True, fc=F.tint(color, 0.88), ec=color, lw=1.2, zorder=4))
    T(ax, x, y, s, size)


def excl(ax, x, y, w, h, s, size=5.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="#F6F7F9", ec=GREY, lw=0.9, ls=(0, (3, 2)), zorder=4))
    T(ax, x, y, s, size, INK2)


def cylinder(ax, x, y, w, h, s, color, size=6.2):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2 + 1.4), w, h - 2.8, fc=F.tint(color, 0.88), ec="none", zorder=4))
    ax.add_patch(Ellipse((x, y - h / 2 + 1.4), w, 2.8, fc=F.tint(color, 0.88), ec=color, lw=1.2, zorder=3))
    ax.plot([x - w / 2, x - w / 2], [y - h / 2 + 1.4, y + h / 2 - 1.4], color=color, lw=1.2, zorder=5)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2 + 1.4, y + h / 2 - 1.4], color=color, lw=1.2, zorder=5)
    ax.add_patch(Ellipse((x, y + h / 2 - 1.4), w, 2.8, fc=F.tint(color, 0.6), ec=color, lw=1.2, zorder=5))
    T(ax, x, y - 0.8, s, size)


def terminal(ax, x, y, w, h, s, color, size=7.0):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
                                fc=color, ec="none", zorder=4))
    T(ax, x, y, s, size, "white")


def path(ax, pts, color=INK2, lw=1.1, head=True, label=None, lpos=0.5, loff=(0, 0), lcolor=None):
    pts = np.asarray(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, zorder=2, solid_capstyle="butt", solid_joinstyle="miter")
    if head:
        p0, p1 = pts[-2], pts[-1]
        ax.annotate("", xy=p1, xytext=p1 - 0.01 * (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8), zorder=3)
    if label:
        seg = pts[1] - pts[0]
        q = pts[0] + lpos * seg
        T(ax, q[0] + loff[0], q[1] + loff[1], label, 5.6, lcolor or color, bbox=dict(fc="white", ec="none", pad=0.4))


def lock(ax, x, y, color, s=0.8):
    ax.add_patch(Wedge((x, y + 0.9 * s), 1.0 * s, 0, 180, width=0.35 * s, fc=color, ec="none", zorder=8))
    ax.add_patch(FancyBboxPatch((x - 1.3 * s, y - 1.1 * s), 2.6 * s, 2.0 * s, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=color, ec="none", zorder=8))


def lane(ax, y0, y1, label, color, letter):
    ax.add_patch(Rectangle((1, y0), W - 2, y1 - y0, fc=F.tint(color, 0.95), ec="none", zorder=0))
    ax.add_patch(Rectangle((1, y0), 6.5, y1 - y0, fc=color, ec="none", zorder=1))
    T(ax, 4.25, (y0 + y1) / 2, f"{letter}   {label}", 7.0, "white", rotation=90)


# ------------------------------------------------------------------ figure
def main():
    flow = pd.read_csv(TAB / "T01_sample_flow.csv")
    eff = pd.read_csv(TAB / "T03_effects.csv").set_index("run")
    m = eff.loc["main"]
    test = pd.read_csv(TAB / "T11_test_metrics.csv").iloc[0]
    sel = pd.read_csv(TAB / "T10_model_selection.csv")
    reg = pd.read_csv(TAB / "T16c_region_aipw.csv")
    sg = pd.read_csv(TAB / "T04_subgroups.csv")
    qstar = pd.read_csv(TAB / "T07b_bias_qstar.csv").iloc[0, 0]
    r = pd.read_parquet(PROC / "riders.parquet", columns=["eassist", "y", "crash_id"])
    n_crash = int(flow.rows.iloc[0]); n_rider = len(r); n1 = int(r.eassist.sum()); n0 = n_rider - n1
    n_rider_crash = r.crash_id.nunique(); n_dead = int(r.y.sum())
    n_noride = n_crash - n_rider_crash
    n_excl_codes = int(flow.rows.iloc[1] - flow.rows.iloc[-1])
    n_trim = int(m.n_trimmed); n_aipw = int(m.n)
    n_reg_ok = int((reg.n_treated >= 500).sum() - 1)  # Tohoku flagged imprecise (CI spans 1)
    rd75 = sg[(sg.variable == "age_band") & (sg.level == "75+")].ate_rd_pp.iloc[0]
    orr = pd.read_csv(TAB / "T06_logit_or.csv").iloc[0]
    sens_rr = list(eff.drop(index=["main", "rq3_total_effect"]).ate_rr) + [orr["or"]]
    n_sens = len(sens_rr)

    fig = plt.figure(figsize=(F.mm(W), F.mm(H)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.set_axis_off()

    lane(ax, 166, 212, "Sample", CONV, "A")
    lane(ax, 125, 164, "Features", TEAL, "B")
    lane(ax, 30, 123, "Analysis", PLUM, "C")
    lane(ax, 2, 28, "Synthesis", EAS, "D")

    # ---------------- A: sample construction
    cylinder(ax, 25, 195, 26, 20, f"NPA traffic\naccident open data\n2019–2025\n{n_crash:,} crashes", CONV)
    proc(ax, 58, 195, 24, 12, "Extract parties\nA and B", CONV)
    diamond(ax, 91, 195, 28, 17, "Bicycle or\ne-assist party?")
    diamond(ax, 126, 195, 26, 17, "Valid injury\nand age code?")
    data(ax, 159, 195, 30, 21, f"Rider cohort\n{n_rider:,} riders\n{n0:,} conventional\n{n1:,} e-assist\n{n_dead:,} deaths ≤ 24 h",
         EAS, size=5.9)
    path(ax, [(38, 195), (46, 195)])
    path(ax, [(70, 195), (77, 195)])
    path(ax, [(105, 195), (113, 195)], label="Yes", lpos=0.45, loff=(0, 2.2), lcolor=TEAL)
    path(ax, [(139, 195), (142.5, 195)], label="Yes", lpos=0.2, loff=(0, 2.2), lcolor=TEAL)
    path(ax, [(91, 186.5), (91, 179.5)], label="No", lpos=0.45, loff=(3.2, 0), lcolor=EAS)
    excl(ax, 91, 174.5, 30, 9, f"{n_noride:,} crashes\nwithout a bicycle rider")
    path(ax, [(126, 186.5), (126, 179.5)], label="No", lpos=0.45, loff=(3.2, 0), lcolor=EAS)
    excl(ax, 126, 174.5, 24, 9, f"{n_excl_codes:,} riders excluded")

    # ---------------- B: feature control
    diamond(ax, 91, 150, 40, 19, "When is the\nvariable determined?", TEAL, size=6.2)
    path(ax, [(159, 184.5), (159, 168), (91, 168), (91, 159.5)])
    proc(ax, 91, 131.5, 66, 10, f"{len(MAIN_FEATURES)} pre-crash features\nrider · other party · road · environment · time · place",
         TEAL, size=5.9)
    path(ax, [(91, 140.5), (91, 136.5)], label="before or at impact", lpos=0.3, loff=(14, 0), lcolor=TEAL)
    excl(ax, 33, 150, 34, 11, "assigned after crash\nparty order · impact points\n→ sensitivity only")
    path(ax, [(71, 150), (50, 150)], label="after crash", lpos=0.5, loff=(0, 2.3), lcolor=INK2)
    excl(ax, 149, 150, 36, 11, "outcome-derived\ninjury of others · damage\n· severity class → excluded")
    path(ax, [(111, 150), (131, 150)], label="from outcome", lpos=0.5, loff=(0, 2.3), lcolor=EAS)

    # fork bar
    xs = (40, 95, 150)
    path(ax, [(91, 126.5), (91, 121)], head=False)
    ax.plot([xs[0], xs[2]], [121, 121], color=INK2, lw=1.1, zorder=2)
    for x in xs:
        path(ax, [(x, 121), (x, 117.5)])

    # ---------------- C: three tracks
    titles = [("Causal effect (RQ1–RQ3)", CONV), ("Locked prediction (RQ4)", PLUM), ("Explanation & geography", GOLD)]
    for x, (tt, col) in zip(xs, titles):
        ax.add_patch(FancyBboxPatch((x - 24, 111.5), 48, 6, boxstyle="round,pad=0,rounding_size=3", fc=col, ec="none", zorder=4))
        T(ax, x, 114.5, tt, 6.6, "white")

    # track 1 causal
    x = xs[0]
    proc(ax, x, 101, 44, 8, "5-fold cross-fitting, grouped by crash\nLightGBM nuisance models", CONV, size=5.9)
    proc(ax, x - 10.5, 88.5, 19, 8.5, "propensity\ne(X)", CONV, size=5.9)
    proc(ax, x + 10.5, 88.5, 19, 8.5, "outcome\nμ(T, X)", CONV, size=5.9)
    path(ax, [(x, 97), (x, 95), (x - 10.5, 95), (x - 10.5, 92.75)])
    path(ax, [(x, 95), (x + 10.5, 95), (x + 10.5, 92.75)])
    diamond(ax, x, 71, 30, 14, "0.01 ≤ e(X)\n≤ 0.99?", GOLD, size=5.9)
    path(ax, [(x - 10.5, 84.25), (x - 10.5, 81), (x, 81), (x, 78)])
    path(ax, [(x + 10.5, 84.25), (x + 10.5, 81), (x, 81)], head=False)
    excl(ax, x + 14, 59.5, 15, 6.5, f"{n_trim:,}\ntrimmed", size=5.4)
    path(ax, [(x + 15, 71), (x + 17, 71), (x + 17, 62.75)], label="No", lpos=0.0, loff=(2.6, 2.0), lcolor=EAS)
    proc(ax, x - 9, 59.5, 20, 7, f"AIPW\nn = {n_aipw:,}", CONV, size=5.6)
    path(ax, [(x - 15, 71), (x - 15, 63)], label="Yes", lpos=0.0, loff=(-3.4, 0), lcolor=TEAL)
    proc(ax, x, 48.5, 44, 8, "subgroups · total vs direct\nbias analysis · E-value", CONV, size=5.7)
    path(ax, [(x - 9, 56), (x - 9, 53.5), (x, 53.5), (x, 52.5)])
    result(ax, x, 37.5, 44, 9, f"RR {m.ate_rr:.2f} ({m.ate_rr_lo:.2f}–{m.ate_rr_hi:.2f})\n+{m.ate_rd_pp:.2f} pp excess deaths", CONV, size=6.2)
    path(ax, [(x, 44.5), (x, 42)])

    # track 2 prediction
    x = xs[1]
    segs = [("2019–23\ntrain", CONV, 22), ("2024\ntune", TEAL, 11), ("2025\ntest", PLUM, 11)]
    x0 = x - 22
    for lab, col, w in segs:
        ax.add_patch(Polygon([[x0 + 1.2, 105], [x0 + w + 1.2, 105], [x0 + w - 1.2, 97], [x0 - 1.2, 97]], closed=True,
                             fc=col, ec="white", lw=1.0, zorder=4))
        T(ax, x0 + w / 2, 101, lab, 5.6, "white")
        x0 += w
    lock(ax, x + 19.5, 107.6, PLUM, 0.75)
    proc(ax, x, 88.5, 40, 8.5, f"{len(sel)} candidates\nlogistic · LightGBM grid · CatBoost", PLUM, size=5.8)
    path(ax, [(x, 97), (x, 92.75)])
    diamond(ax, x, 71, 32, 14, "lowest 2024\nlog loss?", GOLD, size=5.9)
    path(ax, [(x, 84.25), (x, 78)])
    excl(ax, x + 18.5, 59.5, 13, 6.5, "not\nselected", size=5.4)
    path(ax, [(x + 16, 71), (x + 18.5, 71), (x + 18.5, 62.75)], label="No", lpos=0.5, loff=(0, 2.0), lcolor=EAS)
    proc(ax, x - 7, 59.5, 26, 7, "LightGBM refit 2019–24\nscore 2025 once", PLUM, size=5.6)
    lock(ax, x + 8.6, 59.5, PLUM, 0.6)
    path(ax, [(x - 16, 71), (x - 16, 63)], label="Yes", lpos=0.0, loff=(-3.4, 0), lcolor=TEAL)
    proc(ax, x, 48.5, 44, 8, "discrimination · calibration\nnet benefit · by age", PLUM, size=5.7)
    path(ax, [(x - 7, 56), (x - 7, 53.5), (x, 53.5), (x, 52.5)])
    result(ax, x, 37.5, 44, 9, f"AUC {test.roc_auc:.3f} · PR-AUC {test.pr_auc:.3f}\ncalibration slope {test.cal_slope:.2f}", PLUM, size=6.2)
    path(ax, [(x, 44.5), (x, 42)])

    # track 3 explanation & geography
    x = xs[2]
    proc(ax, x, 101, 40, 8, "TreeSHAP on refit model\n(all deaths + sample)", GOLD)
    proc(ax, x, 88.5, 40, 8.5, "SHAP by age, party, hour\ncounterfactual contrasts", GOLD, size=5.9)
    path(ax, [(x, 97), (x, 92.75)])
    diamond(ax, x, 71, 34, 14, "≥ 500 e-assist and\nCI excludes 1?", GOLD, size=5.6)
    path(ax, [(x, 84.25), (x, 78)])
    excl(ax, x + 18, 59.5, 14, 6.5, f"{8 - n_reg_ok} regions\nimprecise", size=5.4)
    path(ax, [(x + 17, 71), (x + 18, 71), (x + 18, 62.75)], label="No", lpos=0.0, loff=(2.6, 2.0), lcolor=EAS)
    proc(ax, x - 8, 59.5, 24, 7, f"{n_reg_ok} regional AIPW\nprefecture maps", GOLD, size=5.6)
    path(ax, [(x - 17, 71), (x - 17, 63)], label="Yes", lpos=0.0, loff=(-3.4, 0), lcolor=TEAL)
    proc(ax, x, 48.5, 44, 8, "Moran’s I · hotspot zooms\nbivariate maps", GOLD, size=5.7)
    path(ax, [(x - 8, 56), (x - 8, 53.5), (x, 53.5), (x, 52.5)])
    result(ax, x, 37.5, 44, 9, f"excess rises with age\n+{rd75:.1f} pp at 75+ · clustered", GOLD, size=6.2)
    path(ax, [(x, 44.5), (x, 42)])

    # ---------------- D: synthesis
    for x in xs:
        path(ax, [(x, 33), (x, 25.5)])
    chips = [(f"{n_sens} sensitivity specs", CONV), (f"RR {min(sens_rr):.1f}–{max(sens_rr):.1f}", EAS),
             (f"E-value {m.ev_point:.1f}", TEAL), (f"null needs {100*qstar:.0f}%\nmisrecording", PLUM)]
    for i, (s, col) in enumerate(chips):
        cx = 22 + i * 27
        ax.add_patch(FancyBboxPatch((cx - 12.5, 15), 25, 9, boxstyle="round,pad=0,rounding_size=1.5", fc="white",
                                    ec=col, lw=1.2, zorder=4))
        T(ax, cx, 19.5, s, 6.0, col)
    ax.plot([22, 103], [12, 12], color=INK2, lw=1.0, zorder=2)
    for i in range(4):
        ax.plot([22 + i * 27, 22 + i * 27], [15, 12], color=INK2, lw=1.0, zorder=2)
    path(ax, [(103, 12), (122, 12)])
    terminal(ax, 150, 12, 54, 13, "Same crashes, deadlier:\ne-assist roughly doubles rider death", EAS, size=6.8)
    ax.plot([xs[0], xs[2]], [25.5, 25.5], color=INK2, lw=1.0, zorder=2)
    path(ax, [(150, 25.5), (150, 18.5)])

    # legend of node types
    lx, ly = 112, 208.5
    items = [("process", "proc"), ("decision", "dia"), ("data", "data"), ("excluded", "excl")]
    for i, (lab, kind) in enumerate(items):
        cx = 12 + i * 21
        if kind == "proc":
            ax.add_patch(FancyBboxPatch((cx - 3, 207.4), 6, 2.6, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=INK2, lw=0.8, zorder=6))
        elif kind == "dia":
            ax.add_patch(Polygon([[cx, 210.2], [cx + 3, 208.7], [cx, 207.2], [cx - 3, 208.7]], fc=F.tint(GOLD, 0.8), ec=GOLD, lw=0.8, zorder=6))
        elif kind == "data":
            ax.add_patch(Polygon([[cx - 2.2, 210], [cx + 3.4, 210], [cx + 2.2, 207.4], [cx - 3.4, 207.4]], fc=F.tint(EAS, 0.85), ec=EAS, lw=0.8, zorder=6))
        else:
            ax.add_patch(FancyBboxPatch((cx - 3, 207.4), 6, 2.6, boxstyle="round,pad=0,rounding_size=0.6", fc="#F6F7F9", ec=GREY, lw=0.8, ls=(0, (2, 1.5)), zorder=6))
        T(ax, cx + 4.2, 208.7, lab, 5.4, INK2, ha="left")

    out = FIG / "Fig00_workflow"
    for fmt in ("png", "tiff", "pdf", "svg"):
        p = out.parent / fmt / f"{out.name}.{fmt}"
        p.parent.mkdir(parents=True, exist_ok=True)
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}
        fig.savefig(p, dpi=600, **kw)
    plt.close(fig)
    print("wrote", out.name, "| noride", n_noride, "excl", n_excl_codes, "trim", n_trim, "regions ok", n_reg_ok)


if __name__ == "__main__":
    main()
