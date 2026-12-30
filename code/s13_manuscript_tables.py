"""Step 13: manuscript assets. LaTeX tables from saved result tables and figure copies with manuscript
numbering. Never retype a number by hand.
"""
from __future__ import annotations

import shutil

import pandas as pd

from common import FIG, ROOT, TAB

MS = ROOT / "manuscript"
(MS / "tables").mkdir(parents=True, exist_ok=True)
(MS / "figures").mkdir(parents=True, exist_ok=True)


def f(x, d=2):
    return f"{x:,.{d}f}"


def pct(x, d=1):
    return f"{x:.{d}f}"


def ci(lo, hi, d=2):
    return f"{lo:.{d}f} to {hi:.{d}f}"


def write(name, s):
    (MS / "tables" / name).write_text(s)


def figures():
    m = {"Fig00_workflow": "Fig01_workflow", "Fig01_descriptive": "Fig02_descriptive", "Fig02_main_effect": "Fig03_main_effect",
         "Fig03_heterogeneity": "Fig04_heterogeneity", "Fig04_xai": "Fig05_xai", "Fig05_prediction": "Fig06_prediction",
         "Fig06_spatial": "Fig07_spatial", "GraphicalAbstract": "GraphicalAbstract"}
    for src, dst in m.items():
        shutil.copy(FIG / "pdf" / f"{src}.pdf", MS / "figures" / f"{dst}.pdf")
        shutil.copy(FIG / "png" / f"{src}.png", MS / "figures" / f"{dst}.png")


def tab_variables():
    write("tab_variables.tex", r"""\begin{table}[!htbp]
\centering
\def\baselinestretch{1}\footnotesize
\renewcommand{\arraystretch}{1.1}
\caption{Variables and their role. All model features are fixed before or at the moment of impact.}
\label{tab:variables}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.2\linewidth}L>{\raggedright\arraybackslash}p{0.2\linewidth}@{}}
\toprule
Group & Variables (open-data fields) & Role \\
\midrule
Outcome & Rider death within 24 hours (personal injury code 1) versus injury or no injury & Outcome \\
Treatment & E-assist bicycle (party type 52) versus conventional bicycle (51) & Treatment \\
Rider & Age band (seven bands); stop-sign and stop-marking regulation facing the rider & Features (main) \\
Other party & Party type (13 groups); age band; vehicle use; designated speed limit; stop regulation & Features (main) \\
Crash configuration & Crash class (vehicle to vehicle, single, vehicle to pedestrian, train); collision location & Features (main) \\
Road & Terrain; road shape; carriageway width; alignment and gradient; median or centerline; footway separation; signal; Zone 30 & Features (main) \\
Environment & Weather; road surface; light condition & Features (main) \\
Time and place & Year; month; day of week; holiday; hour; prefecture (47) & Features (main) \\
\midrule
Assigned after the crash & Party order (A or B); impact point of each party & Sensitivity analysis only \\
Derived from the outcome & Crash severity class; numbers killed and injured; injury of the other party; vehicle damage; airbag deployment & Excluded by design \\
Available from 2022 & Advanced driver assistance (``support car'') flag of the other vehicle & Sensitivity analysis, 2022--2025 \\
\bottomrule
\end{tabularx}
\end{table}
""")


def tab_sample():
    st = pd.read_csv(TAB / "T02_sample_by_type.csv")
    yt = pd.read_csv(TAB / "T02b_year_type.csv")
    cfg = pd.read_csv(TAB / "T12_config_agestd.csv")
    n = yt.groupby("eassist").involvements.sum(); d = yt.groupby("eassist").deaths.sum()
    lines = [f"Rider involvements & {n[0]:,} & {n[1]:,} \\\\", f"Deaths within 24 h & {d[0]:,} & {d[1]:,} \\\\",
             f"Crude fatality (\\%) & {100*d[0]/n[0]:.2f} & {100*d[1]/n[1]:.2f} \\\\", "\\addlinespace"]
    lab = {"age_band": "Rider age (\\%)", "config": "Other party (\\%)", "terrain": "Area (\\%)", "light": "Light (\\%)"}
    keep = {"age_band": ["0-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"],
            "config": ["Car (incl. light car)", "Small or light truck", "Large or medium truck", "Bus", "Motorcycle or moped",
                       "Bicycle", "Pedestrian", "Single bicycle"],
            "terrain": ["Urban, densely inhabited", "Urban, other", "Non-urban"], "light": ["Day", "Night"]}
    nice = {"Single bicycle": "None (single bicycle)", "Car (incl. light car)": "Car or light car", "Bicycle": "Bicycle or e-assist"}
    for var in ["age_band", "config", "terrain", "light"]:
        lines.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{lab[var]}}}}} \\\\")
        sub = st[st.variable == var].set_index("level")
        for lev in keep[var]:
            r = sub.loc[lev]
            lname = nice.get(lev, lev).replace("-", "--")
            lines.append(f"\\quad {lname} & {r.conventional_pct:.1f} & {r.eassist_pct:.1f} \\\\")
        lines.append("\\addlinespace")
    lines.append("\\multicolumn{3}{@{}l}{\\textit{Age-standardized fatality by other party (\\%)}} \\\\")
    pv = cfg.pivot(index="config", columns="eassist", values="fatality_agestd_pct")
    for lev in ["Single bicycle", "Car (incl. light car)", "Small or light truck", "Large or medium truck"]:
        lines.append(f"\\quad {nice.get(lev, lev)} & {pv.loc[lev, 0]:.2f} & {pv.loc[lev, 1]:.2f} \\\\")
    body = "\n".join(lines)
    write("tab_sample.tex", rf"""\begin{{table}}[!htbp]
\centering
\def\baselinestretch{{1}}\footnotesize
\renewcommand{{\arraystretch}}{{1.05}}
\caption{{Rider involvements in police-recorded injury crashes by bicycle type, Japan, 2019--2025.}}
\label{{tab:sample}}
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
 & Conventional & E-assist \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}\parbox{{0.62\linewidth}}{{\footnotesize Column percentages. Age-standardized fatality uses the age distribution of conventional riders as the standard.}}
\end{{table}}
""")


def tab_effects():
    e = pd.read_csv(TAB / "T03_effects.csv").set_index("run")
    att = pd.read_csv(TAB / "T05_att_upper.csv").iloc[0]
    orr = pd.read_csv(TAB / "T06_logit_or.csv").iloc[0]
    spec = [("main", "Main: AIPW, trimming 0.01--0.99"), ("s_e_trim_05_95", "Trimming 0.05--0.95"),
            ("s_f_logistic_nuisance", "Logistic regression nuisance models"), ("s_a_role_impact", "Adding party order and impact points"),
            ("s_c_excl_2020_2021", "Excluding 2020--2021"), ("s_g_2022_2025_supportcar", "2022--2025, adding the ADAS flag"),
            ("s_b_no_counterpart", "Without other-party variables"), ("rq3_total_effect", "Total effect (no crash configuration)")]
    lines = []
    for k, lab in spec:
        r = e.loc[k]
        lines.append(f"{lab} & {int(r.n):,} & {r.risk_conv_pct:.2f} & {r.risk_eassist_pct:.2f} & {r.ate_rd_pp:.2f} [{r.ate_rd_lo:.2f}, {r.ate_rd_hi:.2f}] & {r.ate_rr:.2f} [{r.ate_rr_lo:.2f}, {r.ate_rr_hi:.2f}] & {r.ev_point:.2f} \\\\")
        if k == "main":
            lines.append("\\addlinespace")
    o1 = att.risk_eassist_obs_pct
    lines.append("\\addlinespace")
    lines.append(f"ATT, upper trimming only & {int(att.n):,} & {att.risk_eassist_if_conventional_pct:.2f} & {o1:.2f} & {att.att_rd_pp:.2f} [{att.lo:.2f}, {att.hi:.2f}] & {att.att_rr:.2f} [{o1/(o1-att.lo):.2f}, {o1/(o1-att.hi):.2f}] & -- \\\\")
    lines.append(f"Adjusted logistic regression (odds ratio) & {int(orr.n):,} & -- & -- & -- & {orr['or']:.2f} [{orr.lo:.2f}, {orr.hi:.2f}] & -- \\\\")
    body = "\n".join(lines)
    write("tab_effects.tex", rf"""\begin{{table}}[!htbp]
\centering
\def\baselinestretch{{1}}\footnotesize
\renewcommand{{\arraystretch}}{{1.1}}
\caption{{Effect of riding an e-assist rather than a conventional bicycle on rider death within 24 hours.}}
\label{{tab:effects}}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabularx}}{{\linewidth}}{{@{{}}Lrrrccr@{{}}}}
\toprule
Estimator or sensitivity analysis & $n$ & \multicolumn{{2}}{{c}}{{Risk (\%)}} & Difference, pp & Risk ratio & E-value \\
\cmidrule(lr){{3-4}}
 & & Conv. & E-assist & [95\% CI] & [95\% CI] & \\
\midrule
{body}
\bottomrule
\end{{tabularx}}
\par\vspace{{2pt}}\parbox{{\linewidth}}{{\footnotesize Risks are adjusted potential-outcome means for the trimmed population; pp: percentage points. Confidence intervals use influence functions clustered by crash. For the ATT the conventional risk is the counterfactual risk of e-assist riders had they ridden conventional bicycles. The total effect omits the other party, crash class and collision location; the difference from the main estimate is the part of the excess associated with crash configuration.}}
\end{{table}}
""")


def tab_prediction():
    sel = pd.read_csv(TAB / "T10_model_selection.csv")
    tm = pd.read_csv(TAB / "T11_test_metrics.csv").iloc[0]
    best = sel[sel.model == "lightgbm"].sort_values("log_loss").iloc[0]
    rows = [("Logistic regression", sel[sel.model == "logistic"].iloc[0]), ("CatBoost", sel[sel.model == "catboost"].iloc[0]),
            ("LightGBM (selected)", best)]
    lines = [f"{n} & 2024 validation & {r.log_loss:.4f} & {r.pr_auc:.3f} & {r.roc_auc:.3f} & {r.brier:.4f} & {r.cal_slope:.2f} \\\\" for n, r in rows]
    lines.append("\\addlinespace")
    lines.append(f"LightGBM, refitted 2019--2024 & 2025 test & {tm.log_loss:.4f} & {tm.pr_auc:.3f} & {tm.roc_auc:.3f} & {tm.brier:.4f} & {tm.cal_slope:.2f} \\\\")
    write("tab_prediction.tex", rf"""\begin{{table}}[!htbp]
\centering
\def\baselinestretch{{1}}\footnotesize
\renewcommand{{\arraystretch}}{{1.1}}
\caption{{Prediction of rider death: model selection on 2024 and the single evaluation on the locked 2025 test year.}}
\label{{tab:prediction}}
\begin{{tabular}}{{@{{}}llrrrrr@{{}}}}
\toprule
Model & Evaluated on & Log loss & PR-AUC & ROC-AUC & Brier & Calibration slope \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}\parbox{{0.92\linewidth}}{{\footnotesize Base rates: {100*sel.iloc[0].obs_pct/100:.2f}\% in 2024 and {tm.obs_pct:.2f}\% in 2025. Twelve LightGBM settings were compared; the one with the lowest validation log loss was selected (learning rate 0.02, 15 leaves, minimum 50 observations per leaf).}}
\end{{table}}
""")


def tab_regions():
    reg = pd.read_csv(TAB / "T16c_region_aipw.csv")
    order = ["Hokkaido", "Tohoku", "Kanto", "Chubu", "Kinki", "Chugoku", "Shikoku", "Kyushu-Okinawa"]
    reg = reg.set_index("region").reindex(order)
    lines = []
    for nm, r in reg.iterrows():
        if r.n_treated < 500 or (r.ate_rr_lo <= 1 <= r.ate_rr_hi and r.n_treated < 600):
            lines.append(f"{nm} & {int(r.n):,} & {int(r.n_treated):,} & {int(r.deaths):,} & \\multicolumn{{2}}{{c}}{{not estimated with useful precision}} \\\\")
        else:
            lines.append(f"{nm} & {int(r.n):,} & {int(r.n_treated):,} & {int(r.deaths):,} & {r.ate_rd_pp:.2f} ({ci(r.ate_rd_lo, r.ate_rd_hi)}) & {r.ate_rr:.2f} ({ci(r.ate_rr_lo, r.ate_rr_hi)}) \\\\")
    write("tab_regions.tex", rf"""\begin{{table}}[!htbp]
\centering
\def\baselinestretch{{1}}\footnotesize
\renewcommand{{\arraystretch}}{{1.1}}
\caption{{AIPW estimates by region.}}
\label{{tab:regions}}
\begin{{tabular}}{{@{{}}lrrrll@{{}}}}
\toprule
Region & Riders & E-assist riders & Deaths & Difference, pp (95\% CI) & Risk ratio (95\% CI) \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabular}}
\par\vspace{{2pt}}\parbox{{0.9\linewidth}}{{\footnotesize Counts refer to the trimmed population. Regions with fewer than 500 e-assist riders after trimming, or with an interval that spans one on fewer than 600, are not interpreted.}}
\end{{table}}
""")


if __name__ == "__main__":
    figures(); tab_variables(); tab_sample(); tab_effects(); tab_prediction(); tab_regions()
    print("written:", sorted(p.name for p in (MS / "tables").iterdir()))
