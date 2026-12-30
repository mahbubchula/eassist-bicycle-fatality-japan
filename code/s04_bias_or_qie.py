"""Step 04: (1) ATT with upper-only trimming, (2) adjusted logistic OR with crash-clustered SE,
(3) quantitative bias analysis for differential misclassification of e-assist status,
(4) quasi-induced exposure (RQ3): relative involvement as primary party (A).

Outputs: outputs/tables/T05_att_upper.csv, T06_logit_or.csv, T07_bias_analysis.csv,
         T08_qie_rir.csv, T09_qie_logit.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from common import CATEGORICAL, CFG, MAIN_FEATURES, MOD, TAB, assert_no_leakage
from s03_aipw import aipw, clustered_se, load

Z = stats.norm.ppf(0.975)
RNG = np.random.default_rng(CFG["seed"])


def att_upper(r, nu):
    keep = (nu["e"] <= 0.99).to_numpy()
    T, Y, e, m0 = (a[keep] for a in (r["eassist"].to_numpy(), r["y"].to_numpy(), nu["e"].to_numpy(), nu["mu0"].to_numpy()))
    g = r["crash_id"].to_numpy()[keep]
    pt = T.mean()
    phi = (T * (Y - m0) - (1 - T) * e * (Y - m0) / (1 - e)) / pt
    att = phi.mean()
    se = clustered_se(phi - (T / pt) * att + att, g)
    obs1 = Y[T == 1].mean()
    return pd.DataFrame([{"n": int(keep.sum()), "n_treated": int(T.sum()), "risk_eassist_obs_pct": 100 * obs1,
                          "risk_eassist_if_conventional_pct": 100 * (obs1 - att),
                          "att_rd_pp": 100 * att, "lo": 100 * (att - Z * se), "hi": 100 * (att + Z * se),
                          "att_rr": obs1 / (obs1 - att),
                          "excess_deaths": float(att * T.sum())}])


def design(r, feats):
    assert_no_leakage(feats)
    cats = [c for c in feats if c in CATEGORICAL]
    nums = [c for c in feats if c not in cats]
    enc = OneHotEncoder(drop="first", min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=True)
    Xc = enc.fit_transform(r[cats].astype(str))
    Xn = sparse.csr_matrix(r[nums].to_numpy(float))
    Xn = (Xn - 0)  # numeric kept raw; year centered below
    return Xc, Xn, enc


def logit_cluster(X, y, groups, names):
    m = LogisticRegression(penalty=None, max_iter=5000, solver="lbfgs", fit_intercept=True)
    m.fit(X, y)
    Xd = sparse.hstack([sparse.csr_matrix(np.ones((X.shape[0], 1))), X]).tocsr()
    beta = np.r_[m.intercept_, m.coef_.ravel()]
    p = 1 / (1 + np.exp(-(Xd @ beta)))
    W = p * (1 - p)
    H = (Xd.T @ Xd.multiply(W[:, None])).toarray()
    Hinv = np.linalg.pinv(H)
    sc = Xd.multiply((y - p)[:, None]).tocsr()
    G = pd.Series(range(len(y))).groupby(groups).indices
    S = np.vstack([np.asarray(sc[idx].sum(axis=0)).ravel() for idx in G.values()])
    V = Hinv @ (S.T @ S) @ Hinv
    se = np.sqrt(np.diag(V))
    return pd.DataFrame({"term": ["intercept"] + list(names), "beta": beta, "se": se})


def adjusted_or(r, outcome, extra_filter=None, label=""):
    rr = r if extra_filter is None else r[extra_filter(r)]
    feats = MAIN_FEATURES
    Xc, Xn, enc = design(rr, feats)
    yr = rr["year"].to_numpy(float) - 2022
    hr = rr["hour"].to_numpy(float)
    Xn = sparse.csr_matrix(np.c_[yr, rr["month"].to_numpy(float), hr, hr ** 2 / 24])
    X = sparse.hstack([sparse.csr_matrix(rr["eassist"].to_numpy(float)[:, None]), Xc, Xn]).tocsr()
    names = ["eassist"] + list(enc.get_feature_names_out()) + ["year_c", "month", "hour", "hour2"]
    res = logit_cluster(X, rr[outcome].to_numpy(), rr["crash_id"].to_numpy(), names)
    row = res[res.term == "eassist"].iloc[0]
    return {"model": label, "n": len(rr), "events": int(rr[outcome].sum()), "or": np.exp(row.beta),
            "lo": np.exp(row.beta - Z * row.se), "hi": np.exp(row.beta + Z * row.se),
            "p": float(2 * stats.norm.sf(abs(row.beta / row.se)))}


def mh_rr(df):
    """Mantel-Haenszel risk ratio across age strata from columns a (T=1 deaths), n1, c (T=0 deaths), n0."""
    N = df.n1 + df.n0
    return (df.a * df.n0 / N).sum() / (df.c * df.n1 / N).sum()


def bias_analysis(r):
    tab = r.groupby(["age_band", "eassist"])["y"].agg(["sum", "size"]).unstack()
    base = pd.DataFrame({"a": tab[("sum", 1)], "n1": tab[("size", 1)], "c": tab[("sum", 0)], "n0": tab[("size", 0)]})
    rows = []
    for q in np.round(np.arange(0, 0.81, 0.05), 2):
        d = base.copy()
        nf1 = d.n1 - d.a  # observed e-assist non-fatal
        moved = nf1 / (1 - q) - nf1  # true e-assist non-fatal that were coded conventional
        d["n1"] = d.n1 + moved
        d["n0"] = d.n0 - moved
        rows.append({"q_misclassified_nonfatal_eassist": q, "mh_rr_age_adjusted": mh_rr(d),
                     "crude_rr": (d.a.sum() / d.n1.sum()) / (d.c.sum() / d.n0.sum())})
    out = pd.DataFrame(rows)
    # q at which RR = 1 (solve on fine grid)
    fine = []
    for q in np.linspace(0, 0.95, 951):
        d = base.copy(); nf1 = d.n1 - d.a; moved = nf1 / (1 - q) - nf1
        d["n1"] += moved; d["n0"] -= moved
        fine.append((q, mh_rr(d)))
    qstar = next((q for q, v in fine if v <= 1), np.nan)
    return out, qstar


def qie(r):
    two = r[~r["cp_group"].isin(["none_object", "other"])].copy()
    two["A"] = two["rider_role_A"]
    res = []
    for scope, d in (("all two-party", two), ("two-party, no death in crash", two[two["crash_severity"] == 2])):
        cnt = d.groupby(["eassist", "age_band", "A"]).size().unstack(fill_value=0)
        # Poisson bootstrap by crash
        cid, inv = np.unique(d["crash_id"].to_numpy(), return_inverse=True)
        keys = d["eassist"].astype(str) + "|" + d["age_band"] + "|" + d["A"].astype(str)
        kcodes, kinv = np.unique(keys.to_numpy(), return_inverse=True)
        B = CFG["bootstrap_reps"]
        boot = np.zeros((B, len(kcodes)))
        for b in range(B):
            w = RNG.poisson(1.0, len(cid))[inv]
            boot[b] = np.bincount(kinv, weights=w, minlength=len(kcodes))
        bk = pd.DataFrame(boot, columns=kcodes)

        def rir_from(get):
            out = {}
            for t in (0, 1):
                A_tot = sum(get(f"{tt}|{a}|1") for tt in (0, 1) for a in cnt.index.get_level_values(1).unique())
                B_tot = sum(get(f"{tt}|{a}|0") for tt in (0, 1) for a in cnt.index.get_level_values(1).unique())
                for a in cnt.index.get_level_values(1).unique():
                    out[(t, a)] = (get(f"{t}|{a}|1") / A_tot) / (get(f"{t}|{a}|0") / B_tot)
            return out

        point = rir_from(lambda k: float(cnt.loc[(int(k[0]), k.split('|')[1]), int(k[-1])]) if (int(k[0]), k.split('|')[1]) in cnt.index else 0.0)
        bs = rir_from(lambda k: bk[k].to_numpy() if k in bk else np.zeros(B))
        for (t, a), v in point.items():
            lo, hi = np.percentile(bs[(t, a)], [2.5, 97.5])
            ratio = None
            res.append({"scope": scope, "eassist": t, "age_band": a, "rir": v, "lo": lo, "hi": hi,
                        "n_A": int(cnt.loc[(t, a), 1]), "n_B": int(cnt.loc[(t, a), 0])})
        for a in cnt.index.get_level_values(1).unique():
            rb = bs[(1, a)] / bs[(0, a)]
            lo, hi = np.percentile(rb, [2.5, 97.5])
            res.append({"scope": scope, "eassist": "ratio", "age_band": a, "rir": point[(1, a)] / point[(0, a)],
                        "lo": lo, "hi": hi, "n_A": None, "n_B": None})
    return pd.DataFrame(res), two


def main():
    r = load()
    nu = pd.read_parquet(MOD / "aipw_main_nuisance.parquet")
    assert (nu["crash_id"].values == r["crash_id"].values).all()
    att_upper(r, nu).to_csv(TAB / "T05_att_upper.csv", index=False)
    print(pd.read_csv(TAB / "T05_att_upper.csv").round(3).to_string(index=False))

    bt, qstar = bias_analysis(r)
    bt.to_csv(TAB / "T07_bias_analysis.csv", index=False)
    pd.DataFrame([{"q_star_rr_equals_1": qstar}]).to_csv(TAB / "T07b_bias_qstar.csv", index=False)
    print(bt.round(3).to_string(index=False)); print("q* =", qstar)

    # Quasi-induced exposure was withdrawn (PROTOCOL amendment, November 10, 2026): party order in the
    # open data follows a road-user hierarchy, not fault. qie() is kept only to document the check.
    ors = [adjusted_or(r, "y", label="death ~ e-assist + X (all)")]
    pd.DataFrame(ors).to_csv(TAB / "T06_logit_or.csv", index=False)
    print(pd.DataFrame(ors).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
