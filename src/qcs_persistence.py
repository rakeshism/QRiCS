"""qcs_persistence.py — Step 4e: does the quantum step help when service inconsistency persists?

Pre-specified hypothesis (fixed before the data were analysed):
  H1. Among held-out service sets in which QRiCS (kappa=0.5) and QRiCS-core (kappa=0) choose differently,
      the regret advantage of QRiCS, regret_core - regret_QRiCS, is larger when the downside inconsistency
      of the services persists from the training half to the test half.
Primary test: Spearman correlation between set persistence and the QRiCS advantage (two-sided), with a
Mann-Whitney comparison of the advantage above vs. below the median persistence as a secondary test.
Persistence of a set = Spearman correlation, over its services, between the downside semideviation of the
situation scores CC computed on training slices and the same quantity computed on test slices.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
import qcs_core as qc
import qcs_experiments as qx
import qcs_validation as qv
import qcs_robust as qr

SIT = qc.SITUATIONS


def cc_matrix(panel, sids, sit_slices, ref_slices, dm, q):
    """Situation scores CC (n x 3) of the services, with C5-C7 neutral, from the given slices."""
    labels = [f"S{s}" for s in sids]
    d = dict(dm); d["ratings"] = qv.neutral_ratings(labels)
    return qx.all_cc(panel.data(sids, sit_slices, ref_slices), d, labels, panel.R.shape[0], q, with_ablation=False)["CC"]


def downside(cc, q):
    """q-weighted downside semideviation of each row of CC (what the downside phase penalises)."""
    M = cc @ q
    return np.sqrt((np.minimum(cc - M[:, None], 0) ** 2) @ q)


def persistence_records(panel, sets, rec, sit_tr, sit_te, tr, te, dm):
    q_tr = np.array([len(sit_tr[s]) for s in SIT], float); q_tr /= q_tr.sum()
    q_te = np.array([len(sit_te[s]) for s in SIT], float); q_te /= q_te.sum()
    piv = rec.pivot_table(index="set", columns="method", values="regret")
    ch = rec.pivot_table(index="set", columns="method", values="choice", aggfunc="first")
    rows = []
    for n, si in enumerate(piv.index):
        if n % 20 == 0:
            print(f"  persistence: set {n}/{len(piv)}", flush=True)
        sids = sets[int(si)]
        try:
            d_tr = downside(cc_matrix(panel, sids, sit_tr, tr, dm, q_tr), q_tr)
            d_te = downside(cc_matrix(panel, sids, sit_te, te, dm, q_te), q_te)
            rho = spearmanr(d_tr, d_te).correlation if (np.ptp(d_tr) > 0 and np.ptp(d_te) > 0) else np.nan
        except (IndexError, ValueError):
            rho = np.nan          # a service had no usable calls in some test situation: persistence undefined
        rows.append({"set": int(si), "persistence": rho,
                     "differ": ch.loc[si, "Proposed"] != ch.loc[si, "Proposed (kappa=0)"],
                     "regret_core": piv.loc[si, "Proposed (kappa=0)"], "regret_qrics": piv.loc[si, "Proposed"],
                     "advantage_qrics": piv.loc[si, "Proposed (kappa=0)"] - piv.loc[si, "Proposed"]})
    return pd.DataFrame(rows)


def test_h1(df):
    d = df[df.differ & df.persistence.notna()]
    out = {"sets": int(len(df)), "sets_persistence_undefined": int(df.persistence.isna().sum()),
           "sets_choices_differ": int(df.differ.sum()), "sets_tested": int(len(d)),
           "mean_persistence_all": float(df.persistence.mean()),
           "share_positive_persistence": float((df.persistence > 0).mean())}
    if len(d) < 8:
        out["note"] = "too few sets where the two methods choose differently"; return out
    r = spearmanr(d.persistence, d.advantage_qrics)
    med = d.persistence.median()
    hi, lo = d[d.persistence > med].advantage_qrics, d[d.persistence <= med].advantage_qrics
    out.update({"spearman_rho": float(r.correlation), "spearman_p": float(r.pvalue),
                "median_persistence_tested": float(med),
                "mean_adv_high": float(hi.mean()), "mean_adv_low": float(lo.mean()), "n_high": int(len(hi)), "n_low": int(len(lo)),
                "mannwhitney_p": float(mannwhitneyu(hi, lo, alternative="two-sided").pvalue) if len(hi) and len(lo) else np.nan})
    if len(hi) >= 6 and not np.allclose(hi, 0):
        out["wilcoxon_p_high"] = float(wilcoxon(hi, zero_method="zsplit").pvalue)
        out["qrics_better_in_high"] = int((hi > 0).sum()); out["core_better_in_high"] = int((hi < 0).sum())
    return out


def case_check(RT, TP, users, main_ids, folds, dm, kappa, delta, rt_fail_at, rel_factor):
    """Case-study services, measured data only: what each method picks from one half, judged on the other."""
    rec = np.isfinite(RT[users]) & np.isfinite(TP[users])
    pool = np.where(rec.all(axis=2).all(axis=0))[0]
    pool = np.union1d(pool, np.asarray(main_ids))
    panel = qv.Panel(RT, TP, users, pool, rt_fail_at=rt_fail_at, rel_factor=rel_factor)
    fs, mr = panel.env()
    rows = []
    for fold, (tr, te) in folds.items():
        sit_tr = qv.situations_for(tr, fs, mr); s3_te = qv.situations_for(te, fs, mr)["S3"]
        q = np.array([len(sit_tr[s]) for s in SIT], float); q /= q.sum()
        labels = [f"S{s}" for s in main_ids]
        S = qv.method_scores(panel.data(main_ids, sit_tr, tr), dm, labels, panel.R.shape[0], q, kappa, delta)
        oc = {s: panel.outcomes(s, te, s3_te) for s in main_ids}
        best = min(o["cvar95_rt"] for o in oc.values())
        for m in ["Proposed (kappa=0)", "Proposed", "TOPSIS", "Entropy-TOPSIS", "CRITIC-TOPSIS"]:
            c = main_ids[int(np.argmax(S[m]))]
            rows.append({"fold": fold, "method": m, "choice_id": int(c),
                         "test_cvar95_rt": oc[c]["cvar95_rt"], "regret": oc[c]["cvar95_rt"] - best})
    return pd.DataFrame(rows)
