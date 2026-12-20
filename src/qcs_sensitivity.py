"""qcs_sensitivity.py — Step 4d: robustness of QRiCS to parameter choices and experimental settings.
(a) case study: one-at-a-time changes of CPT, reference points, LDFS quantiles, Wilson level, confidence values;
(b) held-out (leakage-free protocol of Step 4c): set size, cohort, situation thresholds and parameter settings.
"""
import copy
from contextlib import contextmanager
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
import qcs_core as qc
import qcs_quantum as qq
import qcs_experiments as qx
import qcs_validation as qv
import qcs_robust as qr

SIT = qc.SITUATIONS


@contextmanager
def ldfs_settings(quantile=None, wilson_level=None, conf=None):
    """Temporarily change the LDFS construction rules (restored on exit)."""
    saved_meas, saved_def, saved_conf = qc.ldfs_measured, qc.wilson_interval.__defaults__, dict(qc.CONF)
    try:
        if quantile is not None:
            lo = float(quantile)

            def meas(z):
                z = np.asarray(z, float)
                return float(np.percentile(z, 100 * lo)), float(1.0 - np.percentile(z, 100 * (1 - lo))), 1.0
            qc.ldfs_measured = meas
        if wilson_level is not None:
            qc.wilson_interval.__defaults__ = (float(norm.ppf(0.5 + wilson_level / 2)),)
        if conf is not None:
            qc.CONF.clear(); qc.CONF.update(conf)
        yield
    finally:
        qc.ldfs_measured = saved_meas
        qc.wilson_interval.__defaults__ = saved_def
        qc.CONF.clear(); qc.CONF.update(saved_conf)


def dm_variant(dm, **kw):
    d = copy.deepcopy(dm)
    if "ab" in kw: d["alpha"] = d["beta"] = kw["ab"]
    if "lam" in kw: d["lam"] = kw["lam"]
    if "gamma" in kw: d["gp"], d["gm"] = kw["gamma"]
    if "r" in kw: d["r"] = {c: kw["r"] for c in d["r"]}
    if "mu" in kw: d["mu"] = kw["mu"]
    return d


# name -> (dm changes, ldfs changes)
CASE_VARIANTS = {
    "Baseline (paper settings)": ({}, {}),
    "CPT curvature alpha=beta=0.70": ({"ab": 0.70}, {}),
    "CPT curvature alpha=beta=1.00": ({"ab": 1.00}, {}),
    "Loss aversion lambda=1.50": ({"lam": 1.50}, {}),
    "Loss aversion lambda=3.00": ({"lam": 3.00}, {}),
    "No probability weighting (gamma=1)": ({"gamma": (1.0, 1.0)}, {}),
    "Strong probability weighting (gamma=0.5)": ({"gamma": (0.5, 0.5)}, {}),
    "Reference points r=0.3": ({"r": 0.3}, {}),
    "Reference points r=0.7": ({"r": 0.7}, {}),
    "LDFS quantiles 5/95%": ({}, {"quantile": 0.05}),
    "LDFS quantiles 20/80%": ({}, {"quantile": 0.20}),
    "Wilson level 80%": ({}, {"wilson_level": 0.80}),
    "Wilson level 95%": ({}, {"wilson_level": 0.95}),
    "Confidence values 1/0.9/0.8": ({}, {"conf": {"High": 1.0, "Medium": 0.9, "Low": 0.8}}),
    "Confidence values 1/0.7/0.4": ({}, {"conf": {"High": 1.0, "Medium": 0.7, "Low": 0.4}}),
}


def case_study(full, dm, labels, n_obs, q, kappa, delta):
    rows, base = [], None
    for name, (dmk, lk) in CASE_VARIANTS.items():
        with ldfs_settings(**lk):
            for scen, d in (("scenario", dm_variant(dm, **dmk)), ("measured only", qx.neutral_dm(dm_variant(dm, **dmk)))):
                CC = qx.proposed_cc(full, d, labels, n_obs)[0]
                core, qs = CC @ q, qq.q_score(CC, q, kappa, delta)
                if base is None:
                    base = {}
                if name == "Baseline (paper settings)":
                    base[scen] = (core, qs)
                rows.append({"variant": name, "inputs": scen,
                             "core_order": qx.order_str(core, labels), "core_winner": labels[int(np.argmax(core))],
                             "core_tau": qx.kendall(core, base[scen][0]),
                             "qrics_order": qx.order_str(qs, labels), "qrics_winner": labels[int(np.argmax(qs))],
                             "qrics_tau": qx.kendall(qs, base[scen][1])})
    return pd.DataFrame(rows)


# ---------------- held-out robustness ----------------
def select_cohort_rank(RT, TP, slices, seed_rank=0, size=10, min_common=40, rt_fail_at=19.9):
    """qcs_robust.select_cohort with the seed taken as the user of rank `seed_rank` by completeness."""
    R = np.asarray(RT[:, :, slices], dtype=np.float32); Tq = np.asarray(TP[:, :, slices], dtype=np.float32)
    complete = (np.isfinite(R) & np.isfinite(Tq)).all(axis=2)
    del R, Tq
    order = np.argsort(-complete.sum(1), kind="stable")
    seed = int(order[seed_rank])
    return _cohort_from_seed(RT, TP, slices, seed, size, min_common, rt_fail_at)


def _cohort_from_seed(RT, TP, slices, seed, size, min_common, rt_fail_at):
    import warnings
    R = np.asarray(RT[:, :, slices], dtype=np.float32); Tq = np.asarray(TP[:, :, slices], dtype=np.float32)
    rec = np.isfinite(R) & np.isfinite(Tq)
    ok = rec & (R > 0) & ~((R >= rt_fail_at) | (Tq < 0))
    complete = rec.all(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(ok, R, np.float32(np.nan)), axis=2)
    del R, Tq

    def sp(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return np.nan if m.sum() < 30 else pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank())
    sims = []
    for u in range(med.shape[0]):
        if u == seed:
            continue
        both = complete[seed] & complete[u]
        if both.sum() >= min_common:
            sims.append((u, sp(np.where(both, med[seed], np.nan), med[u])))
    sims = sorted([x for x in sims if np.isfinite(x[1])], key=lambda x: -x[1])
    cohort, common = [seed], complete[seed].copy()
    for u, r in sims:
        if len(cohort) >= size:
            break
        if (common & complete[u]).sum() >= min_common:
            cohort.append(u); common &= complete[u]
    return np.array(cohort), np.where(common)[0]


BASELINES = ["TOPSIS", "Entropy-TOPSIS", "CRITIC-TOPSIS"]
CORE = "Proposed (kappa=0)"


def summarise(r):
    """Per-config summary: mean regrets, reduction of QRiCS-core vs the TOPSIS variants, tests."""
    piv = r.pivot_table(index="set", columns="method", values="regret")
    blocks = r.drop_duplicates("set").set_index("set").loc[piv.index, "blocks"].str.split("|").tolist()
    out = {"n_sets": int(len(piv)), "n_blocks": len({b for bs in blocks for b in bs}),
           "regret_core": piv[CORE].mean(), "regret_qrics": piv["Proposed"].mean(),
           "regret_meanSD": piv["Mean-SD rule"].mean()}
    for b in BASELINES:
        a, o = piv[CORE].to_numpy(), piv[b].to_numpy()
        out[f"regret_{b}"] = o.mean()
        out[f"red_{b}"] = 100 * (1 - a.mean() / o.mean()) if o.mean() > 0 else np.nan
        out[f"p_{b}"] = 1.0 if np.allclose(a, o) else float(wilcoxon(a, o, zero_method="zsplit").pvalue)
        out[f"boot_better_{b}"], out[f"boot_valid_{b}"] = pigeonhole_share(a - o, blocks, B=1000)
    return out


def pigeonhole_share(diff, set_blocks, B=1000, seed=0):
    """Share of provider-bootstrap replicates in which the mean difference is < 0 (QRiCS-core better).
    A replicate counts only if at least one set keeps all its blocks; with large sets this can be rare,
    so the number of valid replicates is returned too (NaN share if none)."""
    rng = np.random.default_rng(seed)
    blocks = sorted({x for bs in set_blocks for x in bs})
    idx = {x: i for i, x in enumerate(blocks)}
    M = np.array([[idx[x] for x in bs] for bs in set_blocks])
    diff = np.asarray(diff, float)
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
        w = np.prod(mult[M], axis=1).astype(float)
        if w.sum() > 0:
            reps.append(np.sum(w * diff) / w.sum())
    if not reps:
        return np.nan, 0
    return float(np.mean(np.array(reps) < 0)), len(reps)
