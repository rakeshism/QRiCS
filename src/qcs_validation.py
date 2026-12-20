"""qcs_validation.py — Step 4b: out-of-sample (temporal hold-out) validation on many real service sets,
and a fair stability comparison on measured criteria only.

Decision on training slices -> realised QoS of the chosen service on held-out slices.
All methods get identical inputs; C5-C7 are set identical for every service (WS-DREAM has no such data,
and held-out outcomes can only judge measured QoS).
"""
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, binomtest
import qcs_core as qc
import qcs_quantum as qq
import qcs_experiments as qx

SIT = qc.SITUATIONS


# ---------------- masks and pool ----------------
def masks(RT, TP, rt_fail_at=19.9):
    recorded = np.isfinite(RT) & np.isfinite(TP)
    present = recorded & (RT > 0)
    fail = present & (RT >= rt_fail_at)
    ok = present & ~fail
    tp_ok = ok & (TP > 0)
    return recorded, present, fail, ok, tp_ok


def provider_blocks(ids, gap=10):
    ids = np.sort(np.asarray(ids))
    blk = np.concatenate([[0], np.cumsum(np.diff(ids) >= gap)])
    return dict(zip(ids.tolist(), blk.tolist()))


def situations_for(slices, env_fail, env_mrt, s3=0.2, s2=0.2):
    """Same rule as Step 1, applied to a subset of slices: S3 = top failure share (ties: higher RT),
    S2 = next highest median RT, S1 = rest."""
    slices = np.asarray(slices)
    n3, n2 = int(round(s3 * slices.size)), int(round(s2 * slices.size))
    fs, mr = env_fail[slices], np.nan_to_num(env_mrt[slices])
    o3 = np.lexsort((-mr, -fs))
    S3 = slices[o3[:n3]]
    rest = np.setdiff1d(slices, S3)
    S2 = rest[np.argsort(-np.nan_to_num(env_mrt[rest]), kind="stable")[:n2]]
    S1 = np.setdiff1d(rest, S2)
    return {"S1": np.sort(S1), "S2": np.sort(S2), "S3": np.sort(S3)}


# ---------------- data for one service set on given slices ----------------
class Panel:
    """Cohort x pool x slice arrays for fast extraction."""
    def __init__(self, RT, TP, users, pool, rt_fail_at=19.9, rel_factor=2.0):
        ix = np.ix_(users, pool, np.arange(RT.shape[2]))
        self.R, self.T = RT[ix].astype(float), TP[ix].astype(float)
        _, self.present, self.fail, self.ok, self.tp_ok = masks(self.R, self.T, rt_fail_at)
        self.pool = np.asarray(pool); self.pos = {int(s): k for k, s in enumerate(pool)}
        self.rel_factor, self.rt_fail_at = rel_factor, rt_fail_at

    def env(self):
        """Per-slice environment state over all pool services: failure share, median RT of ok calls."""
        fs = self.fail.sum((0, 1)) / np.maximum(self.present.sum((0, 1)), 1)
        mr = np.array([np.median(self.R[:, :, t][self.ok[:, :, t]]) if self.ok[:, :, t].any() else np.nan
                       for t in range(self.R.shape[2])])
        return fs, mr

    def data(self, sids, sit_slices, train_slices):
        """qcs_experiments-style dict {(situation, label, criterion): values} from training slices only."""
        out = {}
        for sid in sids:
            k, lab = self.pos[int(sid)], f"S{sid}"
            okk = self.ok[:, k, :][:, train_slices]
            med = np.median(self.R[:, k, :][:, train_slices][okk])
            for s, ts in sit_slices.items():
                R, T = self.R[:, k, ts], self.T[:, k, ts]
                ok, pr, tpk = self.ok[:, k, ts], self.present[:, k, ts], self.tp_ok[:, k, ts]
                npres = pr.sum(0); keep = npres > 0
                out[(s, lab, "C1")] = R[ok]
                out[(s, lab, "C3")] = T[tpk]
                out[(s, lab, "C2")] = (100.0 * ok.sum(0)[keep] / npres[keep])
                out[(s, lab, "C4")] = (100.0 * (ok & (R <= self.rel_factor * med)).sum(0)[keep] / npres[keep])
        return out

    def outcomes(self, sid, test_slices, test_s3):
        """Realised QoS on held-out slices (higher-is-better flags in OUTCOMES)."""
        k = self.pos[int(sid)]
        pr, ok = self.present[:, k, test_slices], self.ok[:, k, test_slices]
        R = self.R[:, k, test_slices]
        eff = np.where(ok, R, 20.0)[pr]                       # failed call counts as the 20 s timeout
        tail = np.sort(eff)[-max(1, int(np.ceil(0.05 * eff.size))):]
        p3, o3 = self.present[:, k, test_s3], self.ok[:, k, test_s3]
        per_slice_fail = (pr & ~ok).sum(0) > 0
        return {"cvar95_rt": float(tail.mean()), "avail_all": 100.0 * ok.sum() / max(pr.sum(), 1),
                "avail_stress": 100.0 * o3.sum() / max(p3.sum(), 1),
                "slices_with_failure": 100.0 * per_slice_fail.mean(),
                "median_rt": float(np.median(R[ok])) if ok.any() else np.nan}


OUTCOMES = {"cvar95_rt": False, "avail_stress": True, "avail_all": True, "slices_with_failure": False}


def neutral_ratings(labels):
    r = pd.DataFrame({"service": labels, "C5_cost_usd_month": "50", "C6_term": "G", "C6_conf": "Medium"})
    for s in SIT:
        r[f"C7_{s}_term"], r[f"C7_{s}_conf"] = "G", "Medium"
    return r.set_index("service")


def method_scores(data, dm_base, labels, n_per_obs, q, kappa, delta, delta_strong=0.1):
    dm = dict(dm_base); dm["ratings"] = neutral_ratings(labels)
    cc_out = qx.all_cc(data, dm, labels, n_per_obs, q, with_ablation=False)
    S = qx.scores_from(cc_out, q, kappa, delta)
    S[f"Proposed (Delta={delta_strong})"] = qq.q_score(cc_out["CC"], q, kappa, delta_strong)
    S["Proposed - CPT"] = qq.q_score(qx.proposed_cc(data, dm, labels, n_per_obs, cpt=False)[0], q, kappa, delta)
    return S


# ---------------- statistics ----------------
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = p.size
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


def paired_tests(reg, ref, others):
    """Wilcoxon signed-rank (zsplit) of regret: ref vs each other method; Holm-adjusted."""
    rows = []
    for m in others:
        d = reg[ref] - reg[m]
        if np.allclose(d, 0):
            rows.append({"vs": m, "median_diff": 0.0, "mean_diff": 0.0, "p": 1.0}); continue
        p = wilcoxon(reg[ref], reg[m], zero_method="zsplit").pvalue
        rows.append({"vs": m, "median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)), "p": float(p)})
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p)
    return t


def disagreement(choices, outc, a, b, metric="cvar95_rt"):
    """Sets where methods a and b choose differently: share where a's choice is better on `metric`."""
    hib = OUTCOMES[metric]
    diff = [i for i in range(len(choices)) if choices[i][a] != choices[i][b]]
    if not diff:
        return {"pair": f"{a} vs {b}", "n_sets": len(choices), "n_disagree": 0, "a_better": 0, "b_better": 0, "ties": 0, "p_sign": np.nan}
    va = np.array([outc[i][choices[i][a]][metric] for i in diff]); vb = np.array([outc[i][choices[i][b]][metric] for i in diff])
    better = va > vb if hib else va < vb; worse = va < vb if hib else va > vb
    nb, nw = int(better.sum()), int(worse.sum())
    p = binomtest(nb, nb + nw, 0.5).pvalue if nb + nw else np.nan
    return {"pair": f"{a} vs {b}", "n_sets": len(choices), "n_disagree": len(diff), "a_better": nb, "b_better": nw,
            "ties": len(diff) - nb - nw, "p_sign": p}
