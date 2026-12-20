"""qcs_robust.py — Step 4c: answers to review points 4-6.
(4) leakage-free held-out validation: cohort, situations, weights and Delta all estimated on training slices;
(5) sensitivity of the winner to the illustrative decision-maker inputs (C5-C7, importance, mu);
(6) provider-block-aware statistics: pigeonhole (crossed) bootstrap and leave-one-block-out.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import qcs_core as qc
import qcs_quantum as qq
import qcs_experiments as qx
import qcs_validation as qv

SIT = qc.SITUATIONS


# ---------------- (4) cohort from training slices only ----------------
def select_cohort(RT, TP, slices, size=10, min_common=40, rt_fail_at=19.9):
    """Step-1 cohort rule, applied to the given slices only: seed = user with most complete services;
    users added greedily by Spearman correlation of per-service median RT with the seed."""
    R = np.asarray(RT[:, :, slices], dtype=np.float32); Tq = np.asarray(TP[:, :, slices], dtype=np.float32)
    rec = np.isfinite(R) & np.isfinite(Tq)
    present = rec & (R > 0)
    ok = present & ~((R >= rt_fail_at) | (Tq < 0))
    complete = rec.all(axis=2)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(ok, R, np.float32(np.nan)), axis=2)
    del R, Tq
    seed = int(np.argmax(complete.sum(1)))

    def spearman(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return np.nan if m.sum() < 30 else pd.Series(a[m]).rank().corr(pd.Series(b[m]).rank())
    sims = []
    for u in range(med.shape[0]):
        if u == seed:
            continue
        both = complete[seed] & complete[u]
        if both.sum() < min_common:
            continue
        sims.append((u, spearman(np.where(both, med[seed], np.nan), med[u])))
    sims = sorted([x for x in sims if np.isfinite(x[1])], key=lambda x: -x[1])
    cohort, common = [seed], complete[seed].copy()
    for u, r in sims:
        if len(cohort) >= size:
            break
        if (common & complete[u]).sum() >= min_common:
            cohort.append(u); common &= complete[u]
    return np.array(cohort), np.where(common)[0]


# ---------------- per-slice groups for bootstrap from a Panel ----------------
def panel_groups(panel, sids, labels, sit_slices, train_slices):
    """{(situation, label, criterion): {slice: values}} built from training slices only."""
    G = {}
    for sid, lab in zip(sids, labels):
        k = panel.pos[int(sid)]
        okk = panel.ok[:, k, :][:, train_slices]
        med = np.median(panel.R[:, k, :][:, train_slices][okk])
        for s, ts in sit_slices.items():
            for c in ("C1", "C2", "C3", "C4"):
                G[(s, lab, c)] = {}
            for t in ts:
                R, T = panel.R[:, k, t], panel.T[:, k, t]
                ok, pr, tpk = panel.ok[:, k, t], panel.present[:, k, t], panel.tp_ok[:, k, t]
                G[(s, lab, "C1")][int(t)] = R[ok]
                G[(s, lab, "C3")][int(t)] = T[tpk]
                if pr.sum() > 0:
                    G[(s, lab, "C2")][int(t)] = np.array([100.0 * ok.sum() / pr.sum()])
                    G[(s, lab, "C4")][int(t)] = np.array([100.0 * (ok & (R <= panel.rel_factor * med)).sum() / pr.sum()])
    slices = {s: np.asarray(ts) for s, ts in sit_slices.items()}
    return G, slices


def calibrate_delta_train(panel, sids, labels, dm, sit_tr, tr, kappa, grid, ratio=0.9, B=200, seed=1):
    """Noise-calibrated Delta from training slices only (main case-study services)."""
    G, sl = panel_groups(panel, sids, labels, sit_tr, tr)
    q = np.array([len(sit_tr[s]) for s in SIT], float); q /= q.sum()
    full = qx.all_cc(qx.draw(G, sl), dm, labels, len(panel.R), q, with_ablation=False)
    rng = np.random.default_rng(seed)
    boot = qx.stack_draws([qx.all_cc(qx.draw(G, sl, rng), dm, labels, len(panel.R), q, with_ablation=False)
                           for _ in range(B)])
    d, tab, ref = qx.choose_delta(full["CC"], boot["CC"], q, kappa, grid, ratio)
    return d, tab, ref


# ---------------- (4)+(6) validation run that keeps set membership ----------------
def make_sets(P, size, n_sets, spread_max, rng):
    found, tries, blocks = set(), 0, P.block.unique()
    while len(found) < n_sets and tries < 200 * n_sets and len(blocks) >= size:
        tries += 1
        bsel = rng.choice(blocks, size=size, replace=False)
        sids = tuple(sorted(int(rng.choice(P.loc[P.block == b, "sid"])) for b in bsel))
        med = P.set_index("sid").loc[list(sids), "train_med_rt"]
        if np.log(med.max() / med.min()) <= spread_max:
            found.add(sids)
    return sorted(found)


def eligible_pool(panel, tr, sit_tr, max_fail=0.30, min_avail=95.0, block_gap=10):
    rows = []
    for sid in panel.pool:
        k = panel.pos[int(sid)]
        pr, ok, fl = panel.present[:, k, tr], panel.ok[:, k, tr], panel.fail[:, k, tr]
        has = all(panel.ok[:, k, ts].any() and panel.tp_ok[:, k, ts].any() for ts in sit_tr.values())
        rows.append({"sid": int(sid), "train_fail": fl.sum() / max(pr.sum(), 1),
                     "train_avail": 100 * ok.sum() / max(pr.sum(), 1),
                     "train_med_rt": np.median(panel.R[:, k, tr][ok]) if ok.any() else np.nan, "has_obs": has})
    P = pd.DataFrame(rows)
    P = P[P.has_obs & (P.train_fail <= max_fail) & (P.train_avail >= min_avail) & P.train_med_rt.notna()].copy()
    P["block"] = P.sid.map(qv.provider_blocks(P.sid, block_gap))
    return P


def run_sets(panel, sets, P, sit_tr, tr, te, s3_te, dm, kappa, delta):
    q = np.array([len(sit_tr[s]) for s in SIT], float); q /= q.sum()
    blk = P.set_index("sid").block.to_dict()
    rec, oc, skipped = [], {}, 0
    for si, sids in enumerate(sets):
        if any(panel.present[:, panel.pos[int(s)], te].sum() == 0 for s in sids):
            skipped += 1; continue
        labels = [f"S{s}" for s in sids]
        S = qv.method_scores(panel.data(sids, sit_tr, tr), dm, labels, panel.R.shape[0], q, kappa, delta)
        for s in sids:
            if s not in oc:
                oc[s] = panel.outcomes(s, te, s3_te)
        best = min(oc[s]["cvar95_rt"] for s in sids)
        bstr = "|".join(str(blk[s]) for s in sids)
        for meth, sc in S.items():
            ch = sids[int(np.argmax(sc))]
            rec.append({"set": si, "method": meth, "choice": ch, "blocks": bstr,
                        "regret": oc[ch]["cvar95_rt"] - best})
    return pd.DataFrame(rec), skipped


# ---------------- (6) block-aware statistics ----------------
def pigeonhole_ci(diff, set_blocks, B=2000, seed=0):
    """Crossed ('pigeonhole') bootstrap: resample provider blocks with replacement; each set is
    weighted by the product of the multiplicities of its blocks. Returns mean diff and 95% CI."""
    rng = np.random.default_rng(seed)
    blocks = sorted({b for bs in set_blocks for b in bs})
    idx = {b: i for i, b in enumerate(blocks)}
    M = np.array([[idx[b] for b in bs] for bs in set_blocks])
    diff = np.asarray(diff, float)
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
        w = np.prod(mult[M], axis=1).astype(float)
        if w.sum() > 0:
            reps.append(np.sum(w * diff) / w.sum())
    reps = np.array(reps)
    return float(diff.mean()), np.percentile(reps, [2.5, 97.5]), float(np.mean(reps < 0))


def pigeonhole_ratio_ci(a, b, set_blocks, B=2000, seed=0):
    """CI of the regret reduction 1 - mean(a)/mean(b) under the crossed bootstrap."""
    rng = np.random.default_rng(seed)
    blocks = sorted({x for bs in set_blocks for x in bs})
    idx = {x: i for i, x in enumerate(blocks)}
    M = np.array([[idx[x] for x in bs] for bs in set_blocks])
    a, b = np.asarray(a, float), np.asarray(b, float)
    reps = []
    for _ in range(B):
        mult = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks))
        w = np.prod(mult[M], axis=1).astype(float)
        if w.sum() > 0 and np.sum(w * b) > 0:
            reps.append(100 * (1 - np.sum(w * a) / np.sum(w * b)))
    return 100 * (1 - a.mean() / b.mean()), np.percentile(reps, [2.5, 97.5])


def leave_one_block_out(a, b, set_blocks):
    """Regret reduction and Wilcoxon p after dropping every set that contains a given block."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rows = []
    for blk in sorted({x for bs in set_blocks for x in bs}):
        keep = np.array([blk not in bs for bs in set_blocks])
        if keep.sum() < 10:
            rows.append({"dropped_block": blk, "n_sets": int(keep.sum()), "reduction_pct": np.nan, "p_wilcoxon": np.nan})
            continue
        d = a[keep] - b[keep]
        p = 1.0 if np.allclose(d, 0) else wilcoxon(a[keep], b[keep], zero_method="zsplit").pvalue
        rows.append({"dropped_block": blk, "n_sets": int(keep.sum()),
                     "reduction_pct": 100 * (1 - a[keep].mean() / b[keep].mean()), "p_wilcoxon": float(p)})
    return pd.DataFrame(rows)


# ---------------- (5) sensitivity to illustrative DM inputs ----------------
TERMS = list(qc.TERMS)
CONFS = list(qc.CONF)


def random_dm(dm_base, labels, rng, vary=("cost", "ratings", "importance")):
    d = dict(dm_base)
    r = dm_base["ratings"].copy()
    if "cost" in vary:
        lo, hi = sorted([dm_base["H"]["C5"], dm_base["L"]["C5"]])
        r["C5_cost_usd_month"] = [str(round(x, 2)) for x in rng.uniform(lo, hi, len(labels))]
    if "ratings" in vary:
        r["C6_term"] = rng.choice(TERMS, len(labels)); r["C6_conf"] = rng.choice(CONFS, len(labels))
        for s in SIT:
            r[f"C7_{s}_term"] = rng.choice(TERMS, len(labels)); r[f"C7_{s}_conf"] = rng.choice(CONFS, len(labels))
    d["ratings"] = r
    if "importance" in vary:
        d["importance"] = rng.integers(1, 10, len(qc.CRITERIA)).astype(float)
    return d
