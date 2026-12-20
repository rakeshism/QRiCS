"""qcs_experiments.py — experiments X1-X6, ablation, baselines, bootstrap and statistics (Step 4)."""
import copy
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare
import qcs_core as qc
import qcs_quantum as qq

SIT, CR = qc.SITUATIONS, qc.CRITERIA
COST = np.array([c in ("C1", "C5") for c in CR])
TABLE1 = ["TOPSIS", "Entropy-TOPSIS", "CRITIC-TOPSIS", "IFS-TOPSIS",
          "Mean-SD rule", "Mean-SemiSD rule", "Proposed (kappa=0)", "Proposed"]
ABLATION = ["Full method", "- LDFS (crisp)", "- Wilson rate-LDFS", "- Deng weights", "- CPT (risk-neutral)",
            "- absolute ideals", "- phase (Delta=inf)", "- quantum step (kappa=0)", "Neutral C5-C7 (data only)"]


# ---------------- data handling ----------------
def group_obs(obs):
    """{(situation, service, criterion): {slice: values}} and the slices of each situation."""
    G = {}
    for key, d in obs.groupby(["situation", "service", "criterion"]):
        G[key] = {int(s): g.value.to_numpy(float) for s, g in d.groupby("slice")}
    slices = {s: np.array(sorted(obs.loc[obs.situation == s, "slice"].unique())) for s in SIT}
    return G, slices


def draw(G, slices, rng=None):
    """Full data (rng=None) or one bootstrap resample of time slices within each situation."""
    pick = {s: (sl if rng is None else rng.choice(sl, size=sl.size, replace=True)) for s, sl in slices.items()}
    out = {}
    for key, d in G.items():
        parts = [d[t] for t in pick[key[0]] if t in d]
        out[key] = np.concatenate(parts) if parts else np.array([])
    return out


def neutral_dm(dm):
    """C5-C7 identical for every service: the ranking then rests on measured data only."""
    d = copy.deepcopy(dm)
    r = d["ratings"].copy()
    r["C5_cost_usd_month"] = str(np.mean(r["C5_cost_usd_month"].astype(float)))
    r["C6_term"], r["C6_conf"] = "G", "Medium"
    for s in SIT:
        r[f"C7_{s}_term"], r[f"C7_{s}_conf"] = "G", "Medium"
    d["ratings"] = r
    return d


# ---------------- proposed pipeline on a data draw (same maths as qcs_core.evaluate_situation) ----------------
def proposed_cc(data, dm, services, n_per_obs, ldfs=True, deng=True, cpt=True, abs_ideal=True,
                rate_ldfs=True, risk=None):
    rk = {"alpha": dm["alpha"], "beta": dm["beta"], "lam": dm["lam"], "gp": dm["gp"], "gm": dm["gm"]}
    if risk: rk.update(risk)
    a, b, lam, gp, gm = rk["alpha"], rk["beta"], rk["lam"], rk["gp"], rk["gm"]
    if not cpt:
        a = b = lam = gp = gm = 1.0
    r = np.array([dm["r"][c] for c in CR])
    n, m = len(services), len(CR)
    base = {s: float(np.median(data[("S1", s, "C3")])) for s in services}
    CC, AU = np.zeros((n, 3)), {}
    for k, sit in enumerate(SIT):
        A, U, K = np.zeros((n, m)), np.zeros((n, m)), np.ones((n, m))
        V, E = np.zeros((n, m)), np.zeros((n, m))
        for i, s in enumerate(services):
            rat = dm["ratings"].loc[s]
            for j, c in enumerate(CR):
                if c in qc.MEASURED:
                    x = data[(sit, s, c)]
                    if c == "C3":
                        x = x / base[s]
                    z = qc.anchor_normalise(x, dm["L"][c], dm["H"][c])
                    if not ldfs:
                        A[i, j], U[i, j], K[i, j] = qc.ldfs_single(z.mean())
                    elif c in qc.RATES and rate_ldfs:
                        A[i, j], U[i, j], K[i, j] = qc.ldfs_rate(x, n_per_obs, dm["L"][c], dm["H"][c])
                    else:
                        A[i, j], U[i, j], K[i, j] = qc.ldfs_measured(z)
                    outc, prob = z - r[j], np.full(z.size, 1.0 / z.size)
                elif c == "C5":
                    z = float(qc.anchor_normalise(float(rat["C5_cost_usd_month"]), dm["L"][c], dm["H"][c]))
                    A[i, j], U[i, j], K[i, j] = qc.ldfs_single(z)
                    outc, prob = np.array([z - r[j]]), np.array([1.0])
                else:
                    term, conf = ((rat["C6_term"], rat["C6_conf"]) if c == "C6"
                                  else (rat[f"C7_{sit}_term"], rat[f"C7_{sit}_conf"]))
                    A[i, j], U[i, j], K[i, j] = qc.ldfs_rated(term, conf)
                    if not ldfs:
                        A[i, j], U[i, j], K[i, j] = qc.ldfs_single(qc.score_t(A[i, j], U[i, j]))
                    mp, mm, mt = qc.masses(A[i, j], U[i, j], K[i, j])
                    outc, prob = np.array([1 - r[j], -r[j], 0.0]), np.array([mp, mm, mt])
                E[i, j] = qc.deng_entropy_norm(*qc.masses(A[i, j], U[i, j], K[i, j]))
                V[i, j] = qc.cpt_value(outc, prob, a, b, lam, gp, gm) if cpt else float(np.sum(outc * prob))
        w = qc.criterion_weights(qc.score_t(A, U), E, dm["importance"], dm["mu"], deng=deng)[0]
        CC[:, k] = qc.topsis(V, w, r, a, b, lam, abs_ideal=abs_ideal)
        AU[sit] = (A, U)
    return CC, AU


# ---------------- classical baselines ----------------
def crisp_matrix(data, dm, services, sit):
    base = {s: float(np.median(data[("S1", s, "C3")])) for s in services}
    X = np.zeros((len(services), len(CR)))
    for i, s in enumerate(services):
        rat = dm["ratings"].loc[s]
        X[i, 0] = data[(sit, s, "C1")].mean()
        X[i, 1] = data[(sit, s, "C2")].mean()
        X[i, 2] = (data[(sit, s, "C3")] / base[s]).mean()
        X[i, 3] = data[(sit, s, "C4")].mean()
        X[i, 4] = float(rat["C5_cost_usd_month"])
        X[i, 5] = qc.score_t(*qc.ldfs_rated(rat["C6_term"], rat["C6_conf"])[:2])
        X[i, 6] = qc.score_t(*qc.ldfs_rated(rat[f"C7_{sit}_term"], rat[f"C7_{sit}_conf"])[:2])
    return X


def topsis_classic(X, w):
    nrm = np.sqrt((X ** 2).sum(0)); nrm[nrm == 0] = 1
    R = X / nrm * w
    best = np.where(COST, R.min(0), R.max(0)); worst = np.where(COST, R.max(0), R.min(0))
    dp, dn = np.sqrt(((R - best) ** 2).sum(1)), np.sqrt(((R - worst) ** 2).sum(1))
    return np.where(dp + dn > 0, dn / np.where(dp + dn > 0, dp + dn, 1), 0.5)


def _safe_w(d):
    d = np.clip(np.asarray(d, float), 0, None)
    return d / d.sum() if d.sum() > 1e-15 else np.full(d.size, 1 / d.size)


def entropy_weights(X):
    P = X / np.where(X.sum(0) == 0, 1, X.sum(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = -np.nansum(np.where(P > 0, P * np.log(P), 0), axis=0) / np.log(X.shape[0])
    return _safe_w(1 - e)


def critic_weights(X):
    rng = X.max(0) - X.min(0); rng[rng == 0] = 1
    Z = np.where(COST, (X.max(0) - X) / rng, (X - X.min(0)) / rng)
    sd = Z.std(0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        Rm = np.nan_to_num(np.corrcoef(Z.T), nan=0.0)
    return _safe_w(sd * (1 - Rm).sum(0))


def ifs_topsis(A, U):
    """Intuitionistic-fuzzy TOPSIS (relative ideals, Szmidt-Kacprzyk entropy weights and distance)."""
    mu, nu = A, U; pi = 1 - mu - nu
    E = (np.minimum(mu, nu) + pi) / np.maximum(np.maximum(mu, nu) + pi, 1e-12)
    w = _safe_w(1 - E.mean(0))
    bm, bn = mu.max(0), nu.min(0); wm, wn = mu.min(0), nu.max(0)
    d = lambda m2, n2: np.sqrt(0.5 * ((w * ((mu - m2) ** 2 + (nu - n2) ** 2 + (pi - (1 - m2 - n2)) ** 2)).sum(1)))
    dp, dn = d(bm, bn), d(wm, wn)
    return np.where(dp + dn > 0, dn / np.where(dp + dn > 0, dp + dn, 1), 0.5)


# ---------------- all methods for one data draw ----------------
VARIANT_SWITCHES = {"- LDFS (crisp)": dict(ldfs=False), "- Wilson rate-LDFS": dict(rate_ldfs=False),
                    "- Deng weights": dict(deng=False), "- CPT (risk-neutral)": dict(cpt=False),
                    "- absolute ideals": dict(abs_ideal=False)}


def all_cc(data, dm, services, n_per_obs, q, with_ablation=True):
    """Everything that does not depend on (kappa, Delta): CC matrices of the proposed pipeline and its
    ablation variants, and the aggregated scores of the classical baselines."""
    CC, AU = proposed_cc(data, dm, services, n_per_obs)
    out = {"CC": CC, "base": {}}
    Xs = [crisp_matrix(data, dm, services, s) for s in SIT]
    out["base"]["TOPSIS"] = np.column_stack([topsis_classic(X, np.full(7, 1 / 7)) for X in Xs]) @ q
    out["base"]["Entropy-TOPSIS"] = np.column_stack([topsis_classic(X, entropy_weights(X)) for X in Xs]) @ q
    out["base"]["CRITIC-TOPSIS"] = np.column_stack([topsis_classic(X, critic_weights(X)) for X in Xs]) @ q
    out["base"]["IFS-TOPSIS"] = np.column_stack([ifs_topsis(*AU[s]) for s in SIT]) @ q
    if with_ablation:
        out["var"] = {k: proposed_cc(data, dm, services, n_per_obs, **sw)[0] for k, sw in VARIANT_SWITCHES.items()}
        out["var"]["Neutral C5-C7 (data only)"] = proposed_cc(data, neutral_dm(dm), services, n_per_obs)[0]
    return out


def scores_from(cc_out, q, kappa, delta):
    """{method: score vector} for Table 1 methods and ablation variants at a given (kappa, Delta).
    Works on single draws (CC: n x 3) and stacked bootstrap draws (CC: B x n x 3)."""
    CC = cc_out["CC"]
    M = CC @ q
    dev = CC - M[..., None]
    S = dict(cc_out["base"])
    S["Mean-SD rule"] = M - np.sqrt((dev ** 2) @ q)
    S["Mean-SemiSD rule"] = M - np.sqrt((np.minimum(dev, 0) ** 2) @ q)
    S["Proposed (kappa=0)"] = M
    S["Proposed"] = qq.q_score(CC, q, kappa, delta)
    if "var" in cc_out:
        S["Full method"] = S["Proposed"]
        for k, v in cc_out["var"].items():
            S[k] = qq.q_score(v, q, kappa, delta)
        S["- phase (Delta=inf)"] = qq.q_score(CC, q, kappa, np.inf)
        S["- quantum step (kappa=0)"] = M
    return S


def stack_draws(draws):
    """List of all_cc outputs -> one dict with a leading bootstrap axis."""
    out = {"CC": np.stack([d["CC"] for d in draws]),
           "base": {k: np.stack([d["base"][k] for d in draws]) for k in draws[0]["base"]}}
    if "var" in draws[0]:
        out["var"] = {k: np.stack([d["var"][k] for d in draws]) for k in draws[0]["var"]}
    return out


def top1_stability(score_boot, score_full):
    return float(np.mean(np.argmax(score_boot, axis=1) == np.argmax(score_full)))


def choose_delta(CC_full, CC_boot, q, kappa, grid, ratio=0.9):
    """Noise-calibrated Delta: the smallest Delta in `grid` whose bootstrap top-1 stability is at least
    `ratio` x that of the weighted mean (kappa = 0). Returns (Delta, table). Delta = inf if none qualifies."""
    ref = top1_stability(CC_boot @ q, CC_full @ q)
    rows = []
    for d in sorted(grid, reverse=True):
        st = top1_stability(qq.q_score(CC_boot, q, kappa, d), qq.q_score(CC_full, q, kappa, d))
        rows.append({"Delta": d, "top1_stability": st, "qualifies": st >= ratio * ref,
                     "top": int(np.argmax(qq.q_score(CC_full, q, kappa, d)))})
    tab = pd.DataFrame(rows)
    ok = tab[tab.qualifies & np.isfinite(tab.Delta)]
    return (float(ok.Delta.min()) if len(ok) else np.inf), tab, ref


# ---------------- ranking statistics ----------------
def ranks(v):
    return pd.Series(v).rank(ascending=False, method="min").to_numpy(int)


def order_str(v, services):
    return " > ".join(np.array(services)[np.argsort(-np.asarray(v), kind="stable")])


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    c = ra.corr(rb)
    return 0.0 if np.isnan(c) else float(c)


def kendall(a, b):
    from scipy.stats import kendalltau
    t = kendalltau(a, b).statistic
    return 0.0 if np.isnan(t) else float(t)


def discordant_pairs(a, b):
    a, b = np.asarray(a), np.asarray(b); n = a.size
    return int(sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i in range(n) for j in range(i + 1, n)))


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
               11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391}


def friedman_nemenyi(M, names):
    """M: (blocks x methods), larger = better. Returns chi2, p, average ranks (1 = best), CD, significant pairs."""
    stat, p = friedmanchisquare(*[M[:, k] for k in range(M.shape[1])])
    R = np.vstack([pd.Series(row).rank(ascending=False).to_numpy() for row in M]).mean(0)
    k, N = M.shape[1], M.shape[0]
    cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    pairs = [(names[i], names[j], round(abs(R[i] - R[j]), 3)) for i in range(k) for j in range(i + 1, k)
             if abs(R[i] - R[j]) > cd]
    return float(stat), float(p), dict(zip(names, R.round(3))), float(cd), pairs
