"""qcs_core.py — Steps 0-5 of the risk-aware cloud service selection framework.

Step 0 eligibility | Step 1 anchored normalisation | Step 2 LDFS numbers |
Step 3 Deng-entropy x discrimination weights | Step 4 CPT values |
Step 5 TOPSIS with absolute ideals.
Ablation switches (ldfs, deng, cpt, abs_ideal) are used in Step 4 of the work plan.
"""
import re
import numpy as np
import pandas as pd

TERMS = {"VG": (0.90, 0.05), "G": (0.75, 0.15), "F": (0.55, 0.30), "P": (0.30, 0.60), "VP": (0.10, 0.85)}
CONF = {"High": 1.0, "Medium": 0.8, "Low": 0.6}
MEASURED = ["C1", "C2", "C3", "C4"]
RATES = ["C2", "C4"]          # success-rate criteria (availability, reliability) in %
WILSON_Z = 1.6449             # two-sided 90% interval
CRITERIA = ["C1", "C2", "C3", "C4", "C5", "C6", "C7"]
SITUATIONS = ["S1", "S2", "S3"]


# ---------------- Step 1: anchored normalisation ----------------
def anchor_normalise(x, L, H):
    """z = clip((x-L)/(H-L), 0, 1). Works for cost criteria because L > H there."""
    if H == L:
        raise ValueError("anchors L and H must differ")
    return np.clip((np.asarray(x, float) - L) / (H - L), 0.0, 1.0)


# ---------------- Step 2: LDFS numbers ----------------
def ldfs_measured(z):
    """A = 10th percentile of z, U = 1 - 90th percentile, kappa = 1 (spread -> hesitation)."""
    z = np.asarray(z, float)
    return float(np.percentile(z, 10)), float(1.0 - np.percentile(z, 90)), 1.0


def wilson_interval(p_hat, n, zq=WILSON_Z):
    """Wilson score interval for a binomial proportion (n trials)."""
    if n <= 0:
        return 0.0, 1.0
    den = 1 + zq ** 2 / n
    centre = (p_hat + zq ** 2 / (2 * n)) / den
    half = zq * np.sqrt(p_hat * (1 - p_hat) / n + zq ** 2 / (4 * n ** 2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def ldfs_rate(pct_values, n_per_obs, L, H):
    """Rate criteria: A = anchored Wilson lower bound, U = 1 - anchored upper bound, kappa = 1.
    Rare failures (in < 10% of slices) remain visible, and fewer calls give more hesitation."""
    vals = np.asarray(pct_values, float) / 100.0
    n = vals.size * n_per_obs
    lo, hi = wilson_interval(float(vals.mean()), n)
    A = float(anchor_normalise(100 * lo, L, H))
    U = float(1.0 - anchor_normalise(100 * hi, L, H))
    return A, U, 1.0


def ldfs_single(z):
    return float(z), float(1.0 - z), 1.0


def ldfs_rated(term, conf):
    A, U = TERMS[str(term).strip()]
    return A, U, CONF[str(conf).strip()]


def ldfs_valid(A, U, k, tol=1e-12):
    a = b = k / 2.0                       # balanced reference parameters
    return (0 <= A <= 1 + tol and 0 <= U <= 1 + tol and A + U <= 1 + tol and 0 < k <= 1 + tol
            and a + b <= 1 + tol and a * A + b * U <= 1 + tol)


def score_t(A, U):
    """Normalised Riaz-Hashmi score for balanced reference parameters: (1 + A - U) / 2."""
    return (1.0 + A - U) / 2.0


# ---------------- Step 3: Deng entropy and weights ----------------
def masses(A, U, k):
    mp, mm = k * A, k * U
    return mp, mm, max(0.0, 1.0 - k * (A + U))


def deng_entropy_norm(mp, mm, mt):
    """Deng entropy on the frame {+,-}, divided by its maximum log2(5)."""
    def h(m, card):
        return 0.0 if m <= 0 else -m * np.log2(m / (2 ** card - 1))
    return (h(mp, 1) + h(mm, 1) + h(mt, 2)) / np.log2(5)


def criterion_weights(t, e, importance, mu, deng=True):
    """t, e: (n_services, n_criteria). Returns w, w_sub, w_obj, E, d, fallback flag."""
    t, e = np.asarray(t, float), np.asarray(e, float)
    E = e.mean(axis=0)
    d = t.std(axis=0, ddof=0)
    raw = (1.0 - E) * d if deng else d.copy()
    fallback = bool(raw.sum() <= 1e-15)
    w_obj = np.full(raw.size, 1.0 / raw.size) if fallback else raw / raw.sum()
    w_sub = np.asarray(importance, float)
    w_sub = w_sub / w_sub.sum()
    return mu * w_sub + (1.0 - mu) * w_obj, w_sub, w_obj, E, d, fallback


# ---------------- Step 4: Cumulative Prospect Theory ----------------
def v_fun(x, alpha, beta, lam):
    x = np.asarray(x, float)
    return np.where(x >= 0, np.abs(x) ** alpha, -lam * np.abs(x) ** beta)


def w_fun(p, g):
    p = np.clip(np.asarray(p, float), 0.0, 1.0)
    num = p ** g
    return num / (num + (1.0 - p) ** g) ** (1.0 / g)


def _rank_part(x, p, g, alpha, beta, lam):
    c = np.clip(np.cumsum(p), 0.0, 1.0)                   # clip: round-off otherwise gives NaN
    c_prev = np.concatenate([[0.0], c[:-1]])
    return float(np.sum((w_fun(c, g) - w_fun(c_prev, g)) * v_fun(x, alpha, beta, lam)))


def cpt_value(x, p, alpha, beta, lam, gp, gm):
    """Tversky-Kahneman (1992) CPT: gains ranked best-first, losses worst-first."""
    x, p = np.asarray(x, float), np.asarray(p, float)
    keep = p > 0
    x, p = x[keep], p[keep]
    V = 0.0
    g = x > 0
    if g.any():
        o = np.argsort(-x[g], kind="stable")
        V += _rank_part(x[g][o], p[g][o], gp, alpha, beta, lam)
    l = x < 0
    if l.any():
        o = np.argsort(x[l], kind="stable")
        V += _rank_part(x[l][o], p[l][o], gm, alpha, beta, lam)
    return V


# ---------------- Step 5: TOPSIS ----------------
def topsis(V, w, r, alpha, beta, lam, abs_ideal=True):
    """V: (n_services, n_criteria). Absolute ideals v(1-r), v(-r) or relative (best/worst observed)."""
    V, w, r = np.asarray(V, float), np.asarray(w, float), np.asarray(r, float)
    if abs_ideal:
        Vp, Vm = v_fun(1.0 - r, alpha, beta, lam), v_fun(-r, alpha, beta, lam)
    else:
        Vp, Vm = V.max(axis=0), V.min(axis=0)
    Dp = np.sqrt(np.sum((w * (V - Vp)) ** 2, axis=1))
    Dm = np.sqrt(np.sum((w * (V - Vm)) ** 2, axis=1))
    den = Dp + Dm
    return np.where(den > 0, Dm / np.where(den > 0, den, 1.0), 0.5)


# ---------------- Inputs ----------------
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def load_dm(crit_df, rat_df, risk):
    crit = crit_df.set_index("criterion").loc[CRITERIA]
    dm = {"L": crit.L_worst_acceptable.map(_num).to_dict(),
          "H": crit.H_ideal.map(_num).to_dict(),
          "r": crit.r_reference_in_0to1.map(_num).to_dict(),
          "importance": crit.importance_1to9.map(_num).to_numpy(),
          "rules": crit.mandatory_rule.fillna("").astype(str).to_dict(),
          "ratings": rat_df.set_index("service"),
          "alpha": risk["alpha"], "beta": risk["beta"], "lam": risk["lambda"],
          "gp": risk["gamma_plus"], "gm": risk["gamma_minus"],
          "mu": risk.get("mu_subjective_weight_mix", 0.5)}
    bad = [c for c in MEASURED + ["C5"] if np.isnan(dm["L"][c]) or np.isnan(dm["H"][c])]
    bad += [c for c in CRITERIA if np.isnan(dm["r"][c]) or not 0 <= dm["r"][c] <= 1]
    if bad or np.isnan(dm["importance"]).any():
        raise ValueError(f"dm_criteria.csv incomplete for {sorted(set(bad))} or importance")
    return dm


# ---------------- Step 0: eligibility ----------------
def eligibility(obs, dm, services):
    """Mandatory rules like 'overall availability >= 95%' -> overall mean of that criterion."""
    rows = []
    for c, rule in dm["rules"].items():
        m = re.search(r"(>=|<=)\s*([-\d.]+)", rule)
        if not m:
            continue
        op, thr = m.group(1), float(m.group(2))
        for s in services:
            val = (float(dm["ratings"].loc[s, "C5_cost_usd_month"]) if c == "C5"
                   else float(obs[(obs.service == s) & (obs.criterion == c)].value.mean()))
            ok = val >= thr if op == ">=" else val <= thr
            rows.append({"service": s, "criterion": c, "rule": rule, "overall_value": val, "pass": ok})
    rep = pd.DataFrame(rows, columns=["service", "criterion", "rule", "overall_value", "pass"])
    failed = set(rep.loc[~rep["pass"], "service"]) if len(rep) else set()
    return [s for s in services if s not in failed], rep


# ---------------- Steps 1-5 for one situation ----------------
def evaluate_situation(obs_s, dm, services, situation, tp_baseline, n_per_obs,
                       ldfs=True, deng=True, cpt=True, abs_ideal=True, rate_ldfs=True):
    """Returns dict with CC (n_services,), V, w, and the LDFS/entropy table.
    C3 is throughput retention: TP / the service's own median TP in S1 (cancels payload size)."""
    a, b, lam, gp, gm = dm["alpha"], dm["beta"], dm["lam"], dm["gp"], dm["gm"]
    if not cpt:
        a = b = lam = gp = gm = 1.0
    r = np.array([dm["r"][c] for c in CRITERIA])
    n, m = len(services), len(CRITERIA)
    A = np.zeros((n, m)); U = np.zeros((n, m)); K = np.ones((n, m))
    V = np.zeros((n, m)); E = np.zeros((n, m))
    for i, s in enumerate(services):
        rat = dm["ratings"].loc[s]
        for j, c in enumerate(CRITERIA):
            if c in MEASURED:
                x = obs_s[(obs_s.service == s) & (obs_s.criterion == c)].value.to_numpy()
                if x.size == 0:
                    raise ValueError(f"no observations for {s} {c} {situation}")
                if c == "C3":
                    x = x / tp_baseline[s]
                z = anchor_normalise(x, dm["L"][c], dm["H"][c])
                if not ldfs:
                    A[i, j], U[i, j], K[i, j] = ldfs_single(z.mean())
                elif c in RATES and rate_ldfs:
                    A[i, j], U[i, j], K[i, j] = ldfs_rate(x, n_per_obs, dm["L"][c], dm["H"][c])
                else:
                    A[i, j], U[i, j], K[i, j] = ldfs_measured(z)
                outcomes, probs = z - r[j], np.full(z.size, 1.0 / z.size)
            elif c == "C5":
                z = float(anchor_normalise(float(rat["C5_cost_usd_month"]), dm["L"][c], dm["H"][c]))
                A[i, j], U[i, j], K[i, j] = ldfs_single(z)
                outcomes, probs = np.array([z - r[j]]), np.array([1.0])
            else:
                term, conf = ((rat["C6_term"], rat["C6_conf"]) if c == "C6" else
                              (rat[f"C7_{situation}_term"], rat[f"C7_{situation}_conf"]))
                A[i, j], U[i, j], K[i, j] = ldfs_rated(term, conf)
                if not ldfs:
                    A[i, j], U[i, j], K[i, j] = ldfs_single(score_t(A[i, j], U[i, j]))
                mp, mm, mt = masses(A[i, j], U[i, j], K[i, j])
                outcomes, probs = np.array([1 - r[j], -r[j], 0.0]), np.array([mp, mm, mt])
            mp, mm, mt = masses(A[i, j], U[i, j], K[i, j])
            E[i, j] = deng_entropy_norm(mp, mm, mt)
            V[i, j] = (cpt_value(outcomes, probs, a, b, lam, gp, gm) if cpt
                       else float(np.sum(outcomes * probs)))
    T = score_t(A, U)
    w, w_sub, w_obj, Ej, dj, fb = criterion_weights(T, E, dm["importance"], dm["mu"], deng=deng)
    CC = topsis(V, w, r, a, b, lam, abs_ideal=abs_ideal)
    tab = pd.DataFrame([{"situation": situation, "service": s, "criterion": c, "A": A[i, j], "U": U[i, j],
                         "kappa": K[i, j], "t": T[i, j], "deng_e": E[i, j], "V": V[i, j]}
                        for i, s in enumerate(services) for j, c in enumerate(CRITERIA)])
    wtab = pd.DataFrame({"situation": situation, "criterion": CRITERIA, "w_sub": w_sub, "w_obj": w_obj,
                         "w": w, "E_j": Ej, "d_j": dj, "equal_weight_fallback": fb})
    return {"CC": CC, "V": V, "w": w, "table": tab, "weights": wtab}


def tp_baselines(obs, services):
    """Median throughput of each service in the normal situation S1 (payload-size reference)."""
    b = obs[(obs.situation == "S1") & (obs.criterion == "C3")].groupby("service").value.median()
    return {s: float(b[s]) for s in services}


def run_steps_0_to_5(obs, dm, services, n_per_obs, **switches):
    """Returns eligible services, eligibility report, CC DataFrame (service x S1..S3), tables.
    n_per_obs: calls behind one per-slice rate value (= cohort size)."""
    elig, rep = eligibility(obs, dm, services)
    if not elig:
        raise ValueError("no service passes the mandatory rules (Step 0)")
    cc, tabs, wts = {}, [], []
    for s in SITUATIONS:
        out = evaluate_situation(obs[obs.situation == s], dm, elig, s, tp_baselines(obs, elig),
                                 n_per_obs, **switches)
        cc[s] = out["CC"]; tabs.append(out["table"]); wts.append(out["weights"])
    CC = pd.DataFrame(cc, index=pd.Index(elig, name="service"))
    return elig, rep, CC, pd.concat(tabs, ignore_index=True), pd.concat(wts, ignore_index=True)
