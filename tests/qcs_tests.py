"""Unit tests for qcs_core (run inside the Step 2 notebook; no pytest needed)."""
import numpy as np
import pandas as pd
import qcs_core as q


def test_normalise_direction_and_clip():
    assert np.allclose(q.anchor_normalise([0.1, 0.55, 1.0, 5.0], L=1.0, H=0.1), [1, 0.5, 0, 0])   # cost
    assert np.allclose(q.anchor_normalise([70, 85, 100, 120], L=70, H=100), [0, 0.5, 1, 1])        # benefit


def test_normalise_independent_of_other_services():
    a = q.anchor_normalise([0.3, 0.5], 1.0, 0.1)
    b = q.anchor_normalise([0.3, 0.5, 0.01, 9.0], 1.0, 0.1)[:2]
    assert np.allclose(a, b)


def test_ldfs_constraints_all_inputs():
    rng = np.random.default_rng(0)
    for _ in range(500):
        z = rng.random(rng.integers(1, 50))
        assert q.ldfs_valid(*q.ldfs_measured(z))
        assert q.ldfs_valid(*q.ldfs_single(rng.random()))
    for t in q.TERMS:
        for c in q.CONF:
            A, U, k = q.ldfs_rated(t, c)
            assert q.ldfs_valid(A, U, k) and 0 <= q.score_t(A, U) <= 1


def test_spread_becomes_hesitation():
    A1, U1, _ = q.ldfs_measured(np.full(20, 0.6))
    A2, U2, _ = q.ldfs_measured(np.linspace(0.2, 1.0, 20))
    assert abs(1 - A1 - U1) < 1e-12 and (1 - A2 - U2) > 0.5


def test_deng_entropy_bounds():
    assert abs(q.deng_entropy_norm(0.2, 0.2, 0.6) - 1.0) < 1e-12          # maximum at (1,1,3)/5
    assert q.deng_entropy_norm(1.0, 0.0, 0.0) == 0.0
    rng = np.random.default_rng(1)
    for _ in range(1000):
        A, U, k = q.ldfs_measured(rng.random(10))
        e = q.deng_entropy_norm(*q.masses(A, U, k))
        assert -1e-12 <= e <= 1 + 1e-12


def test_weights_sum_and_fallback():
    rng = np.random.default_rng(2)
    w, ws, wo, *_ , fb = q.criterion_weights(rng.random((5, 7)), rng.random((5, 7)), np.arange(1, 8), 0.5)
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all() and not fb
    w, ws, wo, *_ , fb = q.criterion_weights(np.ones((5, 7)), np.zeros((5, 7)), np.ones(7), 0.5)
    assert fb and np.allclose(w, 1 / 7)


def test_cpt_reduces_to_expected_value_when_risk_neutral():
    rng = np.random.default_rng(3)
    x = rng.normal(size=30); p = rng.random(30); p /= p.sum()
    assert abs(q.cpt_value(x, p, 1, 1, 1, 1, 1) - np.sum(x * p)) < 1e-12


def test_cpt_sure_outcome_and_weighting_endpoints():
    assert abs(q.cpt_value([0.3], [1.0], 0.88, 0.88, 2.25, 0.61, 0.69) - 0.3 ** 0.88) < 1e-12
    assert abs(q.cpt_value([-0.3], [1.0], 0.88, 0.88, 2.25, 0.61, 0.69) + 2.25 * 0.3 ** 0.88) < 1e-12
    assert q.w_fun(0.0, 0.61) == 0.0 and abs(q.w_fun(1.0, 0.61) - 1.0) < 1e-12


def test_cpt_no_nan_from_roundoff():
    p = np.full(3, 1 / 3 + 1e-16)                         # cumulative sum slightly above 1
    assert np.isfinite(q.cpt_value([0.1, 0.2, 0.3], p, 0.88, 0.88, 2.25, 0.61, 0.69))


def test_loss_aversion_lowers_mixed_prospect():
    x, p = [0.4, -0.4], [0.5, 0.5]
    assert q.cpt_value(x, p, .88, .88, 2.25, .61, .69) < q.cpt_value(x, p, .88, .88, 1.0, .61, .69)


def test_topsis_bounds_and_ideal_points():
    r = np.full(7, 0.5); a, b, lam = 0.88, 0.88, 2.25
    best, worst = q.v_fun(1 - r, a, b, lam), q.v_fun(-r, a, b, lam)
    V = np.vstack([best, worst, (best + worst) / 2])
    cc = q.topsis(V, np.full(7, 1 / 7), r, a, b, lam)
    assert abs(cc[0] - 1) < 1e-12 and abs(cc[1]) < 1e-12 and 0 < cc[2] < 1


def test_absolute_ideals_removal_invariance():
    rng = np.random.default_rng(4)
    r = np.full(7, 0.5); a, b, lam = 0.88, 0.88, 2.25
    V = rng.uniform(q.v_fun(-r, a, b, lam), q.v_fun(1 - r, a, b, lam), size=(5, 7))
    w = np.full(7, 1 / 7)
    full = q.topsis(V, w, r, a, b, lam, abs_ideal=True)
    assert np.allclose(full[[0, 1, 2, 4]], q.topsis(np.delete(V, 3, 0), w, r, a, b, lam, abs_ideal=True))


def test_rated_masses_sum_to_one():
    for t in q.TERMS:
        for c in q.CONF:
            assert abs(sum(q.masses(*q.ldfs_rated(t, c))) - 1) < 1e-12


def test_wilson_and_rate_ldfs():
    for p in (0.0, 0.5, 0.923, 1.0):
        for n in (10, 130, 380):
            lo, hi = q.wilson_interval(p, n)
            assert 0 <= lo <= p + 1e-12 and p - 1e-12 <= hi <= 1
    A1, U1, k = q.ldfs_rate([100] * 12 + [0], 10, 80, 100)     # one outage slice of 13
    A2, U2, _ = q.ldfs_rate([100] * 13, 10, 80, 100)
    assert q.ldfs_valid(A1, U1, k) and q.ldfs_valid(A2, U2, 1.0)
    assert q.score_t(A1, U1) < q.score_t(A2, U2)              # rare outage is visible
    A3, U3, _ = q.ldfs_rate([95] * 3, 10, 80, 100)            # few calls -> more hesitation
    A4, U4, _ = q.ldfs_rate([95] * 30, 10, 80, 100)
    assert (1 - A3 - U3) > (1 - A4 - U4)


def test_throughput_retention_is_payload_invariant():
    rng = np.random.default_rng(5)
    tp = rng.lognormal(1, 0.3, 200)
    for scale in (0.1, 1.0, 37.0):                            # any payload size
        z = q.anchor_normalise(scale * tp / np.median(scale * tp), 0.5, 1.0)
        assert np.allclose(z, q.anchor_normalise(tp / np.median(tp), 0.5, 1.0))


def run_all():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f(); print(f"PASS  {n}")
        except Exception as ex:                          # report every failure, then stop
            failed += 1; print(f"FAIL  {n}: {type(ex).__name__} {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    assert failed == 0, "fix failing tests before using the results"
