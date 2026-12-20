"""Unit tests for qcs_quantum."""
import numpy as np
import qcs_quantum as qq

Q3 = np.array([0.5938, 0.2031, 0.2031]); Q3 = Q3 / Q3.sum()


def _rand(n, seed):
    return np.random.default_rng(seed).uniform(0.3, 0.95, size=(n, 3))


def test_kappa0_is_weighted_mean():
    cc = _rand(50, 1)
    assert np.allclose(qq.q_score(cc, Q3, 0.0, 0.1), cc @ Q3)


def test_delta_inf_is_original_projector_form():
    cc = _rand(50, 2)
    assert np.allclose(qq.q_score(cc, Q3, 1.0, np.inf), (np.sqrt(cc) @ Q3) ** 2)


def test_never_above_mean_and_equal_iff_consistent():
    cc = _rand(500, 3)
    for d in (np.inf, 0.5, 0.1, 0.05):
        assert (qq.q_score(cc, Q3, 1.0, d) <= cc @ Q3 + 1e-12).all()
    flat = np.tile([[0.7], [0.4]], (1, 3))
    assert np.allclose(qq.q_score(flat, Q3, 1.0, 0.1), flat @ Q3)


def test_downside_penalises_drops_not_gains():
    up, down = np.array([[0.7, 0.7, 0.8]]), np.array([[0.7, 0.7, 0.6]])
    pen = lambda x, ds: (x @ Q3 - qq.q_score(x, Q3, 1.0, 0.1, downside=ds))[0]
    assert pen(down, True) > pen(up, True)
    assert pen(up, True) < pen(up, False)


def test_monotone_in_kappa_and_delta():
    cc = _rand(30, 4)
    ks = [qq.q_score(cc, Q3, k, 0.1) for k in (0, .25, .5, .75, 1)]
    assert all((ks[i + 1] <= ks[i] + 1e-12).all() for i in range(4))
    base = np.random.default_rng(7).uniform(0.5, 0.9, (30, 1))
    cc2 = np.clip(base + np.random.default_rng(8).uniform(-0.05, 0.05, (30, 3)), 0, 1)
    grid = (np.inf, 1.0, 0.5, 0.2)
    assert all(qq.delta_is_safe(cc2, Q3, d)[0] for d in grid)              # monotonicity needs safe Delta
    ds = [qq.q_score(cc2, Q3, 1, d) for d in grid]
    assert all((ds[i + 1] <= ds[i] + 1e-12).all() for i in range(3))


def test_saturation_bounds_phase_and_penalty():
    cc = np.array([[0.9, 0.5, 0.2]])                                     # huge drops
    th = qq.phases(cc, Q3, 0.01)
    assert th.min() >= -np.pi / 2 - 1e-12 and th.max() <= 0
    p = qq.p00_exact(cc, Q3, 0.01)
    assert 0 < p[0] <= 1 and qq.q_score(cc, Q3, 1, 0.01)[0] <= (cc @ Q3)[0]


def test_vectorised_over_bootstrap_axis():
    cc = np.random.default_rng(9).uniform(0.4, 0.9, (7, 5, 3))
    a = qq.q_score(cc, Q3, 0.5, 0.1)
    b = np.array([qq.q_score(x, Q3, 0.5, 0.1) for x in cc])
    assert a.shape == (7, 5) and np.allclose(a, b)


def test_circuit_statevector_matches_exact():
    cc = _rand(20, 5)
    for d in (np.inf, 0.1, 0.02):                                       # 0.02 exercises saturation
        ex = qq.p00_exact(cc, Q3, d)
        sv = np.array([qq.p00_statevector(r, Q3, d) for r in cc])
        assert np.max(np.abs(ex - sv)) < 1e-9


def test_ideal_simulator_converges():
    cc = _rand(5, 6)
    be = qq.backends()["ideal"]
    est = qq.run_p00(cc, Q3, 0.1, be, shots=200_000, seed=1)
    assert np.max(np.abs(est - qq.p00_exact(cc, Q3, 0.1))) < 0.01


def test_mitigation_identity_matrix_is_noop():
    p = np.array([0.6, 0.2, 0.15, 0.05])
    assert np.allclose(qq.mitigate(p, np.eye(4)), p)


def run_all():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f(); print(f"PASS  {n}")
        except Exception as ex:
            failed += 1; print(f"FAIL  {n}: {type(ex).__name__} {ex}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    assert failed == 0, "fix failing tests before using the results"
