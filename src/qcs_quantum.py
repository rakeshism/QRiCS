"""qcs_quantum.py — Step 6: downside-phase quantum-interference aggregation and its Qiskit circuit.

Service i has situation scores CC_is and situation weights q_s (sum 1). Weighted mean M_i = sum_s q_s CC_is.
Amplitudes  a_is = sqrt(q_s CC_is) * exp(i theta_is),
            theta_is = max(-pi/2, pi * min(0, CC_is - M_i) / Delta)   (saturating downside phase).
Reference   |u> = sum_s sqrt(q_s) |s>   (in-phase superposition of situations).
Score       Q_i = (1 - kappa) M_i + kappa |<u|a_i>|^2 = M_i [(1 - kappa) + kappa P00_i],
            P00_i = |<u|a_i>|^2 / M_i = overlap of the normalised state with |u>, measured on 2 qubits.
Properties  Q_i <= M_i, with equality iff all CC_is are equal (Cauchy-Schwarz + triangle inequality);
            kappa = 0 -> weighted mean; Delta -> inf -> amplitude-only projector form (q-weighted (sum sqrt)^2).
Only drops below the service's own mean get a phase, so improvement under stress is never penalised.
Saturation at -pi/2 keeps all phases in one quadrant: the penalty is bounded and never wraps around, for any Delta.
"""
import numpy as np

SITU = ["S1", "S2", "S3"]


# ---------------- exact (classical) evaluation ----------------
def phases(cc, q, delta, downside=True, saturate=True):
    cc, q = np.asarray(cc, float), np.asarray(q, float)
    if np.isinf(delta):
        return np.zeros_like(cc)
    dev = cc - (cc @ q)[..., None] if cc.ndim > 1 else cc - cc @ q
    if downside:
        dev = np.minimum(dev, 0.0)
    th = np.pi * dev / delta
    return np.maximum(th, -np.pi / 2) if saturate else th


def amplitudes(cc, q, delta, downside=True):
    cc, q = np.asarray(cc, float), np.asarray(q, float)
    return np.sqrt(q * cc) * np.exp(1j * phases(cc, q, delta, downside))


def p00_exact(cc, q, delta, downside=True):
    """Overlap |<u|a~>|^2 of the normalised service state with |u> (last axis = situations)."""
    cc, q = np.asarray(cc, float), np.asarray(q, float)
    if cc.ndim == 1: cc = cc[None, :]
    a = amplitudes(cc, q, delta, downside)
    return np.abs((np.sqrt(q) * a).sum(axis=-1)) ** 2 / (cc @ q)


def q_score(cc, q, kappa, delta, downside=True, p00=None):
    """Q_i = M_i [(1-kappa) + kappa P00_i]; pass measured p00 to get the circuit estimate."""
    cc = np.asarray(cc, float)
    if cc.ndim == 1: cc = cc[None, :]
    M = cc @ np.asarray(q, float)
    p = p00_exact(cc, q, delta, downside) if p00 is None else np.asarray(p00, float)
    return M * ((1.0 - kappa) + kappa * p)


def delta_is_safe(cc, q, delta):
    """True iff no phase is saturated (Delta >= 2 * largest drop); saturation keeps the score valid anyway."""
    cc = np.atleast_2d(np.asarray(cc, float))
    drop = np.max(np.maximum((cc @ np.asarray(q)) [:, None] - cc, 0.0))
    return bool(np.isinf(delta) or delta >= 2 * drop), float(drop)


def classical_baselines(cc, q):
    """Weighted mean, mean - sd, mean - downside semideviation (q-weighted)."""
    cc, q = np.atleast_2d(np.asarray(cc, float)), np.asarray(q, float)
    M = cc @ q
    dev = cc - M[:, None]
    sd = np.sqrt((dev ** 2) @ q)
    semi = np.sqrt((np.minimum(dev, 0) ** 2) @ q)
    return {"mean": M, "mean_minus_sd": M - sd, "mean_minus_semisd": M - semi, "sd": sd, "semisd": semi}


# ---------------- quantum circuit ----------------
def build_circuit(cc_row, q, delta, downside=True, measure=True):
    """2-qubit circuit: prepare a~ (3 situations + empty 4th state), apply U_u^dagger, measure; P(00) = P00."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation
    a = amplitudes(cc_row, q, delta, downside)
    v = np.append(a, 0.0) / np.sqrt(np.sum(np.abs(a) ** 2))
    u = np.append(np.sqrt(np.asarray(q, float)), 0.0)
    u = u / np.linalg.norm(u)
    qc = QuantumCircuit(2, 2) if measure else QuantumCircuit(2)
    qc.append(StatePreparation(v), [0, 1])
    qc.append(StatePreparation(u).inverse(), [0, 1])
    if measure:
        qc.measure([0, 1], [0, 1])
    return qc


def p00_statevector(cc_row, q, delta, downside=True):
    from qiskit.quantum_info import Statevector
    sv = Statevector(build_circuit(cc_row, q, delta, downside, measure=False))
    return float(np.abs(sv.data[0]) ** 2)


def noise_model(p1=0.001, p2=0.01, readout=0.02):
    """Depolarising 1-qubit (sx, x) and 2-qubit (cx) errors + symmetric readout error."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    nm = NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - readout, readout], [readout, 1 - readout]]))
    return nm


def backends(p1=0.001, p2=0.01, readout=0.02):
    from qiskit_aer import AerSimulator
    return {"ideal": AerSimulator(), "noisy": AerSimulator(noise_model=noise_model(p1, p2, readout))}


def transpile_all(circuits, seed=7):
    from qiskit import transpile
    return transpile(circuits, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=seed)


def readout_matrix(backend, shots, seed):
    """Assignment matrix A[measured, prepared] for 2 qubits from 4 calibration circuits."""
    from qiskit import QuantumCircuit
    cal = []
    for k in range(4):
        c = QuantumCircuit(2, 2)
        if k & 1: c.x(0)
        if k & 2: c.x(1)
        c.measure([0, 1], [0, 1]); cal.append(c)
    res = backend.run(transpile_all(cal), shots=shots, seed_simulator=seed).result()
    A = np.zeros((4, 4))
    for k in range(4):
        cnt = res.get_counts(k)
        for key, n in cnt.items():
            A[int(key, 2), k] = n / shots
    return A


def mitigate(probs, A):
    """Least-squares inverse of the assignment matrix, clipped and renormalised."""
    x, *_ = np.linalg.lstsq(A, probs, rcond=None)
    x = np.clip(x, 0, None)
    return x / x.sum()


def run_p00(cc, q, delta, backend, shots, seed, downside=True, A=None):
    """Measured P00 for every service (rows of cc) in one batched job; optional readout mitigation."""
    tqc = transpile_all([build_circuit(r, q, delta, downside) for r in np.atleast_2d(cc)])
    res = backend.run(tqc, shots=shots, seed_simulator=seed).result()
    out = []
    for k in range(len(tqc)):
        cnt = res.get_counts(k)
        if A is None:
            out.append(cnt.get("00", 0) / shots)
        else:
            p = np.zeros(4)
            for key, n in cnt.items():
                p[int(key, 2)] = n / shots
            out.append(mitigate(p, A)[0])
    return np.array(out)


def circuit_stats(cc_row, q, delta, downside=True):
    t = transpile_all([build_circuit(cc_row, q, delta, downside)])[0]
    ops = t.count_ops()
    return {"depth": t.depth(), "cx": int(ops.get("cx", 0)), "ops": {k: int(v) for k, v in ops.items()}}
