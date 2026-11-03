from __future__ import annotations

import jax

import numpy as np
import jax.numpy as jnp

from .params import CircuitParams
from .utils.gates import arbitrary_rotation, opt_prod, su2
from .utils.linalg import quat_prod, quat_su2, quat_to_rotmat


def forward_bloch(params: CircuitParams,
                  pulses,
                  mass, *,
                  return_bloch: bool = False,
                  dtype = jnp.float32):
    r"""Calculate final qubit state and compute the score by evolving the state vector
    through sequential 2x2 gates. Additionally, pulse product is computed using pairwise
    tree reduction algorithm for performance.

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses.
        mass (Array): jet mass, computed from its constituents.
        return_bloch (bool): whether to return the final state Bloch vectors.
        dtype: data type of real tensors.
    """
    config = params.config
    params = params.to_dict()
    cdtype = jnp.complex128 if dtype == jnp.float64 else jnp.complex64

    params = {k: jnp.asarray(v, dtype) for k, v in params.items()}
    pulses = jnp.asarray(pulses, dtype)
    mass = jnp.asarray(mass, dtype)

    e, n = pulses[..., 0], pulses[..., 1:4]
    B, _ = e.shape

    theta, phi = params['V'][0], params['V'][1]
    t = params['a_m'] * jnp.log(mass / config.m_ref)

    # Trainable start state: RZ(t) RZ(phi) RY(theta) |0>
    psi = jnp.stack([jnp.exp(-0.5j * t) * jnp.cos(theta / 2) * jnp.ones_like(t),
                     jnp.exp(0.5j * t) * jnp.exp(1j * phi) * jnp.sin(theta / 2)], -1).astype(cdtype)

    # Product of pulses
    gates = []
    for l in range(config.n_passes):
        # W_l acts before the first pulse of pass l
        if l > 0:
            gates.append(jnp.broadcast_to(su2(params["W"][l - 1]), (B, 1, 2, 2)).astype(cdtype))
        # R_i = exp(-i a_l e_i n_i.sigma / 2)
        gates.append(arbitrary_rotation(params["a"][l] * e, n).astype(cdtype))
    # Compute the product with pairwise tree reduction
    U = opt_prod(jnp.concatenate(gates, 1))

    psi = jnp.stack([U[:, 0, 0] * psi[:, 0] + U[:, 0, 1] * psi[:, 1],
                     U[:, 1, 0] * psi[:, 0] + U[:, 1, 1] * psi[:, 1]], -1)

    z = jnp.conj(psi[:, 0]) * psi[:, 1]
    r = jnp.stack([2 * z.real, 2 * z.imag, jnp.abs(psi[:, 0]) ** 2 - jnp.abs(psi[:, 1]) ** 2], -1)

    # Score
    s = jnp.sum(r * jnp.asarray(params["w"], dtype), -1) + jnp.asarray(params["c"], dtype)
    return (s, r) if return_bloch else s


def forward_quaternion(params: CircuitParams,
                       pulses,
                       mass, *,
                       dtype = jnp.float32):
    r"""Calculate final qubit state and compute the score using quaternion representation.

    This is an alternative to the `forward_bloch` method.

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses.
        mass (Array): jet mass, computed from its constituents.
        dtype: data type of real tensors.
    """
    config = params.config
    params = {k: jnp.asarray(v, dtype) for k, v in params.to_dict().items()}
    pulses = jnp.asarray(pulses, dtype)
    mass = jnp.asarray(mass, dtype)

    e, n = pulses[..., 0], pulses[..., 1:4]
    n_jets = len(e)

    # Start state
    t1 = params['a_m'] * jnp.log(mass / config.m_ref) + params['V'][1]
    t2 = params['V'][0]
    r0 = jnp.stack([jnp.sin(t2) * jnp.cos(t1), jnp.sin(t2) * jnp.sin(t1), jnp.cos(t2) * jnp.ones_like(t1)], -1)

    # Product of pulses
    passes = []
    for index in range(config.n_passes):
        half = 0.5 * params['a'][index] * e
        pulses_q = jnp.concatenate([jnp.cos(half)[..., None], jnp.sin(half)[..., None] * n], -1)
        if index > 0:
            between = jnp.broadcast_to(quat_su2(params['W'][index - 1]), (n_jets, 1, 4))
            pulses_q = jnp.concatenate([between, pulses_q], 1)
        passes.append(pulses_q)
    q = quat_prod(jnp.concatenate(passes, 1))

    r = jnp.einsum("bij,bj->bi", quat_to_rotmat(q), r0, precision=jax.lax.Precision.HIGHEST)
    return jnp.sum(r * params['w'], -1) + params['c']


def forward_qml(params: CircuitParams, pulses, mass, device=None):
    r"""Compute the score using the pennylane operators.

    This is an alternative to the `forward_bloch` and `forward_quaternion`.
    It is meant to be used as a reference and cannot be used for training.

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses.
        mass (Array): jet mass, computed from its constituents.
        device (qml.device): pennylane quantum device, a new `default.qubit` device with one wire if None.
    """
    import pennylane as qml

    if device is None:
        device = qml.device("default.qubit", wires=1)

    @qml.qnode(device)
    def circuit(t, e, n):
        theta, phi = params.V
        qml.RY(theta, 0); qml.RZ(phi, 0)    # V
        qml.RZ(t, 0)                        # RZ(phi_J)
        for l in range(params.config.n_passes):
            if l > 0:
                g = params.W[l - 1]
                qml.RZ(g[0], 0); qml.RY(g[1], 0); qml.RZ(g[2], 0)
            for i in range(len(e)):
                if e[i] <= 0:
                    continue
                theta = np.arccos(np.clip(n[i, 2], -1.0, 1.0))
                phi = np.arctan2(n[i, 1], n[i, 0])
                qml.RZ(-phi, 0); qml.RY(-theta, 0); qml.RZ(params.a[l] * e[i], 0); qml.RY(theta, 0); qml.RZ(phi, 0)
        return qml.expval(qml.PauliX(0)), qml.expval(qml.PauliY(0)), qml.expval(qml.PauliZ(0))

    pulses = np.asarray(pulses, np.float64)
    t = params.a_m * np.log(np.asarray(mass, np.float64) / params.config.m_ref)

    r = np.array([circuit(t[b], pulses[b, :, 0], pulses[b, :, 1:]) for b in range(len(mass))])
    return r @ np.asarray(params.w, np.float64) + float(params.c)


def circuit_qiskit(params: CircuitParams, pulses, mass, *, barriers: bool = False):
    r"""Qiskit circuit of a single jet, gate by gate, without measurement.

    The gates are appended in the order they act: V = RZ(phi) RY(theta), the jet mass gate RZ(phi_J),
    then for each pass the gate W_{l-1} (l > 0, as RZ RY RZ) followed by the pulses
    R_i = exp(-i a_l e_i n_i.sigma / 2), each a Qiskit `RVGate` with rotation vector a_l e_i n_i.
    Zero-energy (padding) constituents are skipped.

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses of one jet, shape (N, 4).
        mass (float): jet mass.
        barriers (bool): put a barrier after every gate so that the transpiler keeps the pulse sequence;
            without barriers `Optimize1qGatesDecomposition` merges the whole circuit into one rotation.

    Returns:
        qiskit.QuantumCircuit: one-qubit circuit.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import RVGate, RYGate, RZGate

    p = params.to_numpy()
    pulses = np.asarray(pulses, np.float64)
    e, n = pulses[:, 0], pulses[:, 1:4]
    t = float(p.a_m) * np.log(float(mass) / params.config.m_ref)

    qc = QuantumCircuit(1)

    def add(gate):
        qc.append(gate, [0])
        if barriers:
            qc.barrier()

    # Start gate V
    add(RYGate(float(p.V[0]))); add(RZGate(float(p.V[1])))
    # Jet mass gate RZ(phi_J)
    add(RZGate(t))
    for l in range(params.config.n_passes):
        if l > 0:
            g = p.W[l - 1]
            # Interleaved weight gate W_{l-1}
            add(RZGate(float(g[0]))); add(RYGate(float(g[1]))); add(RZGate(float(g[2])))
        for i in np.flatnonzero(e > 0):
            # Pulse R_i
            add(RVGate(*(float(p.a[l]) * e[i] * n[i])))
    return qc


def bloch_qiskit(params: CircuitParams,
                 pulses,
                 mass, *,
                 estimator=None,
                 backend=None,
                 optimization_level: int = 1,
                 barriers: bool = False,
                 precision: float | None = None,
                 max_pubs: int | None = None,
                 seed: int = 0):
    r"""Measure the final Bloch vectors r = (<X>, <Y>, <Z>) with a Qiskit `EstimatorV2` primitive.

    One circuit per jet (`circuit_qiskit`) is transpiled with the preset pass manager of `backend`
    (or, without a backend, to the IBM one-qubit basis {RZ, SX, X}) and sent to `estimator` with the
    three Pauli observables. At `optimization_level >= 1` the pass `Optimize1qGatesDecomposition`
    merges every jet's gate sequence into a single rotation (RZ SX RZ SX RZ), so the physical depth
    is independent of the number of constituents and passes; `barriers=True` keeps the sequence
    (about 2 SX per gate).

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses, shape (B, N, 4).
        mass (Array): jet mass, shape (B,).
        estimator: any `EstimatorV2` primitive, e.g. `qiskit.primitives.StatevectorEstimator` (exact, default),
            `qiskit_aer.primitives.EstimatorV2` (shot noise, optionally a device noise model) or
            `qiskit_ibm_runtime.EstimatorV2` (IBM Quantum hardware). `StatevectorEstimator` reports zero
            standard errors even when `precision` adds noise.
        backend: Qiskit backend whose ISA the circuits are transpiled to; required for hardware and
            for the fake backends, None for the plain one-qubit basis. The transpiled circuits span all
            qubits of the backend, which the default `StatevectorEstimator` cannot simulate beyond a few
            tens of qubits: use `qiskit_aer.primitives.EstimatorV2.from_backend(backend)` instead.
        optimization_level (int): preset pass manager level, 0 translates only (no merging).
        barriers (bool): see `circuit_qiskit`.
        precision (float): target standard error of the expectation values (estimator default if None).
        max_pubs (int): maximum number of circuits per `estimator.run` call (job size limit on hardware),
            a positive integer or None for a single call.
        seed (int): transpiler seed.

    Returns:
        tuple: Bloch vectors r, shape (B, 3), and their standard errors as reported by the estimator.
    """
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.transpiler import generate_preset_pass_manager

    if max_pubs is not None and int(max_pubs) < 1:
        raise ValueError(f"max_pubs must be a positive integer, got {max_pubs}")

    pulses = np.asarray(pulses, np.float64)
    mass = np.asarray(mass, np.float64)
    B = len(mass)
    r, r_std = np.empty((B, 3)), np.empty((B, 3))
    if B == 0:
        return r, r_std

    if estimator is None:
        from qiskit.primitives import StatevectorEstimator
        estimator = StatevectorEstimator()
    target = {"backend": backend} if backend is not None else {"basis_gates": ["rz", "sx", "x"]}
    pm = generate_preset_pass_manager(optimization_level=optimization_level, seed_transpiler=seed, **target)

    circuits = pm.run([circuit_qiskit(params, pulses[b], mass[b], barriers=barriers) for b in range(B)])
    paulis = [SparsePauliOp(P) for P in "XYZ"]
    pubs = [(qc, [P.apply_layout(qc.layout) for P in paulis]) for qc in circuits]

    step = B if max_pubs is None else int(max_pubs)
    for i in range(0, B, step):
        result = estimator.run(pubs[i:i + step], precision=precision).result()
        r[i:i + step] = np.stack([np.asarray(res.data.evs, np.float64) for res in result])
        r_std[i:i + step] = np.stack([np.asarray(res.data.stds, np.float64) for res in result])
    return r, r_std


def forward_qiskit(params: CircuitParams, pulses, mass, *, return_bloch: bool = False, **kwargs):
    r"""Compute the score with Qiskit, on a simulator or on IBM Quantum hardware.

    This is an alternative to `forward_bloch` and `forward_quaternion` which, like `forward_qml`,
    shares no arithmetic with them and cannot be used for training. The Bloch vector of every jet is
    measured with `bloch_qiskit` and the score is s = w . r + c.

    Args:
        params (CircuitParams): circuit parameters.
        pulses (Array): constituent pulses, shape (B, N, 4).
        mass (Array): jet mass, shape (B,).
        return_bloch (bool): whether to return the measured Bloch vectors as well.
        **kwargs: passed to `bloch_qiskit` (estimator, backend, optimization_level, barriers, precision,
            max_pubs, seed).

    Example:
        from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
        backend = QiskitRuntimeService().least_busy(operational=True, simulator=False)
        s, r = forward_qiskit(params, pulses, mass, estimator=Estimator(mode=backend), backend=backend,
                              precision=0.02, return_bloch=True)
    """
    p = params.to_numpy()
    r, _ = bloch_qiskit(params, pulses, mass, **kwargs)
    s = r @ np.asarray(p.w, np.float64) + float(p.c)
    return (s, r) if return_bloch else s
