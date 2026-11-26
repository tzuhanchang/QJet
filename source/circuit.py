from __future__ import annotations

import jax

import numpy as np
import jax.numpy as jnp

from .params import CircuitParams
from .utils.gates import arbitrary_rotation, opt_prod, su2
from .utils.linalg import angle_axis, poly2, quat_arbitrary_rotation, quat_prod, quat_su2, quat_to_rotmat


def layer(config, params, l, e, n, log_m, xp=jnp):
    r"""Rotations of layer `l`: the jet-encoding rotations, followed by the constituent rotations.
    The gate `W` is applied by the caller.

    Args:
        config (CircuitConfig): circuit configuration.
        params (dict): circuit parameters.
        l (int): index of the layer, starting from 0.
        e (Array): rest-frame energy fractions, shape (B, N).
        n (Array): constituent directions in the jet basis, shape (B, N, 3).
        log_m (Array): logarithm of the jet mass over `m_ref`, shape (B,).
        xp: array module, `jax.numpy` or `numpy`.

    Returns:
        tuple: rotation angles, shape (B, K), and unit rotation axes, shape (B, K, 3), in the order the
        rotations act. K = N + 2 for the nominal configuration; for the IRC-safe one, K = N + 1 in the
        first layer and N in the others.
    """
    z_axis = xp.asarray([0.0, 0.0, 1.0], e.dtype)

    if config.irc_safe:
        theta, axis = params["a"][l] * e, n
        if l == 0:
            # Jet mass gate
            theta = xp.concatenate([(params["a_m"] * log_m)[:, None], theta], 1)
            axis = xp.concatenate([xp.broadcast_to(z_axis, (len(e), 1, 3)), axis], 1)
        return theta, axis

    log_n = xp.log(xp.sum(e > 0, -1).astype(e.dtype) / config.n_ref)[:, None]

    # Jet encoding gates
    if l == 0:
        jet = [log_m[:, None] * params["a_m"] * z_axis, log_n * params["a_n"] * xp.asarray([1.0, 0.0, 0.0], e.dtype)]
    else:
        jet = [log_m[:, None] * params["mu"][l - 1], log_n * params["nu"][l - 1]]

    # g(n) = A_l n + B_l n n
    g = poly2(params["A"][l], params["B"][l], n, xp)
    return angle_axis(xp.concatenate([xp.stack(jet, 1), e[..., None] * g], 1), xp)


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
    log_m = jnp.log(mass / config.m_ref)

    # Trainable start state: RZ(phi) RY(theta) |0>
    psi = jnp.stack([jnp.cos(theta / 2) * jnp.ones_like(log_m),
                     jnp.exp(1j * phi) * jnp.sin(theta / 2) * jnp.ones_like(log_m)], -1).astype(cdtype)

    # Product of pulses
    gates = []
    for l in range(config.n_passes):
        # W_l acts before the first pulse of pass l
        if l > 0:
            gates.append(jnp.broadcast_to(su2(params["W"][l - 1]), (B, 1, 2, 2)).astype(cdtype))
        # Jet-encoding gate and constituent rotations R_i
        gates.append(arbitrary_rotation(*layer(config, params, l, e, n, log_m)).astype(cdtype))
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
    log_m = jnp.log(mass / config.m_ref)
    t1 = params['V'][1]
    t2 = params['V'][0]
    r0 = jnp.stack([jnp.sin(t2) * jnp.cos(t1), jnp.sin(t2) * jnp.sin(t1), jnp.cos(t2)], -1)

    # Product of pulses
    passes = []
    for index in range(config.n_passes):
        pulses_q = quat_arbitrary_rotation(*layer(config, params, index, e, n, log_m))
        if index > 0:
            between = jnp.broadcast_to(quat_su2(params['W'][index - 1]), (n_jets, 1, 4))
            pulses_q = jnp.concatenate([between, pulses_q], 1)
        passes.append(pulses_q)
    q = quat_prod(jnp.concatenate(passes, 1))

    r = jnp.einsum("bij,j->bi", quat_to_rotmat(q), r0, precision=jax.lax.Precision.HIGHEST)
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

    p = params.to_numpy()

    @qml.qnode(device)
    def circuit(log_m, e, n):
        theta, phi = p.V
        qml.RY(theta, 0); qml.RZ(phi, 0)    # V
        for l in range(p.config.n_passes):
            if l > 0:
                g = p.W[l - 1]
                qml.RZ(g[0], 0); qml.RY(g[1], 0); qml.RZ(g[2], 0)
            for angle, axis in zip(*(x[0] for x in layer(p.config, p.to_dict(), l, e, n, log_m, np))):
                if angle == 0:
                    continue
                # Rotation angles and axes
                theta = np.arccos(np.clip(axis[2], -1.0, 1.0))
                phi = np.arctan2(axis[1], axis[0])
                qml.RZ(-phi, 0); qml.RY(-theta, 0); qml.RZ(angle, 0); qml.RY(theta, 0); qml.RZ(phi, 0)
        return qml.expval(qml.PauliX(0)), qml.expval(qml.PauliY(0)), qml.expval(qml.PauliZ(0))

    pulses = np.asarray(pulses, np.float64)
    log_m = np.log(np.asarray(mass, np.float64) / p.config.m_ref)

    r = np.array([circuit(log_m[b:b + 1], pulses[b:b + 1, :, 0], pulses[b:b + 1, :, 1:]) for b in range(len(mass))])
    return r @ p.w + float(p.c)


def circuit_qiskit(params: CircuitParams, pulses, mass, *, barriers: bool = False):
    r"""Qiskit circuit of a single jet, gate by gate, without measurement.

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
    e, n = pulses[None, :, 0], pulses[None, :, 1:4]
    log_m = np.log(np.asarray([mass], np.float64) / params.config.m_ref)

    qc = QuantumCircuit(1)

    def add(gate):
        qc.append(gate, [0])
        if barriers:
            qc.barrier()

    # Start gate V
    add(RYGate(float(p.V[0]))); add(RZGate(float(p.V[1])))
    for l in range(params.config.n_passes):
        if l > 0:
            g = p.W[l - 1]
            # Interleaved weight gate W_{l-1}
            add(RZGate(float(g[0]))); add(RYGate(float(g[1]))); add(RZGate(float(g[2])))
        for angle, axis in zip(*(x[0] for x in layer(p.config, p.to_dict(), l, e, n, log_m, np))):
            # Jet-encoding gate and constituent rotation R_i
            if angle != 0:
                add(RVGate(*(angle * axis)))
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

    This is an alternative to `forward_bloch` and `forward_quaternion`, like `forward_qml`.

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
