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