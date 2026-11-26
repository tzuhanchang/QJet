"""The three forward passes against each other and against first principles, in both configurations.

forward_qml (PennyLane default.qubit, native RZ/RY gates, <X>,<Y>,<Z> measured), forward_quaternion (real SO(3)
arithmetic) and forward_bloch (complex 2x2 state vector) share only the parameters and the rotation vectors of
`layer`.  All three must agree to float64 rounding when run in float64.  `layer` is checked by
test_matches_definition, which shares no code with `source.circuit`.
"""
from dataclasses import replace

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from scipy.linalg import expm

from source.params import CircuitConfig, CircuitParams
from source.circuit import forward_bloch, forward_quaternion, forward_qml
from conftest import both_configs, random_params, SEED

M_REF = 172.5


def make_params(n_passes, irc_safe=False, seed=SEED):
    cfg = CircuitConfig(n_passes=n_passes, m_ref=M_REF, irc_safe=irc_safe)
    p = CircuitParams(config=cfg, **random_params(np.random.default_rng(seed + n_passes), cfg))
    p.check()
    return p


@pytest.fixture(scope="module")
def pennylane_scores(inputs):
    """forward_qml on the float64 inputs for L = 1 and 3 in both configurations (slow: computed once per module)."""
    _, d64 = inputs
    return {(L, s): forward_qml(make_params(L, s), d64.pulses, d64.mass) for L in (1, 3) for s in (False, True)}


@both_configs
@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_float64_matches_pennylane(inputs, pennylane_scores, L, forward, irc_safe):
    _, d64 = inputs
    s = np.asarray(forward(make_params(L, irc_safe), d64.pulses, d64.mass, dtype=jnp.float64))
    assert s.dtype == np.float64
    np.testing.assert_allclose(s, pennylane_scores[L, irc_safe], rtol=0, atol=1e-12)


@both_configs
@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_float32_matches_pennylane(inputs, pennylane_scores, L, forward, irc_safe):
    d32, _ = inputs
    s = np.asarray(forward(make_params(L, irc_safe), d32.pulses, d32.mass))
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, pennylane_scores[L, irc_safe], rtol=0, atol=1e-4)


@both_configs
@pytest.mark.parametrize("L", [1, 2, 3])
def test_bloch_and_quaternion_agree(inputs, L, irc_safe):
    _, d64 = inputs
    p = make_params(L, irc_safe)
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_quaternion(p, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
@pytest.mark.parametrize("L", [1, 3])
def test_nominal_reduces_to_irc_safe(inputs, forward, L):
    """A_l = a_l 1, B_l = 0 and no jet-encoding gate other than the first jet mass gate: the IRC-safe circuit."""
    _, d64 = inputs
    safe = make_params(L, irc_safe=True)
    nominal = make_params(L)
    nominal = replace(nominal, A=np.asarray(safe.a)[:, None, None] * np.eye(3), B=0 * nominal.B, a_n=np.zeros(1),
                      mu=0 * nominal.mu, nu=0 * nominal.nu, **{k: getattr(safe, k) for k in ("W", "V", "w", "c", "a_m")})
    nominal.check()
    a = np.asarray(forward(nominal, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward(safe, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def _gate(g):
    """exp(-i g.sigma / 2)"""
    return expm(-0.5j * np.einsum("k,kij->ij", np.asarray(g, np.float64), PAULI))


def score_from_definition(p, pulses, mass):
    """The score of one jet written out gate by gate from the definition of the circuit, with matrix exponentials
    and the full tensor B_kab; shares no code with `source.circuit`."""
    cfg, L = p.config, p.config.n_passes
    e, n = pulses[pulses[:, 0] > 0, 0], pulses[pulses[:, 0] > 0, 1:]
    log_m, log_n = np.log(mass / cfg.m_ref), np.log(len(e) / cfg.n_ref)
    B = np.zeros((L, 3, 3, 3))
    for j, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        B[:, :, a, b] = B[:, :, b, a] = 0.0 if cfg.irc_safe else p.B[:, :, j]
    A = p.a[:, None, None] * np.eye(3) if cfg.irc_safe else p.A                     # IRC-safe: A = a 1, B = 0
    zero = np.zeros(3)
    psi = _gate([0, 0, p.V[1]]) @ _gate([0, p.V[0], 0]) @ np.array([1, 0], complex)  # V |0>, V = RZ RY
    for l in range(L):
        if l == 0:                                                                  # J^(0)
            mu, nu = np.array([0, 0, p.a_m]), zero if cfg.irc_safe else np.array([p.a_n[0], 0, 0])
        else:                                                                       # J^(l) W^(l)
            g = p.W[l - 1]
            psi = _gate([0, 0, g[2]]) @ _gate([0, g[1], 0]) @ _gate([0, 0, g[0]]) @ psi
            mu, nu = (zero, zero) if cfg.irc_safe else (p.mu[l - 1], p.nu[l - 1])
        psi = _gate(log_n * nu) @ _gate(log_m * mu) @ psi                           # mass, then multiplicity
        for e_i, n_i in zip(e, n):                                                  # P^(l), first constituent first
            psi = _gate(e_i * (A[l] @ n_i + np.einsum("kab,a,b->k", B[l], n_i, n_i))) @ psi
    r = np.array([np.real(psi.conj() @ s @ psi) for s in PAULI])
    return float(p.w @ r + p.c)


@both_configs
@pytest.mark.parametrize("L", [1, 3])
def test_matches_definition(inputs, L, irc_safe):
    _, d64 = inputs
    p = make_params(L, irc_safe)
    s = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    ref = [score_from_definition(p.to_numpy(), d64.pulses[b], d64.mass[b]) for b in range(len(d64))]
    np.testing.assert_allclose(s, ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_gradient_at_zero_rotation_vector(inputs, forward):
    """A jet-encoding gate with a zero rotation vector is the identity, but its gradient is not zero."""
    _, d64 = inputs
    p = make_params(2)
    p = replace(p, mu=0 * p.mu, nu=0 * p.nu, a_n=0 * p.a_n, a_m=0 * p.a_m)
    loss = lambda P: jnp.sum(forward(P, d64.pulses, d64.mass, dtype=jnp.float64))
    grad = jax.grad(loss)(p)
    for k in ("mu", "nu", "a_n", "a_m"):
        x = np.asarray(getattr(p, k), np.float64)
        fd = np.zeros_like(x)                                   # central finite differences
        for idx in np.ndindex(x.shape):
            h = np.zeros_like(x); h[idx] = 1e-6
            fd[idx] = (loss(replace(p, **{k: x + h})) - loss(replace(p, **{k: x - h}))) / 2e-6
        assert np.abs(fd).max() > 1e-3, k
        np.testing.assert_allclose(np.asarray(getattr(grad, k)), fd, rtol=0, atol=1e-6)


@both_configs
def test_pure_state_and_linear_readout(inputs, irc_safe):
    _, d64 = inputs
    p = make_params(3, irc_safe)
    s, r = forward_bloch(p, d64.pulses, d64.mass, return_bloch=True, dtype=jnp.float64)
    s, r = np.asarray(s), np.asarray(r)
    assert r.shape == (len(d64), 3)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-12)          # |<sigma>| = 1 for a pure state
    np.testing.assert_allclose(s, r @ np.asarray(p.w) + float(p.c), atol=1e-12)     # s = w . r + c


@both_configs
def test_padding_rows_are_identity(inputs, irc_safe):
    _, d64 = inputs
    p = make_params(1, irc_safe)
    padded = np.pad(d64.pulses, ((0, 0), (0, 7), (0, 0)))
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_bloch(p, padded, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, atol=1e-13)          # not bit-identical: the tree product re-associates


def test_reference_mass_is_a_convention(inputs):
    """IRC-safe: m_ref -> m' is absorbed exactly by phi -> phi + a_m ln(m' / m_ref)."""
    _, d64 = inputs
    p = make_params(3, irc_safe=True)
    m_new = 3.7 * M_REF
    q = replace(p, config=replace(p.config, m_ref=m_new), V=np.array([p.V[0], p.V[1] + p.a_m * np.log(m_new / M_REF)]))
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_bloch(q, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, atol=1e-12)


@both_configs
def test_no_pulses_gives_start_state_readout(inputs, irc_safe):
    """With a_l = 0 (A_l = B_l = 0 and a_n = 0 when nominal) the pulses and the multiplicity gate are identities
    and the score is w . r0 + c with r0 the mass-rotated start state."""
    _, d64 = inputs
    p = make_params(1, irc_safe)
    p0 = replace(p, a=0 * p.a, A=0 * p.A, B=0 * p.B, a_n=0 * p.a_n)
    th, ph = np.asarray(p.V)
    t = float(p.a_m) * np.log(d64.mass / M_REF) + ph
    r0 = np.stack([np.sin(th) * np.cos(t), np.sin(th) * np.sin(t), np.cos(th) * np.ones_like(t)], -1)
    s = np.asarray(forward_bloch(p0, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(s, r0 @ np.asarray(p.w) + float(p.c), atol=1e-12)


@both_configs
@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_jit_and_grad(inputs, forward, irc_safe):
    d32, _ = inputs
    p = make_params(2, irc_safe)
    f = jax.jit(forward)
    np.testing.assert_allclose(np.asarray(f(p, d32.pulses, d32.mass)), np.asarray(forward(p, d32.pulses, d32.mass)), atol=1e-5)
    g = jax.grad(lambda P: jnp.mean(forward(P, d32.pulses, d32.mass)))(p)
    assert g.config == p.config
    for k, v in g.to_dict().items():
        assert np.isfinite(np.asarray(v)).all(), k
        assert np.asarray(v).shape == np.asarray(getattr(p, k)).shape
        assert np.size(v) == 0 or np.abs(np.asarray(v)).max() > 0, k      # every parameter in use reaches the score
