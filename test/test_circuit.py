"""The three forward passes against each other and against first principles.

forward_qml (PennyLane default.qubit, native RZ/RY gates, <X>,<Y>,<Z> measured) shares no code with the two JAX
paths; forward_quaternion (real SO(3) arithmetic) and forward_bloch (complex 2x2 state vector) share only the
parameters.  All three must agree to float64 rounding when run in float64.
"""
import numpy as np
import pytest
import jax
import jax.numpy as jnp

from source.params import CircuitConfig, CircuitParams
from source.circuit import forward_bloch, forward_quaternion, forward_qml
from conftest import random_params, SEED

M_REF = 172.5


def make_params(n_passes, seed=SEED):
    cfg = CircuitConfig(n_passes=n_passes, m_ref=M_REF)
    p = CircuitParams(config=cfg, **random_params(np.random.default_rng(seed + n_passes), n_passes))
    p.check()
    return p


@pytest.fixture(scope="module")
def pennylane_scores(inputs):
    """forward_qml on the float64 inputs for L = 1 and 3 (slow: computed once per module)."""
    _, d64 = inputs
    return {L: forward_qml(make_params(L), d64.pulses, d64.mass) for L in (1, 3)}


@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_float64_matches_pennylane(inputs, pennylane_scores, L, forward):
    _, d64 = inputs
    s = np.asarray(forward(make_params(L), d64.pulses, d64.mass, dtype=jnp.float64))
    assert s.dtype == np.float64
    np.testing.assert_allclose(s, pennylane_scores[L], rtol=0, atol=1e-12)


@pytest.mark.parametrize("L", [1, 3])
@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_float32_matches_pennylane(inputs, pennylane_scores, L, forward):
    d32, _ = inputs
    s = np.asarray(forward(make_params(L), d32.pulses, d32.mass))
    assert s.dtype == np.float32
    np.testing.assert_allclose(s, pennylane_scores[L], rtol=0, atol=1e-4)


@pytest.mark.parametrize("L", [1, 2, 3])
def test_bloch_and_quaternion_agree(inputs, L):
    _, d64 = inputs
    p = make_params(L)
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_quaternion(p, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def test_pure_state_and_linear_readout(inputs):
    _, d64 = inputs
    p = make_params(3)
    s, r = forward_bloch(p, d64.pulses, d64.mass, return_bloch=True, dtype=jnp.float64)
    s, r = np.asarray(s), np.asarray(r)
    assert r.shape == (len(d64), 3)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), 1.0, atol=1e-12)          # |<sigma>| = 1 for a pure state
    np.testing.assert_allclose(s, r @ np.asarray(p.w) + float(p.c), atol=1e-12)     # s = w . r + c


def test_padding_rows_are_identity(inputs):
    _, d64 = inputs
    p = make_params(1)
    padded = np.pad(d64.pulses, ((0, 0), (0, 7), (0, 0)))
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_bloch(p, padded, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, atol=1e-13)          # not bit-identical: the tree product re-associates


def test_reference_mass_is_a_convention(inputs):
    """m_ref -> m' is absorbed exactly by phi -> phi + a_m ln(m' / m_ref)."""
    _, d64 = inputs
    p = make_params(3)
    m_new = 3.7 * M_REF
    q = CircuitParams(config=CircuitConfig(n_passes=3, m_ref=m_new), a=p.a, W=p.W, w=p.w, c=p.c, a_m=p.a_m,
                      V=np.array([p.V[0], p.V[1] + p.a_m * np.log(m_new / M_REF)]))
    a = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    b = np.asarray(forward_bloch(q, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_no_pulses_gives_start_state_readout(inputs):
    """With a_l = 0 the pulses are identities and the score is w . r0 + c with r0 the mass-rotated start state."""
    _, d64 = inputs
    p = make_params(1)
    p0 = CircuitParams(config=p.config, a=np.zeros(1), W=p.W, V=p.V, w=p.w, c=p.c, a_m=p.a_m)
    th, ph = np.asarray(p.V)
    t = float(p.a_m) * np.log(d64.mass / M_REF) + ph
    r0 = np.stack([np.sin(th) * np.cos(t), np.sin(th) * np.sin(t), np.cos(th) * np.ones_like(t)], -1)
    s = np.asarray(forward_bloch(p0, d64.pulses, d64.mass, dtype=jnp.float64))
    np.testing.assert_allclose(s, r0 @ np.asarray(p.w) + float(p.c), atol=1e-12)


@pytest.mark.parametrize("forward", [forward_bloch, forward_quaternion])
def test_jit_and_grad(inputs, forward):
    d32, _ = inputs
    p = make_params(2)
    f = jax.jit(forward)
    np.testing.assert_allclose(np.asarray(f(p, d32.pulses, d32.mass)), np.asarray(forward(p, d32.pulses, d32.mass)), atol=1e-6)
    g = jax.grad(lambda P: jnp.mean(forward(P, d32.pulses, d32.mass)))(p)
    assert g.config == p.config
    for k, v in g.to_dict().items():
        assert np.isfinite(np.asarray(v)).all(), k
        assert np.asarray(v).shape == np.asarray(getattr(p, k)).shape
    assert any(np.abs(np.asarray(v)).max() > 0 for v in g.to_dict().values())
