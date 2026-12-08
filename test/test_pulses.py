"""Rest-frame constituent pulses: the properties the circuit relies on."""
from dataclasses import replace

import numpy as np
import pytest
import jax.numpy as jnp

from source.circuit import forward_bloch
from source.pulses import Pulses
from conftest import both_configs, synthetic_constituents, SEED
from test_circuit import make_params


def _polygon_arrays(d):
    e, n = d.pulses[..., 0].astype(np.float64), d.pulses[..., 1:].astype(np.float64)
    m = e > 0
    return e, n, m


def test_shapes_and_padding(constituents, inputs):
    d32, _ = inputs
    mult = (constituents[..., 0] > 0).sum(1)
    assert d32.pulses.shape == (len(constituents), mult.max(), 4)
    assert d32.pulses.dtype == np.float32
    np.testing.assert_array_equal(d32.multiplicity, mult)
    e, n, m = _polygon_arrays(d32)
    assert np.all(d32.pulses[~m] == 0.0)                                     # padding rows are exactly zero
    assert np.all(m[:, :1]) and np.all(np.diff(m.astype(int), axis=1) <= 0)  # real rows first, then padding


def test_energy_fractions_and_unit_directions(inputs):
    d32, _ = inputs
    e, n, m = _polygon_arrays(d32)
    np.testing.assert_allclose(e.sum(1), 1.0, atol=1e-6)                     # sum_i e_i = 1
    assert np.all(e[m] > 0)
    np.testing.assert_allclose(np.linalg.norm(n[m], axis=-1), 1.0, atol=1e-6)  # |n_i| = 1


def test_closure(inputs):
    """sum_i e_i n_i = 0: the jet is at rest in its own frame, the pulse polygon closes."""
    d32, _ = inputs
    e, n, m = _polygon_arrays(d32)
    np.testing.assert_allclose((e[..., None] * n).sum(1), 0.0, atol=2e-6)


def test_eigenframe(inputs):
    """Theta = sum_i e_i n_i n_i^T is diagonal in the pulse basis with the returned eigenvalues, Tr Theta = 1."""
    d32, _ = inputs
    e, n, m = _polygon_arrays(d32)
    theta = np.einsum("bk,bki,bkj->bij", e, n, n)
    lam = d32.eigenvalues
    assert np.all(np.diff(lam, axis=1) <= 1e-12)                            # lambda_1 >= lambda_2 >= lambda_3
    assert np.all(lam >= -1e-12)
    np.testing.assert_allclose(lam.sum(1), 1.0, atol=1e-9)
    np.testing.assert_allclose(theta, np.einsum("bi,ij->bij", lam, np.eye(3)), atol=2e-6)


def test_third_moment_signs(inputs):
    """e_hat_1 and e_hat_2 point along the positive energy-weighted third moment."""
    d32, _ = inputs
    e, n, m = _polygon_arrays(d32)
    for k in (0, 1):
        third = (e * n[..., k] ** 3).sum(1)
        assert np.all(third >= -1e-9)


def test_polygon_order(inputs):
    """Real rows are sorted by ascending azimuth psi = atan2(n.e2, n.e1)."""
    d32, _ = inputs
    e, n, m = _polygon_arrays(d32)
    psi = np.arctan2(n[..., 1], n[..., 0])
    for b in range(len(d32)):
        k = d32.multiplicity[b]
        assert np.all(np.diff(psi[b, :k]) >= -1e-7)


def test_mass_is_constituent_sum_mass(constituents, inputs):
    d32, _ = inputs
    pt, eta, phi = (constituents[..., i] for i in range(3))
    E = (pt * np.cosh(eta)).sum(1)
    px, py, pz = (pt * np.cos(phi)).sum(1), (pt * np.sin(phi)).sum(1), (pt * np.sinh(eta)).sum(1)
    np.testing.assert_allclose(d32.mass, np.sqrt(E ** 2 - px ** 2 - py ** 2 - pz ** 2), rtol=1e-10)


def test_energy_scale_only_scales_mass(constituents, inputs):
    d32, _ = inputs
    d = Pulses(constituents, energy_scale=1e-3).get_data()
    np.testing.assert_allclose(d.mass, 1e-3 * d32.mass, rtol=1e-12)
    np.testing.assert_allclose(d.pulses, d32.pulses, atol=1e-6)
    np.testing.assert_allclose(d.eigenvalues, d32.eigenvalues, atol=1e-12)


def test_lab_frame_invariance(constituents, inputs):
    """A rotation about the beam axis and a longitudinal boost (eta shift, massless constituents) leave the pulses,
    the mass and the eigenvalues unchanged."""
    d32, _ = inputs
    moved = constituents.copy()
    m = moved[..., 0] > 0
    moved[..., 1] = np.where(m, moved[..., 1] + 0.7, 0.0)
    moved[..., 2] = np.where(m, moved[..., 2] - 1.3, 0.0)
    d = Pulses(moved).get_data()
    np.testing.assert_allclose(d.mass, d32.mass, rtol=1e-9)
    np.testing.assert_allclose(d.eigenvalues, d32.eigenvalues, atol=1e-9)
    np.testing.assert_allclose(d.pulses, d32.pulses, atol=1e-5)


def test_chunking_is_transparent(constituents, inputs):
    d32, _ = inputs
    d = Pulses(constituents, chunk_size=7).get_data()
    for k in ("pulses", "mass", "multiplicity", "eigenvalues"):
        np.testing.assert_array_equal(getattr(d, k), getattr(d32, k))


def test_extra_columns_ignored(constituents, inputs):
    d32, _ = inputs
    four = np.concatenate([constituents, np.ones(constituents.shape[:2] + (1,))], -1)
    np.testing.assert_array_equal(Pulses(four).get_data().pulses, d32.pulses)


def test_two_constituents():
    """Back-to-back in the rest frame, e = (1/2, 1/2), Theta = diag(1, 0, 0).  The third moments vanish exactly, so
    the sign of e_hat_1 (and with it the row order) is decided by rounding and may change under a rescaling of pT;
    this cannot matter: the two pulses are R(a/4, -n) R(a/4, n) = 1, so the score is invariant under the flip and,
    at L = 1 (no between-pass gates), equals the start-state readout w . r0 + c."""
    two = np.array([[[100.0, 0.3, 1.0], [60.0, -0.2, 1.4]]])
    d = Pulses(two).get_data()
    e, n = d.pulses[0, :, 0], d.pulses[0, :, 1:]
    np.testing.assert_allclose(e, [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(n[0] @ n[1], -1.0, atol=1e-6)
    np.testing.assert_allclose(np.abs(n[:, 0]), 1.0, atol=1e-6)               # both along +-e_hat_1
    np.testing.assert_allclose(d.eigenvalues[0], [1.0, 0.0, 0.0], atol=1e-9)
    p = make_params(3, irc_safe=True)
    s = np.asarray(forward_bloch(p, d.pulses, d.mass, dtype=jnp.float64))
    flipped = d.pulses.copy(); flipped[0, :, 1] *= -1; flipped[0] = flipped[0, ::-1]
    s_flip = np.asarray(forward_bloch(p, flipped, d.mass, dtype=jnp.float64))
    np.testing.assert_allclose(s, s_flip, atol=1e-12)
    p1 = make_params(1, irc_safe=True)
    th, ph = np.asarray(p1.V); t = float(p1.a_m) * np.log(d.mass / p1.config.m_ref) + ph
    r0 = np.stack([np.sin(th) * np.cos(t), np.sin(th) * np.sin(t), np.cos(th) * np.ones_like(t)], -1)
    s1 = np.asarray(forward_bloch(p1, d.pulses, d.mass, dtype=jnp.float64))
    np.testing.assert_allclose(s1, r0 @ np.asarray(p1.w) + float(p1.c), atol=1e-6)   # n2 = -n1 to float32 rounding


def test_two_constituents_nominal():
    """In the nominal configuration the two pulses do not cancel, so the order must not depend on rounding: the
    constituent at +e_hat_1 comes first and the one on the azimuth cut last (psi = +pi), whatever the pT scale, the
    input order and the position of the jet in the detector."""
    rng = np.random.default_rng(SEED)
    two = np.zeros((30, 2, 3))
    two[:, :, 0] = rng.exponential(50.0, (30, 2)) + 1.0
    two[:, :, 1] = rng.normal(0.0, 0.4, (30, 2))
    two[:, :, 2] = rng.normal(1.0, 0.4, (30, 2))
    p = make_params(3)
    ref_data = Pulses(two).get_data()
    ref = _score(p, ref_data)
    assert np.ptp(ref) > 1e-2                                   # the scores are not a constant
    variants = [(two[:, ::-1], 1.0)]                            # input order
    for f in (1.37, 0.011, 977.0, 1 / 3):                       # pT scale
        variants.append((np.concatenate([two[..., :1] * f, two[..., 1:]], -1), f))
    shifted = two.copy(); shifted[..., 1] += 0.83; shifted[..., 2] -= 2.1
    variants.append((shifted, 1.0))                             # position in the detector
    for v, scale in variants:
        d = Pulses(v).get_data()
        np.testing.assert_allclose(d.pulses[:, 0, 1], 1.0, atol=1e-6)      # first pulse along +e_hat_1
        np.testing.assert_allclose(d.pulses[:, 1, 1], -1.0, atol=1e-6)     # second on the cut
        np.testing.assert_allclose(d.mass, scale * ref_data.mass, rtol=1e-9)
        # the jet mass scales with pT and legitimately moves the score: compare at the reference mass
        s = np.asarray(forward_bloch(p, d.pulses, ref_data.mass, dtype=jnp.float64))
        np.testing.assert_allclose(s, ref, rtol=0, atol=2e-5)


# ----------------------------------------------------------------------------------------------------------------------
# infrared and collinear safety, through the full pipeline raw constituents -> Pulses -> forward

def _score(p, d):
    return np.asarray(forward_bloch(p, d.pulses, d.mass, dtype=jnp.float64))


def _split_hardest(const, fraction=0.3):
    """Replace the hardest constituent of every jet by two with the same (eta, phi), sharing its pT as
    fraction : 1 - fraction and placed far apart in the input."""
    out = np.zeros((const.shape[0], const.shape[1] + 1, 3))
    for b, jet in enumerate(const):
        k = int(np.argmax(jet[:, 0])); n = int((jet[:, 0] > 0).sum())
        a, c = jet[k].copy(), jet[k].copy()
        a[0] *= fraction; c[0] *= 1 - fraction
        rows = np.concatenate([jet[:k], a[None], jet[k + 1:n], c[None]])
        out[b, :len(rows)] = rows
    return out


def _add_soft(const):
    """Add to every jet one constituent of pT = 1e-7 GeV at a random position."""
    rng = np.random.default_rng(SEED)
    out = np.concatenate([const, np.zeros((len(const), 1, 3))], 1)
    for b in range(len(out)):
        n = int((out[b, :, 0] > 0).sum())
        out[b, n] = [1e-7, rng.normal(0.0, 0.4), rng.normal(1.0, 0.4)]
    return out


@both_configs
@pytest.mark.parametrize("emission", [_split_hardest, _add_soft])
def test_irc_safety(constituents, emission, irc_safe):
    """A collinear splitting and a soft emission leave the score of the IRC-safe configuration unchanged. In the
    nominal configuration they leave the pulse products unchanged (shown with the multiplicity gates switched off),
    while the score follows the multiplicity."""
    p = make_params(3, irc_safe)
    before, after = Pulses(constituents).get_data(), Pulses(emission(constituents)).get_data()
    np.testing.assert_array_equal(after.multiplicity, before.multiplicity + 1)
    if not irc_safe:
        assert np.abs(_score(p, after) - _score(p, before)).max() > 1e-3
        p = replace(p, a_n=0 * p.a_n, nu=0 * p.nu)
    np.testing.assert_allclose(_score(p, after), _score(p, before), rtol=0, atol=2e-5)


def test_identical_directions_commute(constituents):
    """Two constituents with bitwise identical (eta, phi) tie in the pulse order, so their order follows the input;
    their rotation vectors are parallel, hence the score cannot depend on it."""
    p = make_params(3)
    split = _split_hardest(constituents)
    d = Pulses(split).get_data()
    rng = np.random.default_rng(SEED)
    shuffled = split.copy()
    for b in range(len(shuffled)):
        n = int((shuffled[b, :, 0] > 0).sum())
        shuffled[b, :n] = shuffled[b, rng.permutation(n)]
    d_shuffled = Pulses(shuffled).get_data()
    # Some ties are resolved differently
    assert any(not np.array_equal(a, b) for a, b in zip(d.pulses, d_shuffled.pulses))
    np.testing.assert_allclose(_score(p, d_shuffled), _score(p, d), rtol=0, atol=2e-5)


def test_rejects_degenerate_input():
    rng = np.random.default_rng(SEED)
    with pytest.raises(ValueError):
        Pulses(synthetic_constituents(rng, n_jets=5, n_min=1, n_max=1))      # one constituent: no rest frame
    empty = synthetic_constituents(rng, n_jets=3); empty[0] = 0.0
    with pytest.raises(ValueError):
        Pulses(empty)                                                         # no constituents
    with pytest.raises(ValueError):
        Pulses(np.zeros((4, 10)))                                             # wrong rank
    with pytest.raises(ValueError):
        Pulses(np.zeros((4, 10, 2)))                                          # too few columns
