"""Shared fixtures.  Run `python -m pytest test/` from publication/code."""
import os
import sys

import numpy as np
import pytest
import jax

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
jax.config.update("jax_enable_x64", True)        # float64 reference paths need x64

from source.pulses import Pulses       # noqa: E402
from source.data import InputData      # noqa: E402

SEED = 0


def synthetic_constituents(rng, n_jets=40, n_max=30, n_min=3):
    """Zero-padded (B, N, 3) [pT GeV, eta, phi] arrays with n_min .. n_max constituents per jet.

    n_min = 3 by default: a two-constituent jet is back-to-back in its rest frame, its third moments vanish exactly
    and the sign of the eigenframe is then decided by rounding (see test_pulses.test_two_constituents).
    """
    const = np.zeros((n_jets, n_max, 3))
    for b in range(n_jets):
        k = rng.integers(n_min, n_max + 1)
        const[b, :k, 0] = rng.exponential(20.0, k) + 0.5
        const[b, :k, 1] = rng.normal(0.0, 0.4, k)
        const[b, :k, 2] = rng.normal(1.0, 0.4, k)
    return const


def random_params(rng, n_passes):
    return {"a": rng.uniform(2.0, 15.0, n_passes),
            "W": rng.normal(size=(n_passes - 1, 3)),
            "V": rng.normal(size=2),            # (theta, phi)
            "a_m": 3.0 * rng.normal(),
            "w": rng.normal(size=3),
            "c": rng.normal()}


@pytest.fixture(scope="session")
def constituents():
    return synthetic_constituents(np.random.default_rng(SEED))


@pytest.fixture(scope="session")
def inputs(constituents):
    """(float32 InputData as produced by Pulses, float64 copy with |n_i| = 1 to machine precision)."""
    d32 = Pulses(constituents).get_data()
    p64 = d32.pulses.astype(np.float64)
    nrm = np.linalg.norm(p64[..., 1:], axis=-1, keepdims=True)
    p64[..., 1:] = np.where(nrm > 0, p64[..., 1:] / np.where(nrm > 0, nrm, 1.0), 0.0)
    d64 = InputData(pulses=p64, mass=d32.mass, multiplicity=d32.multiplicity, eigenvalues=d32.eigenvalues)
    return d32, d64
