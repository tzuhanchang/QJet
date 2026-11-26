"""The Qiskit path against forward_bloch and against the transpiler.

forward_qiskit shares only `layer` with the JAX forwards: every jet is a Qiskit circuit (native RZ/RY gates and an
RVGate per rotation of `layer`), transpiled to the IBM one-qubit basis and measured with an EstimatorV2 primitive.
With the exact StatevectorEstimator it must agree with forward_bloch to float64 rounding whether or not the
transpiler merges the pulse sequence; with a device noise model it must stay within shot and gate noise.  Skipped
when qiskit is absent.
"""
import numpy as np
import pytest
import jax.numpy as jnp

qiskit = pytest.importorskip("qiskit")

from qiskit.transpiler import generate_preset_pass_manager                                   # noqa: E402
from source.circuit import forward_bloch, forward_qiskit, bloch_qiskit, circuit_qiskit       # noqa: E402
from test_circuit import make_params                                                         # noqa: E402
from conftest import both_configs                                                            # noqa: E402

BASIS = ["rz", "sx", "x"]


@both_configs
@pytest.mark.parametrize("L", [1, 3])
def test_exact_matches_forward_bloch(inputs, L, irc_safe):
    _, d64 = inputs
    p = make_params(L, irc_safe)
    s_ref, r_ref = forward_bloch(p, d64.pulses, d64.mass, return_bloch=True, dtype=jnp.float64)
    s, r = forward_qiskit(p, d64.pulses, d64.mass, return_bloch=True)
    np.testing.assert_allclose(s, np.asarray(s_ref), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r, np.asarray(r_ref), rtol=0, atol=1e-12)


@pytest.mark.parametrize("kwargs", [dict(barriers=True), dict(optimization_level=0)])
def test_unmerged_circuits_give_the_same_state(inputs, kwargs):
    """Keeping the pulse sequence (barriers, or no optimisation) changes the compiled circuit, not the state."""
    _, d64 = inputs
    p = make_params(3)
    s_ref = np.asarray(forward_bloch(p, d64.pulses, d64.mass, dtype=jnp.float64))
    s = forward_qiskit(p, d64.pulses[:10], d64.mass[:10], **kwargs)
    np.testing.assert_allclose(s, s_ref[:10], rtol=0, atol=1e-12)


@both_configs
def test_transpiler_merges_the_whole_circuit(inputs, irc_safe):
    """Optimize1qGatesDecomposition (level >= 1) collapses V, the jet-encoding gates, all pulses and W_l into one
    rotation."""
    _, d64 = inputs
    p = make_params(3, irc_safe)
    n_pulses = int((d64.pulses[0, :, 0] > 0).sum())
    qc = circuit_qiskit(p, d64.pulses[0], d64.mass[0])
    # V (2) + RZ(phi_J) + 2 W (3 each) + L N pulses; nominal: + multiplicity gate + 2 x (mass, multiplicity) gates
    assert len(qc.data) == 3 + 2 * 3 + 3 * n_pulses + (0 if irc_safe else 1 + 2 * 2)
    merged = generate_preset_pass_manager(optimization_level=1, basis_gates=BASIS).run(qc).count_ops()
    assert sum(merged.values()) <= 5 and merged.get("sx", 0) <= 2    # RZ SX RZ SX RZ at most
    kept = generate_preset_pass_manager(optimization_level=1, basis_gates=BASIS).run(
        circuit_qiskit(p, d64.pulses[0], d64.mass[0], barriers=True)).count_ops()
    assert kept["barrier"] == len(qc.data) and kept["sx"] >= 3 * n_pulses   # pulses survive, >= 1 SX each


def test_noisy_backend_within_shot_noise(inputs):
    """Aer with the noise model of a generic one-qubit backend, ISA transpilation and chunked submission."""
    pytest.importorskip("qiskit_aer")
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    _, d64 = inputs
    p = make_params(3)
    backend = GenericBackendV2(num_qubits=1, basis_gates=BASIS, seed=0)
    _, r_ref = forward_bloch(p, d64.pulses[:6], d64.mass[:6], return_bloch=True, dtype=jnp.float64)
    r, r_std = bloch_qiskit(p, d64.pulses[:6], d64.mass[:6], estimator=AerEstimator.from_backend(backend, options={"run_options": {"seed_simulator": 0}}),
                            backend=backend, precision=0.02, max_pubs=4)
    assert r.shape == r_std.shape == (6, 3)
    assert np.all(r_std > 0)
    np.testing.assert_allclose(r, np.asarray(r_ref), rtol=0, atol=0.15)


def test_empty_batch_and_invalid_chunk_size(inputs):
    """An empty batch gives empty Bloch vectors; max_pubs must be positive."""
    _, d64 = inputs
    p = make_params(3)
    r, r_std = bloch_qiskit(p, d64.pulses[:0], d64.mass[:0], max_pubs=4)
    assert r.shape == r_std.shape == (0, 3)
    with pytest.raises(ValueError, match="max_pubs"):
        bloch_qiskit(p, d64.pulses[:3], d64.mass[:3], max_pubs=0)
