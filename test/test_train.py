import numpy as np
import pytest
from scipy.special import expit

from source.data import Dataset
from source.params import CircuitConfig
from source.circuit import forward_bloch, forward_quaternion
from source.pulses import Pulses
from source.train import fit, FitResult
from source.tagger import Tagger
from conftest import both_configs, synthetic_constituents


@pytest.fixture(scope="module")
def sets():
    rng = np.random.default_rng(11)
    const = synthetic_constituents(rng, n_jets=600, n_max=20)
    d = Pulses(const).get_data()
    y = (d.mass > np.median(d.mass)).astype(int)        # a learnable label: heavy vs light jets
    ds = Dataset.from_inputs(d, y)
    return ds.split((0.6, 0.2, 0.2), seed=0), const


@both_configs
@pytest.mark.parametrize("forward", [forward_quaternion, forward_bloch])
def test_fit_runs_and_improves(sets, forward, irc_safe):
    (tr, va, te), _ = sets
    logs = []
    cfg = CircuitConfig(n_passes=1, irc_safe=irc_safe)
    res = fit(cfg, tr, va, forward=forward, epochs=6, batch_size=32, restarts=3, seed=0, log_freq=3, logger=logs.append)
    assert res.params.config == cfg and res.hyper["forward"] == forward.__name__
    assert len(res.history) == 6 and len(res.history[0]["val_auc"]) == 3
    assert 0 <= res.best_restart < 3 and 0 <= res.best_epoch < 6
    assert np.isfinite(res.val_auc) and res.val_auc > 0.6        # mass gate alone separates heavy from light
    assert len(logs) == 2 and "validation AUC" in logs[0]


def test_fit_validates_inputs(sets):
    (tr, va, te), _ = sets
    with pytest.raises(ValueError):
        fit(CircuitConfig(1), tr, va, epochs=1, batch_size=10_000, logger=None)
    one_class = Dataset(va.pulses, va.mass, np.zeros(len(va), int))
    with pytest.raises(ValueError):
        fit(CircuitConfig(1), tr, one_class, epochs=1, batch_size=32, logger=None)


@both_configs
def test_fitresult_and_tagger_roundtrip(sets, tmp_path, irc_safe):
    (tr, va, te), const = sets
    cfg = CircuitConfig(n_passes=2, irc_safe=irc_safe)
    res = fit(cfg, tr, va, epochs=2, batch_size=32, restarts=2, seed=1, logger=None)
    res.save(tmp_path / "fit.json")
    back = FitResult.load(tmp_path / "fit.json")
    assert back.val_auc == res.val_auc and back.best_epoch == res.best_epoch and back.hyper == res.hyper
    for k, v in res.params.to_dict().items():
        np.testing.assert_allclose(np.asarray(getattr(back.params, k)), np.asarray(v), atol=1e-12)

    tag = Tagger.from_fit(res)
    assert tag.config == cfg and tag.config.n_params == (12 if irc_safe else 71) and tag.forward == res.hyper["forward"]
    s = tag.eval(te)
    ref = np.asarray(forward_quaternion(tag.params, te.pulses, te.mass))
    np.testing.assert_allclose(s, ref, atol=1e-5)         # float32: jit fuses/reorders ops vs eager, a few ulp apart
    np.testing.assert_allclose(tag.predict(te), expit(s), atol=1e-12)
    np.testing.assert_allclose(s, tag.eval(te, batch_size=7), atol=1e-5)      # batching is transparent

    tag.save(tmp_path / "model.json")
    tag2 = Tagger.load(tmp_path / "model.json")
    assert tag2.config == cfg and repr(tag2) == repr(tag) and tag2.meta == tag.meta
    np.testing.assert_allclose(tag2.eval(te), s, atol=1e-12)

    # scoring raw constituents == scoring their pulses; the test split's constituents are recovered by matching mass
    all_inputs = Pulses(const).get_data()
    idx = np.array([int(np.flatnonzero(np.isclose(all_inputs.mass, m))[0]) for m in te.mass])
    np.testing.assert_allclose(tag2.eval_constituents(const[idx]), s, atol=1e-5)


def test_tagger_forward_choice(sets):
    (tr, va, te), _ = sets
    res = fit(CircuitConfig(n_passes=1), tr, va, epochs=1, batch_size=32, restarts=1, logger=None)
    a = Tagger(res.params, "forward_bloch").eval(te)
    b = Tagger(res.params, "forward_quaternion").eval(te)
    np.testing.assert_allclose(a, b, atol=1e-5)
    with pytest.raises(ValueError):
        Tagger(res.params, "forward_unknown")
