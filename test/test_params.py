import numpy as np
import pytest
import jax

from source.params import CircuitConfig, CircuitParams, NOMINAL, IRC_SAFE
from conftest import both_configs


@both_configs
@pytest.mark.parametrize("L", [1, 2, 3, 5])
def test_parameter_count(L, irc_safe):
    cfg = CircuitConfig(n_passes=L, irc_safe=irc_safe)
    assert cfg.n_params == (4 * L + 4 if irc_safe else 36 * L - 1)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    p.check()
    assert sum(int(np.size(v)) for v in p.to_dict().values()) == cfg.n_params


def test_predefined_configurations():
    assert (NOMINAL.n_passes, NOMINAL.irc_safe, NOMINAL.n_params) == (3, False, 107)
    assert (IRC_SAFE.n_passes, IRC_SAFE.irc_safe, IRC_SAFE.n_params) == (1, True, 8)


@both_configs
def test_init_is_deterministic_and_in_range(irc_safe):
    cfg = CircuitConfig(n_passes=3, a_init=(2.0, 15.0), irc_safe=irc_safe)
    p1, p2 = (CircuitParams.init(cfg, jax.random.PRNGKey(7)) for _ in range(2))
    for k, v in p1.to_dict().items():
        np.testing.assert_array_equal(np.asarray(v), np.asarray(getattr(p2, k)))
    assert np.all((np.asarray(p1.a) >= 2.0) & (np.asarray(p1.a) <= 15.0))
    assert float(p1.c) == 0.0


def test_configurations_share_the_initialisation():
    """A seed gives both configurations the same V, W, readout and mass gate."""
    key = jax.random.PRNGKey(7)
    nominal, safe = (CircuitParams.init(CircuitConfig(n_passes=3, irc_safe=s), key) for s in (False, True))
    for k in ("W", "V", "w", "c", "a_m"):
        np.testing.assert_array_equal(np.asarray(getattr(nominal, k)), np.asarray(getattr(safe, k)))


@both_configs
def test_json_roundtrip(irc_safe):
    cfg = CircuitConfig(n_passes=2, m_ref=100.0, irc_safe=irc_safe)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(1))
    q = CircuitParams.from_json(CircuitConfig.from_dict(cfg.to_dict()), p.to_json())
    assert q.config == cfg
    for k, v in p.to_dict().items():
        np.testing.assert_allclose(np.asarray(getattr(q, k)), np.asarray(v), rtol=0, atol=1e-7)


def test_models_stored_without_configuration_are_irc_safe():
    """Models saved before the nominal configuration existed carry neither `irc_safe` nor the nominal parameters."""
    p = CircuitParams.init(CircuitConfig(n_passes=3, irc_safe=True), jax.random.PRNGKey(0))
    cfg = CircuitConfig.from_dict({"n_passes": 3, "m_ref": 172.5, "a_init": [2.0, 15.0]})
    assert cfg.irc_safe and cfg.n_params == 16
    old = {k: v for k, v in p.to_json().items() if k in ("a", "W", "V", "w", "c", "a_m")}
    q = CircuitParams.from_json(cfg, old)
    q.check()
    for k, v in p.to_dict().items():
        np.testing.assert_allclose(np.asarray(getattr(q, k)), np.asarray(v), rtol=0, atol=1e-7)


def test_check_rejects_wrong_shapes():
    cfg = CircuitConfig(n_passes=2, irc_safe=True)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    bad = CircuitParams(config=cfg, a=p.a[:1], W=p.W, V=p.V, w=p.w, c=p.c, a_m=p.a_m)
    with pytest.raises(ValueError):
        bad.check()


def test_config_validation():
    with pytest.raises(ValueError):
        CircuitConfig(n_passes=0)
    with pytest.raises(ValueError):
        CircuitConfig(m_ref=-1.0)
    with pytest.raises(ValueError):
        CircuitConfig(n_ref=0.0)


@both_configs
def test_params_is_a_pytree_with_static_config(irc_safe):
    cfg = CircuitConfig(n_passes=2, irc_safe=irc_safe)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    doubled = jax.tree_util.tree_map(lambda v: 2 * v, p)
    assert doubled.config == cfg
    np.testing.assert_allclose(np.asarray(doubled.W), 2 * np.asarray(p.W))
    stacked = jax.vmap(lambda k: CircuitParams.init(cfg, k))(jax.random.split(jax.random.PRNGKey(0), 4))
    assert stacked.W.shape == (4, 1, 3) and stacked.config == cfg
    assert stacked.a.shape == ((4, 2) if irc_safe else (4, 0))
    assert stacked.A.shape == ((4, 0, 3, 3) if irc_safe else (4, 2, 3, 3))
