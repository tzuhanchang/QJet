import numpy as np
import pytest
import jax

from source.params import CircuitConfig, CircuitParams


@pytest.mark.parametrize("L", [1, 2, 3, 5])
def test_parameter_count(L):
    cfg = CircuitConfig(n_passes=L)
    assert cfg.n_params == 4 * L + 4
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    p.check()
    assert sum(int(np.size(v)) for v in p.to_dict().values()) == cfg.n_params


def test_init_is_deterministic_and_in_range():
    cfg = CircuitConfig(n_passes=3, a_init=(2.0, 15.0))
    p1, p2 = (CircuitParams.init(cfg, jax.random.PRNGKey(7)) for _ in range(2))
    for k, v in p1.to_dict().items():
        np.testing.assert_array_equal(np.asarray(v), np.asarray(getattr(p2, k)))
    assert np.all((np.asarray(p1.a) >= 2.0) & (np.asarray(p1.a) <= 15.0))
    assert float(p1.c) == 0.0


def test_json_roundtrip():
    cfg = CircuitConfig(n_passes=2, m_ref=100.0)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(1))
    q = CircuitParams.from_json(CircuitConfig.from_dict(cfg.to_dict()), p.to_json())
    assert q.config == cfg
    for k, v in p.to_dict().items():
        np.testing.assert_allclose(np.asarray(getattr(q, k)), np.asarray(v), rtol=0, atol=1e-7)


def test_check_rejects_wrong_shapes():
    cfg = CircuitConfig(n_passes=2)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    bad = CircuitParams(config=cfg, a=p.a[:1], W=p.W, V=p.V, w=p.w, c=p.c, a_m=p.a_m)
    with pytest.raises(ValueError):
        bad.check()


def test_config_validation():
    with pytest.raises(ValueError):
        CircuitConfig(n_passes=0)
    with pytest.raises(ValueError):
        CircuitConfig(m_ref=-1.0)


def test_params_is_a_pytree_with_static_config():
    cfg = CircuitConfig(n_passes=2)
    p = CircuitParams.init(cfg, jax.random.PRNGKey(0))
    doubled = jax.tree_util.tree_map(lambda v: 2 * v, p)
    assert doubled.config == cfg
    np.testing.assert_allclose(np.asarray(doubled.a), 2 * np.asarray(p.a))
    stacked = jax.vmap(lambda k: CircuitParams.init(cfg, k))(jax.random.split(jax.random.PRNGKey(0), 4))
    assert stacked.a.shape == (4, 2) and stacked.config == cfg
