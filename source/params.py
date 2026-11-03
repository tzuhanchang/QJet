from __future__ import annotations

import jax

import jax.numpy as jnp
import numpy as np

from dataclasses import dataclass, asdict, fields, field

DEFAULT_M_REF = 172.5   # GeV


@dataclass(frozen=True)
class CircuitConfig:
    r"""Static circuit configuration.

    Attributes:
        n_passes (int): number of pulse-product passes.
        m_ref (float): hyperparameter, reference mass in the jet mass gate.
        a_init (tuple): uniform init range of the pulse strengths `a_l`.
    """
    n_passes: int = 3
    m_ref: float = DEFAULT_M_REF
    a_init: tuple = (2.0, 15.0)

    def __post_init__(self):
        if int(self.n_passes) != self.n_passes or self.n_passes < 1:
            raise ValueError(f"n_passes must be a positive integer, got {self.n_passes}")
        if not self.m_ref > 0:
            raise ValueError(f"m_ref must be positive, got {self.m_ref}")
        object.__setattr__(self, "n_passes", int(self.n_passes))
        object.__setattr__(self, "a_init", tuple(float(x) for x in self.a_init))

    @property
    def n_params(self) -> int:
        """V (2) + a_m (1) + passes (L + (L-1) * 3) + w (3) + c (1)"""
        return 7 + self.n_passes + (self.n_passes - 1) * 3

    def param_shapes(self) -> dict:
        return {"a": (self.n_passes,), "W": (self.n_passes - 1, 3), "V": (2,), "a_m": (), "w": (3,), "c": ()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["a_init"] = list(d["a_init"])
        return d

    @classmethod
    def from_dict(cls, d) -> CircuitConfig:
        d = dict(d)
        if "a_init" in d:
            d["a_init"] = tuple(d["a_init"])
        return cls(**d)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CircuitParams:
    r"""Trainable parameters of the circuit.

    Attributes:
        config (CircuitConfig): circuit configuration.
        a (jax.Array): pulse strength, 1 parameter per pass.
        W (jax.Array): general SU(2) gate, interleaved between passes, 3 parameters each.
        V (jax.Array): start gate, 2 parameters.
        w (jax.Array): readout axis, 3 parameters.
        c (jax.Array): readout shift, 1 parameter.
        a_m (jax.Array): jet encoding gate, 1 parameter.
    """
    config: CircuitConfig = field(metadata={"static": True})
    a: jax.Array
    W: jax.Array
    V: jax.Array
    w: jax.Array
    c: jax.Array
    a_m: jax.Array

    @classmethod
    def init(cls, config: CircuitConfig, key: jax.Array, dtype=jnp.float32) -> CircuitParams:
        r"""Initialise trainable parameters.

        The values are drawn in float32 whatever `dtype` is, so a seed gives the same starting point
        in every precision and with `jax_enable_x64` on or off.

        Args:
            config (CircuitConfig): circuit configuration.
            key (jax.random.key): random key.
            dtype: data type of the parameters.
        """
        L = config.n_passes
        k = jax.random.split(key, 10)
        lo, hi = config.a_init
        f32 = jnp.float32
        params = cls(config=config,
                     a=jax.random.uniform(k[0], (L,), f32, minval=lo, maxval=hi),
                     W=jax.random.normal(k[1], (max(L - 1, 1), 3), f32)[:L - 1],
                     V=jax.random.normal(k[2], (3,), f32)[1:],
                     w=jax.random.normal(k[3], (3,), f32),
                     c=jnp.zeros((), f32),
                     a_m=3.0 * jax.random.normal(k[6], (), f32))
        return jax.tree_util.tree_map(lambda v: v.astype(dtype), params)

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self) if f.name != "config"}

    def check(self) -> None:
        have = self.to_dict()
        for k, s in self.config.param_shapes().items():
            if tuple(np.shape(have[k])) != s:
                raise ValueError(f"parameter {k!r} has shape {np.shape(have[k])}, expected {s}")

    def to_numpy(self) -> CircuitParams:
        return jax.tree_util.tree_map(lambda v: np.asarray(v, np.float64), self)

    def to_json(self) -> dict:
        return {k: np.asarray(v, np.float64).tolist() for k, v in self.to_dict().items()}

    @classmethod
    def from_json(cls, config: CircuitConfig, d: dict) -> CircuitParams:
        arrays = {k: np.asarray(d[k], np.float64).reshape(s) for k, s in config.param_shapes().items()}
        return cls(config=config, **arrays)