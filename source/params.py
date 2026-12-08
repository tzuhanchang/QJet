from __future__ import annotations

import jax

import jax.numpy as jnp
import numpy as np

from dataclasses import dataclass, asdict, fields, field

DEFAULT_M_REF = 172.5   # GeV
DEFAULT_N_REF = 50.0


@dataclass(frozen=True)
class CircuitConfig:
    r"""Static circuit configuration.

    Two configurations of the circuit are available, selected by `irc_safe`:

    - nominal (`irc_safe=False`): constituent rotations with the rotation vector `e_i (A_l n_i + B_l n_i n_i)` and
      the jet-encoding gates of the jet mass and the constituent multiplicity before every pass, 36L - 1 parameters.
      Every pass is infrared and collinear (IRC) safe, the circuit as a whole is not: it reads the multiplicity.
    - IRC-safe (`irc_safe=True`): `A_l = a_l 1`, `B_l = 0` and the jet mass gate before the first pass only,
      4L + 4 parameters.

    The two predefined configurations are `NOMINAL` (L = 3, 107 parameters) and `IRC_SAFE` (L = 1, 8 parameters).

    Attributes:
        n_passes (int): number of pulse-product passes, L.
        m_ref (float): hyperparameter, reference mass in the jet-encoding gates.
        a_init (tuple): uniform init range of the pulse strengths `a_l` (IRC-safe only).
        irc_safe (bool): the IRC-safe configuration if True, the nominal configuration if False.
        n_ref (float): hyperparameter, reference multiplicity in the jet-encoding gates (nominal only).
    """
    n_passes: int = 3
    m_ref: float = DEFAULT_M_REF
    a_init: tuple = (2.0, 15.0)
    irc_safe: bool = False
    n_ref: float = DEFAULT_N_REF

    def __post_init__(self):
        if int(self.n_passes) != self.n_passes or self.n_passes < 1:
            raise ValueError(f"n_passes must be a positive integer, got {self.n_passes}")
        if not self.m_ref > 0:
            raise ValueError(f"m_ref must be positive, got {self.m_ref}")
        if not self.n_ref > 0:
            raise ValueError(f"n_ref must be positive, got {self.n_ref}")
        object.__setattr__(self, "irc_safe", bool(self.irc_safe))
        object.__setattr__(self, "n_passes", int(self.n_passes))
        object.__setattr__(self, "a_init", tuple(float(x) for x in self.a_init))

    @property
    def n_params(self) -> int:
        L = self.n_passes
        return 3 * L + 3 + (L + 1 if self.irc_safe else 33 * L - 4)

    def param_shapes(self) -> dict:
        L = self.n_passes
        shapes = {"a": (L,), "W": (L - 1, 3), "V": (2,), "a_m": (), "w": (3,), "c": (),
                  "A": (L, 3, 3), "B": (L, 3, 6), "a_n": (1,), "mu": (L - 1, 3), "nu": (L - 1, 3)}
        unused = ("A", "B", "a_n", "mu", "nu") if self.irc_safe else ("a",)
        return {k: (0,) + s[1:] if k in unused else s for k, s in shapes.items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["a_init"] = list(d["a_init"])
        return d

    @classmethod
    def from_dict(cls, d) -> CircuitConfig:
        d = dict(d)
        if "a_init" in d:
            d["a_init"] = tuple(d["a_init"])
        d.setdefault("irc_safe", True)
        return cls(**d)


NOMINAL  = CircuitConfig(n_passes=3)
IRC_SAFE = CircuitConfig(n_passes=1, irc_safe=True)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CircuitParams:
    r"""Trainable parameters of the circuit.

    Attributes:
        config (CircuitConfig): circuit configuration.
        a (jax.Array): pulse strength, 1 parameter per pass (IRC-safe).
        W (jax.Array): general SU(2) gate, interleaved between passes, 3 parameters each.
        V (jax.Array): start gate, 2 parameters.
        w (jax.Array): readout axis, 3 parameters.
        c (jax.Array): readout shift, 1 parameter.
        a_m (jax.Array): jet mass gate before the first pass, 1 parameter.
        A (jax.Array): degree-one pulse tensor, shape (L, 3, 3), 9 parameters per pass (nominal).
        B (jax.Array): degree-two pulse tensor, shape (L, 3, 6), 18 parameters per pass (nominal): `B[l, k]` holds
            the independent elements (B_k11, B_k22, B_k33, B_k12, B_k13, B_k23) of the symmetric B_kab = B_kba.
        a_n (jax.Array): multiplicity gate before the first pass, 1 parameter (nominal).
        mu (jax.Array): rotation vectors of the jet mass gates between passes, shape (L - 1, 3) (nominal).
        nu (jax.Array): rotation vectors of the multiplicity gates between passes, shape (L - 1, 3) (nominal).
    """
    config: CircuitConfig = field(metadata={"static": True})
    a: jax.Array
    W: jax.Array
    V: jax.Array
    w: jax.Array
    c: jax.Array
    a_m: jax.Array
    A: jax.Array = field(default_factory=lambda: np.zeros((0, 3, 3)))
    B: jax.Array = field(default_factory=lambda: np.zeros((0, 3, 6)))
    a_n: jax.Array = field(default_factory=lambda: np.zeros((0,)))
    mu: jax.Array = field(default_factory=lambda: np.zeros((0, 3)))
    nu: jax.Array = field(default_factory=lambda: np.zeros((0, 3)))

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
        a = jax.random.uniform(k[0], (L,), f32, minval=lo, maxval=hi)
        common = dict(config=config,
                      W=jax.random.uniform(k[1], (max(L - 1, 1), 3), f32)[:L - 1],
                      V=jax.random.uniform(k[2], (3,), f32)[1:],
                      w=jax.random.uniform(k[3], (3,), f32),
                      c=jnp.zeros((), f32),
                      a_m=jax.random.uniform(k[6], (), f32))
        if config.irc_safe:
            params = cls(a=a, **common)
        else:
            params = cls(a=a[:0], **common,
                         A=jax.random.uniform(k[4], (L, 3, 3), f32),
                         B=jax.random.uniform(k[5], (L, 3, 6), f32),
                         a_n=jax.random.uniform(k[7], (1,), f32),
                         mu=jax.random.uniform(k[8], (max(L - 1, 1), 3), f32)[:L - 1],
                         nu=jax.random.uniform(k[9], (max(L - 1, 1), 3), f32)[:L - 1])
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
        arrays = {k: np.asarray(d.get(k, []), np.float64).reshape(s) for k, s in config.param_shapes().items()}
        return cls(config=config, **arrays)