from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .circuit import forward_bloch, forward_quaternion
from .data import Dataset, InputData, atomic_path
from .params import CircuitConfig, CircuitParams
from .pulses import Pulses
from .train import FitResult, _eval_fn

FORWARDS = {f.__name__: f for f in (forward_quaternion, forward_bloch)}


class Tagger:
    r"""A single-qubit jet tagger.

    Args:
        params (CircuitParams): circuit parameters.
        forward (str): name of the forward pass used for evaluation, available: 
            `forward_quaternion` or `forward_bloch`.
        meta (dict): JSON-serialisable metadata stored with the model.
        dtype: data type of the forward pass, float64 needs `jax_enable_x64` at evaluation.

    Example:
        tagger = Tagger.from_fit(fit(config, train_set, val_set))
        tagger.save("model.json")
        tagger = Tagger.load("model.json")
        s = tagger.eval_constituents(constituents, energy_scale=1e-3)    # MeV -> GeV
    """
    def __init__(self, params: CircuitParams, forward: str = "forward_quaternion", meta: dict | None = None,
                 dtype="float32"):
        if forward not in FORWARDS:
            raise ValueError(f"Unknown forward pass {forward!r}, expected one of {sorted(FORWARDS)}")
        params.check()
        self.params, self.forward, self.meta = params.to_numpy(), forward, dict(meta or {})
        self.dtype = np.dtype(dtype)
        self._score = None

    @property
    def config(self) -> CircuitConfig:
        return self.params.config

    @classmethod
    def from_fit(cls, result: FitResult) -> Tagger:
        meta = {"val_auc": result.val_auc, "best_epoch": result.best_epoch, "best_restart": result.best_restart,
                "training": result.hyper, "wall_s": result.wall_s}
        return cls(result.params, result.hyper.get("forward", "forward_quaternion"), meta,
                   result.hyper.get("dtype", "float32"))

    def eval(self, inputs: InputData | Dataset, batch_size: int = 4096) -> np.ndarray:
        if self._score is None:
            self._score = _eval_fn(FORWARDS[self.forward], dtype=self.dtype)
        return self._score(self.params, inputs, batch_size=batch_size)

    def predict(self, inputs: InputData | Dataset, batch_size: int = 4096) -> np.ndarray:
        return expit(self.eval(inputs, batch_size))

    def eval_constituents(self, constituents, energy_scale: float = 1.0, batch_size: int = 4096) -> np.ndarray:
        return self.eval(Pulses(constituents, energy_scale).get_data(), batch_size)

    def to_dict(self) -> dict:
        return {"forward": self.forward, "dtype": self.dtype.name, "config": self.config.to_dict(),
                "n_params": self.config.n_params, "params": self.params.to_json(), "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> Tagger:
        params = CircuitParams.from_json(CircuitConfig.from_dict(d["config"]), d["params"])
        return cls(params, d.get("forward", "forward_quaternion"), d.get("meta"), d.get("dtype", "float32"))

    def save(self, path) -> None:
        with atomic_path(path) as tmp:
            tmp.write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path) -> Tagger:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        c = self.config
        return (f"Tagger({'IRC-safe' if c.irc_safe else 'nominal'}, L={c.n_passes}, m_ref={c.m_ref:g} GeV, "
                f"{'' if c.irc_safe else f'n_ref={c.n_ref:g}, '}n_params={c.n_params}, "
                f"forward={self.forward}, dtype={self.dtype})")