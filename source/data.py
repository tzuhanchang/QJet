from __future__ import annotations

import os

import numpy as np

from contextlib import contextmanager
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class InputData:
    r"""Circuit inputs.

    Args:
        pulses: constituent momentum in the jet basis (e_i, n_i.e1, n_i.e2, n_i.e3) in polygon order, shape (B, N, 4).
        mass: mass of the jet (m_J) computed from its constituents, shape (B,).
        multiplicity: number of constituents with pT > 0 in the jet, shape (B,).
        eigenvalues: eigenvalues of rest-frame momentum tensor (lambda_1, lambda_2, lambda_3), shape (B, 3).
    """
    pulses: np.ndarray
    mass: np.ndarray
    multiplicity: np.ndarray
    eigenvalues: np.ndarray

    def __post_init__(self):
        if self.pulses.ndim != 3 or self.pulses.shape[-1] != 4:
            raise ValueError(f"pulses must have shape (B, N, 4), got {self.pulses.shape}")
        lengths = {f.name: len(getattr(self, f.name)) for f in fields(self)}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"all arrays must share the jet axis, got lengths {lengths}")

    def __len__(self) -> int:
        return len(self.mass)

    @property
    def width(self) -> int:
        return self.pulses.shape[1]

    def subset(self, idx) -> InputData:
        return InputData(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def as_dict(self) -> dict:
        """Plain dict of arrays, e.g. for np.savez(path, **inputs.as_dict())."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, d) -> InputData:
        return cls(**{f.name: np.asarray(d[f.name]) for f in fields(cls)})

    @staticmethod
    def concatenate(parts) -> InputData:
        parts = list(parts)
        width = max(p.width for p in parts)
        padded = [np.pad(p.pulses, ((0, 0), (0, width - p.width), (0, 0))) for p in parts]
        out = {f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(InputData)
               if f.name != "pulses"}
        return InputData(pulses=np.concatenate(padded), **out)

    def save(self, path) -> None:
        with atomic_path(path) as tmp, tmp.open("wb") as f:
            np.savez_compressed(f, **self.as_dict())

    @classmethod
    def load(cls, path) -> InputData:
        with np.load(path) as archive:
            return cls.from_dict(archive)


@dataclass
class Dataset:
    r"""Training dataset.

    Args:
        pulses: constituent momentum in the jet basis (e_i, n_i.e1, n_i.e2, n_i.e3) in polygon order, shape (B, N, 4).
        mass: mass of the jet (m_J) computed from its constituents, shape (B,).
        y: binary training label (1 represents signal), shape (B,).
        w: training weight, shape (B,).
    """
    pulses: np.ndarray
    mass: np.ndarray
    y: np.ndarray
    w: np.ndarray | None = None

    def __post_init__(self):
        self.pulses, self.mass, self.y = np.asarray(self.pulses), np.asarray(self.mass), np.asarray(self.y)
        self.w = None if self.w is None else np.asarray(self.w)
        n = len(self.y)
        if len(self.pulses) != n or len(self.mass) != n or (self.w is not None and len(self.w) != n):
            raise ValueError("pulses, mass, y and w must have the same length")
        if self.pulses.ndim != 3 or self.pulses.shape[-1] != 4:
            raise ValueError(f"pulses must have shape (B, N, 4), got {self.pulses.shape}")
        if not np.isfinite(self.pulses).all():
            raise ValueError("pulses must be finite")
        if not np.isfinite(self.mass).all() or np.any(self.mass <= 0):
            raise ValueError("mass must be finite and positive")
        if not np.isin(self.y, (0, 1)).all():
            raise ValueError(f"y must contain only 0 and 1, got values such as {np.unique(self.y)[:5].tolist()}")
        if self.w is not None and not np.isfinite(self.w).all():
            raise ValueError("w must be finite")

    def __len__(self) -> int:
        return len(self.y)

    @classmethod
    def from_inputs(cls, inputs: InputData, y, w=None) -> Dataset:
        return cls(inputs.pulses, inputs.mass, y, w)

    def subset(self, idx) -> Dataset:
        return Dataset(self.pulses[idx], self.mass[idx], self.y[idx], None if self.w is None else self.w[idx])

    def split(self, fractions=(0.8, 0.1, 0.1), *, seed: int = 0) -> tuple:
        return tuple(self.subset(idx) for idx in split_indices(self.y, fractions, seed=seed))

    @property
    def weights(self) -> np.ndarray:
        return np.ones(len(self.y)) if self.w is None else np.asarray(self.w, np.float64)


@contextmanager
def atomic_path(path):
    r"""Write a file atomically through a temporary sibling.

    Args:
        path: path to the destination save file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def split_indices(y, fractions=(0.8, 0.1, 0.1), *, seed: int = 0) -> tuple:
    r"""Split a dataset into multiple datasets, return shuffled disjoint index arrays 
    that preserve the class balance of y.

    Args:
        y: binary training label (1 represents signal), shape (B,).
        fractions: positive fractions summing to 1, one per splited file.
        seed: random seed of the shuffle.
    """
    y = np.asarray(y)
    fractions = np.asarray(fractions, np.float64)
    if np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError(f"fractions must be positive and sum to 1, got {fractions.tolist()}")
    rng = np.random.default_rng(seed)
    parts = [[] for _ in fractions]
    for label in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == label))
        cuts = np.round(np.cumsum(fractions)[:-1] * len(members)).astype(int)
        for part, chunk in zip(parts, np.split(members, cuts), strict=True):
            part.append(chunk)
    return tuple(rng.permutation(np.concatenate(part)) for part in parts)