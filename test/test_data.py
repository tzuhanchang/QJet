import numpy as np
import pytest

from source.data import InputData, Dataset, split_indices


def test_inputdata_validation(inputs):
    d32, _ = inputs
    with pytest.raises(ValueError):
        InputData(pulses=d32.pulses[..., :3], mass=d32.mass, multiplicity=d32.multiplicity, eigenvalues=d32.eigenvalues)
    with pytest.raises(ValueError):
        InputData(pulses=d32.pulses, mass=d32.mass[:-1], multiplicity=d32.multiplicity, eigenvalues=d32.eigenvalues)


def test_inputdata_save_load_and_dict(inputs, tmp_path):
    d32, _ = inputs
    d32.save(tmp_path / "sub" / "inputs.npz")
    back = InputData.load(tmp_path / "sub" / "inputs.npz")
    for k in ("pulses", "mass", "multiplicity", "eigenvalues"):
        np.testing.assert_array_equal(getattr(back, k), getattr(d32, k))
    assert not (tmp_path / "sub" / "inputs.npz.tmp").exists()
    again = InputData.from_dict(d32.as_dict())
    assert len(again) == len(d32) and again.width == d32.width


def test_inputdata_subset_and_concatenate(inputs):
    d32, _ = inputs
    a, b = d32.subset(np.arange(10)), d32.subset(np.arange(10, len(d32)))
    narrow = InputData(pulses=a.pulses[:, :5], mass=a.mass, multiplicity=a.multiplicity, eigenvalues=a.eigenvalues)
    cat = InputData.concatenate([narrow, b])
    assert len(cat) == len(d32) and cat.width == d32.width
    np.testing.assert_array_equal(cat.pulses[:10, :5], a.pulses[:, :5])
    assert np.all(cat.pulses[:10, 5:] == 0)
    np.testing.assert_array_equal(cat.mass, d32.mass)


def test_dataset_validation(inputs):
    d32, _ = inputs
    y = np.arange(len(d32)) % 2
    ds = Dataset.from_inputs(d32, y)
    assert len(ds) == len(d32) and ds.w is None
    np.testing.assert_array_equal(ds.weights, 1.0)
    bad_pulses = d32.pulses.copy(); bad_pulses[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        Dataset(bad_pulses, d32.mass, y)
    with pytest.raises(ValueError):
        Dataset(d32.pulses, np.where(np.arange(len(y)) == 0, 0.0, d32.mass), y)
    with pytest.raises(ValueError):
        Dataset(d32.pulses, d32.mass, y + 1)
    with pytest.raises(ValueError):
        Dataset(d32.pulses, d32.mass, y, np.full(len(y) - 1, 1.0))


def test_split_is_stratified_disjoint_and_complete():
    y = np.r_[np.zeros(700, int), np.ones(300, int)]
    parts = split_indices(y, (0.8, 0.1, 0.1), seed=3)
    assert [len(p) for p in parts] == [800, 100, 100]
    allidx = np.concatenate(parts)
    assert len(np.unique(allidx)) == len(y)
    for p in parts:
        assert abs(y[p].mean() - 0.3) < 1e-9                           # exact class balance preserved
    again = split_indices(y, (0.8, 0.1, 0.1), seed=3)
    for p, q in zip(parts, again):
        np.testing.assert_array_equal(p, q)                              # seeded -> reproducible
    with pytest.raises(ValueError):
        split_indices(y, (0.5, 0.6))


def test_dataset_split(inputs):
    d32, _ = inputs
    ds = Dataset.from_inputs(d32, np.arange(len(d32)) % 2, w=np.full(len(d32), 2.0))
    tr, va, te = ds.split((0.5, 0.25, 0.25), seed=0)
    assert len(tr) + len(va) + len(te) == len(ds)
    assert all(part.w is not None and np.all(part.w == 2.0) for part in (tr, va, te))
