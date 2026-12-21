# Q<sup>1</sup>Jet

<div align="center">

[![Workflows](https://github.com/tzuhanchang/QJet/actions/workflows/testing.yml/badge.svg)](https://github.com/tzuhanchang/QJet/actions/workflows/testing.yml)
[![Paper](https://img.shields.io/badge/arXiv-2612.29617-b31b1b.svg)](https://arxiv.org/abs/2612.29617)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENCE)

</div>

**QJet** is a quantum machine learning algorithm for jet tagging, achieved with a single qubit.
This repository holds the reference implementation for [*Jet tagging with a single qubit*](https://arxiv.org/abs/2612.29617).

______________________________________________________________________

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Citation](#citation)


## Installation

Clone the repository:

```bash
git clone https://github.com/tzuhanchang/QJet.git
```

Create the conda environment using the provided `environment.yaml` file:

```bash
conda env create -f environment.yaml
conda activate qml
```

The following core packages will be installed:

| Package | Purpose |
| --- | --- |
| JAX, Optax | Circuit simulation and training |
| PennyLane | Reference and cross-validation |
| Qiskit, Qiskit Aer, Qiskit IBM Runtime | Simulated and real IBM QPU |

> [!IMPORTANT]
> The code is not installed as a package.
> Run your scripts from the repository root.


## Quick Start

> [!TIP]
> [`quick-start.ipynb`](quick-start.ipynb) walks through the full workflow on the 10,000 ATLAS jets included in `test/fixtures/atlas.npz`.

To run a trained circuit on a simulator or on IBM Quantum hardware, see `forward_qiskit` in [`source/circuit.py`](source/circuit.py).


## Citation

If you use this code, please cite:

```bibtex
@article{Peters:2026qjet,
    author        = "Peters, Yvonne and Simpson, Ethan and Zhang, Zihan",
    title         = "{Jet tagging with a single qubit}",
    eprint        = "2612.29617",
    archivePrefix = "arXiv",
    primaryClass  = "hep-ph",
    year          = "2026"
}
```

Y. P. and E. S. are supported by UK Research and Innovation (UKRI) through the Engineering and Physical Sciences Research Council (EPSRC), Grant No. EP/Z533865/1.
The project was selected by the European Research Council (ERC) and funded by UKRI.
