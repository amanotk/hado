# HADO

HADO is a modern Python port of the PDPY plasma dispersion relation solver
package. It provides linear kinetic and cold-plasma susceptibility models,
complex root finding, branch tracing, and electromagnetic polarization
diagnostics through a small NumPy/SciPy-based API.

HADO prioritizes:

- mathematical and physical validity,
- a clean and extensible API,
- interactive exploration with marimo/molab,
- reproducible packaging with `uv`.

## Features

- Electrostatic, electromagnetic, and parallel-propagation dispersion solvers.
- Unmagnetized kinetic, magnetized cold, magnetized isotropic kinetic,
  magnetized anisotropic/bi-Maxwellian kinetic, magnetized ring-beam kinetic,
  and parallel cold/kinetic susceptibility models.
- Muller, safeguarded secant, and SciPy `newton` root-finding options.
- Seed search with known-root deflation and one-dimensional branch tracing.
- Electric-field eigenvectors and Gary/Stix polarization diagnostics.
- Physics validation tests against analytic roots, direct velocity-space
  integration, published benchmark points, and independent BO/PASS-K results.

## Installation

The recommended development and documentation workflow uses
[`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
```

For documentation work:

```bash
uv sync --group docs
uv run mkdocs serve
```

For a pip-based editable installation without the uv workflow:

```bash
python3 -m pip install -e .
```

## Quick example

```python
import numpy as np
import hado

species = hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)
solver = hado.ElectrostaticSolver([species])
wave = hado.Wave(k=0.5)

root = solver.find_root(wave, 1.1 - 0.002j)
seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
branch = solver.trace(seed, "k", np.linspace(0.3, 0.8, 26))
```

See [Getting Started](getting-started.md) for a longer walkthrough.

## Documentation

- [Getting Started](getting-started.md)
- [Notation and Units](notation.md)
- [Models](models.md)
- [Solvers and Diagnostics](solvers.md)
- [Polarization](polarization.md)
- [Interactive Explorer](explorer.md)
- [Validation and Limitations](validation.md)
- [Development](development.md)
- [API Reference](api/index.md)

## Source and license

HADO is developed at
[amanotk/hado](https://github.com/amanotk/hado) and released under the BSD
license. The original PDPY attribution is preserved in the repository
`LICENSE`.
