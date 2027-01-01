# Getting Started

## Requirements

- Python 3.10 or newer.
- NumPy and SciPy (installed automatically).
- Optional for development: pytest, marimo, matplotlib, and Ruff, available
  through the `dev` dependency group.
- Optional for documentation: MkDocs Material and mkdocstrings, available
  through the `docs` dependency group.

## Install with uv

From the repository root:

```bash
uv sync
uv run pytest
```

This creates a local `.venv`, installs the package in editable mode, and
installs the development tools from the `dev` dependency group.

For a pip-based editable install:

```bash
python3 -m pip install -e .
python3 -m pip install pytest marimo matplotlib ruff
```

## First electrostatic calculation

```python
import numpy as np
import hado

species = hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)
solver = hado.ElectrostaticSolver([species])
wave = hado.Wave(k=0.5)

root = solver.find_root(wave, 1.1 - 0.002j)
print(root.omega)
print(root.converged, root.residual)
```

The result is a complex frequency in the solver's normalized frequency unit.
With the default `Normalization()`, inputs and outputs are already in consistent
dimensionless units.

Branch tracing starts from a converged `Seed`:

```python
seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
branch = solver.trace(seed, "k", np.linspace(0.3, 0.8, 26))
print(branch.omega_real)
print(branch.omega_imag)
print(branch.converged)
```

## Magnetized example with polarization

```python
import hado

solver = hado.ElectromagneticSolver(
    [
        hado.MagnetizedColdEM(wp=1.0, wc=-1.0),
    ],
    c=10.0,
)
wave = hado.Wave(k=0.2, theta_deg=0.0)
root = solver.find_root(wave, 0.8)

# Electric-field eigenvector and Gary/Stix polarization index.
field = solver.electric_field(wave, root.omega)
polarization = solver.polarization(wave, root.omega)
print(polarization)
```

For a traced electromagnetic branch, evaluate polarization at every point with
`solver.branch_polarization(branch)`.

## Interactive explorer

```bash
uv run marimo edit notebooks/explorer.py
# or run as an app
uv run marimo run notebooks/explorer.py
```

The explorer currently opens on the standard bi-Maxwellian electron-anisotropy
preset and supports root finding, branch tracing, and polarization plots. See
[Interactive Explorer](explorer.md).

## Normalization

Use `Normalization` when working in physical units:

```python
normalization = hado.Normalization(
    frequency=3.0,
    velocity=2.0,
)
solver = hado.ElectrostaticSolver(
    [hado.UnmagnetizedKineticES(wp=3.0, vt=0.4)],
    normalization=normalization,
)
```

All frequencies returned by root finding and branch tracing are normalized by
`normalization.frequency`. Multiply by `normalization.frequency` to recover
physical frequency. See [Notation and Units](notation.md).

## Building distributions

```bash
uv build
```

The wheel and source distribution are written to `dist/`.
