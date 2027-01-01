# HADO

HADO is a modern Python port of the PDPY plasma dispersion relation solver
package. It provides linear kinetic and cold-plasma susceptibility models,
complex root finding, branch tracing, and electromagnetic polarization
diagnostics through a NumPy/SciPy-based API.

- Physics and mathematics validation come first.
- The API is designed to be clean and extensible.
- Interactive exploration is supported through marimo/molab notebooks.
- Development and packaging use [uv](https://docs.astral.sh/uv/).

## Documentation

Full documentation is built with MkDocs and published at:

- <https://amanotk.github.io/hado/>

To build or serve the documentation locally:

```bash
uv sync --group docs
uv run mkdocs serve
uv run mkdocs build --strict
```

## Installation

For development, testing, notebooks, and linting:

```bash
uv sync
uv run pytest
```

Runtime dependencies are NumPy and SciPy. There is no required Fortran or
compiled extension. Development tools, including pytest, marimo, matplotlib,
and Ruff, are installed by `uv sync` from the `dev` dependency group.

For a pip-based editable install without uv:

```bash
python3 -m pip install -e .
python3 -m pip install pytest marimo matplotlib ruff
```

To build distributions:

```bash
uv build
```

## Quick example

```python
import numpy as np
import hado

# Unmagnetized kinetic electrostatic solver
species = hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)
solver = hado.ElectrostaticSolver([species])
wave = hado.Wave(k=0.5)

root = solver.find_root(wave, 1.1 - 0.002j)
print(root.omega)  # ~1.10573 - 0.00216j (Landau-damped Langmuir wave)

seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
branch = solver.trace(seed, "k", np.linspace(0.3, 0.8, 26))
print(branch.omega_real, branch.omega_imag, branch.residual)
```

Electromagnetic solvers also provide electric-field eigenvectors and the
Gary/Stix polarization index:

```python
solver = hado.ElectromagneticSolver(
    [hado.MagnetizedColdEM(wp=1.0, wc=-1.0)],
    c=10.0,
)
wave = hado.Wave(k=0.2, theta_deg=0.0)
root = solver.find_root(wave, 0.8)
print(solver.polarization(wave, root.omega))
```

See the [documentation](https://amanotk.github.io/hado/) for notation,
models, solvers, polarization conventions, and validation details.

## Interactive explorer

The marimo explorer in `notebooks/explorer.py` provides interactive root
finding, branch tracing, and electromagnetic polarization plots:

```bash
uv run marimo edit notebooks/explorer.py
uv run marimo run notebooks/explorer.py
```

The default preset is the standard bi-Maxwellian electron-anisotropy case;
Langmuir damping and ion-beam instability presets are also included.

A repository-local `hado-marimo` skill is included under
`.agents/skills/hado-marimo/` (also visible through `.claude/skills/`) for
agents working on marimo notebooks in this repository.

## Repository layout

- `src/hado/` — implementation.
- `tests/` — physics, mathematics, and API validation tests.
- `examples/` — plotting scripts and generated validation figures.
- `notebooks/` — marimo/molab explorer notebook.
- `docs/` — MkDocs documentation.
- `.agents/skills/` — repository-local agent skills.
- `reference/pdpy/` — original upstream implementation kept locally as a
  reference; ignored by this repository.

## License

HADO is released under the BSD license. The original PDPY attribution is
preserved in `LICENSE`. See `CITATION.cff` for citation metadata.
