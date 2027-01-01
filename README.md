# HADO

HADO is a modern Python port of the PDPY plasma dispersion relation solver package.
The project prioritizes mathematical and physical validity, a clean extensible
API, and an interactive workflow suitable for marimo/molab notebooks.
Performance work comes after correctness and validation.

## Layout

- `src/hado/` — new implementation.
- `tests/` — physics and mathematics validation tests.
- `reference/pdpy/` — original upstream implementation kept locally as a
  reference. It has its own Git history and is excluded from this repository.

The new code uses English for documentation, code, comments, commit messages,
and issues.

## Installation for development

The project is managed with uv:

```bash
uv sync
uv run pytest
```

Runtime dependencies are NumPy and SciPy. There is no required Fortran or
compiled extension. Development tools, including pytest, marimo, and
matplotlib, are installed by `uv sync` from the `dev` dependency group.

To build distributions:

```bash
uv build
```

For a pip-based editable install without the uv workflow:

```bash
python3 -m pip install -e .
python3 -m pip install pytest marimo matplotlib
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

For a cold magnetized plasma:

```python
solver = hado.ElectromagneticSolver(
    [
        hado.MagnetizedColdEM(wp=1.0, wc=-0.5),
        hado.MagnetizedColdEM(wp=0.1, wc=0.005),
    ],
    c=1.0,
)
seeds = solver.search_seeds(
    hado.Wave(k=0.7, theta_deg=30.0),
    real_guesses=[0.1, 0.5, 1.0],
    imag_guesses=[0.0],
)
branch = solver.trace(seeds[0], "theta_deg", np.linspace(0.0, 90.0, 91))
polarization = solver.branch_polarization(branch)
```

For electromagnetic solvers, `solver.polarization(wave, omega)` returns the
complex Gary/Stix electric-field polarization index

```text
P = -i (Ey / Ex) * sign(Re omega)
```

Positive real parts correspond to right-hand polarization (electron gyration
sense) and negative real parts to left-hand polarization (ion sense).
`branch_polarization(branch)` evaluates it at every converged branch point;
the real part is the usual handedness diagnostic, while circular polarization
has `P = ±1` and linear polarization has `Re(P) = 0`.

Frequencies returned by root finding and branch tracing are expressed in the
solver's normalized frequency unit. With the default `Normalization()`
(frequency = 1, velocity = 1), they are already in the same dimensionless units
as the input parameters. With a physical normalization, multiply returned
frequencies by `normalization.frequency` to recover physical frequency.

## Notation

- Frequency and velocity shorthand follows common plasma notation: `wp` is the
  plasma frequency, `wc` is the signed cyclotron frequency, `vt` is an
  isotropic thermal velocity, and `vd` is a drift velocity.
- Wave-vector components use `k_para` and `k_perp` relative to the background
  magnetic field. `NormalizedWave.k` is the signed scalar wavenumber, and
  `NormalizedWave.k_mag` is its non-negative magnitude.
- Anisotropic and ring models use `vt_para` and `vt_perp` for parallel and
  perpendicular thermal velocities. Isotropic models use a single `vt`.
- The ring model uses `v_ring` for the ring speed.
- Physics-symbol names use `para`/`perp`; mode values (`"parallel"`,
  `"perpendicular"`, `"oblique"`), class names, descriptive helper names, and
  prose use full words.
- `Branch.omega` stores the complex frequency, with `omega_real` and
  `omega_imag` exposed as array properties.

## Code structure

- `normalization.py` — immutable frequency/velocity/length normalization.
- `wave.py` — `Wave` and normalized wave-vector components.
- `special.py` — plasma dispersion function `Z`, its derivative, and scaled
  modified Bessel functions with stable evaluation.
- `susceptibility.py` — `Species` / `PreparedSusceptibility` interfaces and
  tensor helpers. A species is an immutable parameter object; `prepare()`
  performs all wave-vector-only work (Bessel sums, harmonic arrays, quadrature)
  once for repeated frequency evaluations.
- `models/` — built-in susceptibility models:
  - unmagnetized kinetic electrostatic and electromagnetic,
  - magnetized cold electromagnetic,
  - magnetized isotropic kinetic electromagnetic (parallel, perpendicular,
    oblique),
  - magnetized anisotropic kinetic electromagnetic (parallel and oblique),
  - magnetized ring-distribution kinetic electromagnetic,
  - parallel-propagating cold and kinetic electromagnetic.
- `roots.py` — Muller, safeguarded secant, and `scipy.optimize.newton`
  root-finding backends with convergence safeguards, known-root deflation,
  and structured results. Select one with
  `RootOptions(method="muller" | "secant" | "newton")`.
- `solver.py` — electrostatic, electromagnetic, and parallel-propagation
  dispersion equations; root search; 1D branch tracing; electric-field
  eigenvectors and polarization diagnostics.
- `branch.py` — `Seed`, `Branch`, branch continuation, and ASCII export.
- `two_fluid.py` — analytic cold two-fluid polynomial solver used as an
  independent validation check.

## Interactive explorer

The marimo explorer in `notebooks/explorer.py` provides a starting point for
interactive exploration and molab deployment:

```bash
uv run marimo edit notebooks/explorer.py
uv run marimo run notebooks/explorer.py
```

It currently includes presets for Langmuir damping, the electromagnetic
ion-beam instability, and the electron temperature-anisotropy instability.
All physics remains in the `hado` package; the notebook only builds inputs,
calls the public API, and renders results.

A repository-local `hado-marimo` skill is included under
`.agents/skills/hado-marimo/` (also visible through `.claude/skills/`) for
agents working on marimo notebooks in this repository.

## Physics and mathematics checks

The test suite includes:

- plasma dispersion function and scaled Bessel function identities,
- direct reference-value tests for every built-in susceptibility model,
- cold-limit checks of kinetic models against the full cold-fluid tensor
  including drift and oblique wave-vector terms,
- isotropic-limit equivalence of the anisotropic kinetic model,
- full-solver known-root checks:
  - Langmuir-wave Landau damping,
  - cold unmagnetized electromagnetic roots,
  - electrostatic tensor cold-plasma roots,
  - parallel cold-plasma polynomial roots,
  - two-fluid polynomial roots checked against the general electromagnetic
    solver,
  - digitized published reference points from Gary, Gosling & Forslund
    (1981) and Gary & Madland (1985),
  - ion-beam and electron-anisotropy benchmark roots and branch tracing,
- anisotropic bi-Maxwellian checks covering anisotropy, oblique propagation,
  and finite drift, including the cold-fluid limit,
- electric-field polarization checks for circular, linear, and branch
  diagnostics,
- ring-distribution quadrature, Bessel harmonic-sum convergence, and a direct
  velocity-space Vlasov-integral cross-check,
- ring-beam full-solver roots cross-checked against independent BO/PASS-K
  calculations,
- normalization scaling and parameter-mode validation.

## Current limitations and next steps

- Branch tracing is currently one-dimensional in `k` or `theta_deg`.
- Hosted molab deployment awaits a public repository or an authenticated
  workflow.
- The high-frequency ring-beam curve in Umeda et al. (2012) Fig. 1 is not
  reproduced from the stated parameters and equations; direct Vlasov
  integration and independent BO/PASS-K calculations agree with HADO instead.
- Optional performance work (for example Numba for ring-distribution
  quadrature or batched harmonic assembly) will be considered only after
  profiling.
