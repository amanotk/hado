---
name: hado-marimo
description: Build and maintain HADO marimo notebooks and molab-ready explorers.
---

# HADO marimo notebooks

Use this skill when creating or editing marimo notebooks or interactive
explorers for the HADO plasma dispersion solver.

## Environment

Use the repository uv environment:

```bash
uv sync
uv run pytest
uv run marimo edit notebooks/explorer.py   # edit interactively
uv run marimo run notebooks/explorer.py    # run app
uv run notebooks/explorer.py               # script-mode smoke test
uv run marimo check notebooks/explorer.py  # lint notebook structure
```

Notebook scripts must execute cleanly in script mode with default values.

## HADO usage in notebooks

Keep physics in `hado`, not in notebook cells. Typical workflow:

```python
import hado
import numpy as np

wave = hado.Wave(k=0.5, theta_deg=0.0)
solver = hado.ElectrostaticSolver(
    [hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)]
)
root = solver.find_root(wave, 1.1 - 0.002j)
seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
branch = solver.trace(seed, "k", np.linspace(0.2, 0.8, 61))
```

Notes:

- Root frequencies are in the solver's normalized frequency unit. Multiply by
  `normalization.frequency` to recover physical frequency.
- `root.converged` and `root.residual` should always be checked/displayed.
- Branch tracing returns `Branch.values`, `omega_real`, `omega_imag`,
  `residual`, and `converged`. Use `branch.wave_at(index)` to recover the wave
  vector at a branch point.
- Electromagnetic solvers provide `solver.electric_field(wave, omega)`,
  `solver.polarization(wave, omega)`, and
  `solver.branch_polarization(branch)`. The polarization convention is
  `P = -i (Ey / Ex) sign(Re omega)`; positive real parts are right-hand
  (electron gyration sense) and negative real parts are left-hand.
- `RootOptions(method="muller" | "secant" | "newton")` selects the root finder.
- `MagnetizedKineticEM` requires nonzero signed `wc`; electrons normally use
  negative `wc`. `MagnetizedRingKineticEM` also follows the signed-`wc`
  convention.
- The default explorer preset is the standard bi-Maxwellian electron
  anisotropy case; ring distributions are intentionally not exposed there yet.
- The published Umeda et al. (2012) high-frequency ring-beam curve is not
  reproduced by direct Vlasov integration or independent BO/PASS-K roots; do
  not present that digitized curve as a validated target.

## marimo style

- Keep UI widgets visible in both interactive and script modes.
- In script mode (`mo.app_meta().mode == "script"`), auto-run with default
  parameters. In interactive mode, wait for the run button.
- Do not use `try`/`except` for ordinary control flow.
- Render a final expression from each output cell.
- Run `uv run marimo check` and a script-mode execution before finishing.
- Keep dependencies in `pyproject.toml` / `uv.lock`; do not add ad-hoc shell
  installs to notebook code.

## Repository rules

Follow `AGENTS.md`: no commits or pushes without explicit user approval, and
all documentation and code comments must be in English.
