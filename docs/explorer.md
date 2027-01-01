# Interactive Explorer

The repository includes a marimo explorer at `notebooks/explorer.py`.

## Run locally

```bash
uv sync
uv run marimo edit notebooks/explorer.py   # edit interactively
uv run marimo run notebooks/explorer.py    # run as an app
```

Non-interactive validation with defaults:

```bash
uv run marimo check notebooks/explorer.py
uv run notebooks/explorer.py
```

## Presets

The explorer currently provides:

- **Standard bi-Maxwellian** — electron temperature anisotropy in a
  magnetized electron-ion plasma; this is the default preset.
- **Langmuir damping** — electrostatic Landau damping in an unmagnetized
  plasma.
- **Ion beam instability** — electromagnetic ion-beam instability.

For the standard bi-Maxwellian and ion-beam presets, the explorer displays
real frequency, growth/damping rate, and electric-field polarization along
the traced branch.

## Controls

- `k` and `theta_deg` set the wave vector.
- `Re(guess omega)` and `Im(guess omega)` select the root search seed.
- Trace parameter (`k` or `theta_deg`), start, stop, and number of points.
- **Solve and trace** runs the root search and branch trace.

In script mode, the notebook runs automatically with the default preset and
parameters.

## Repository-local agent skill

A repository-local `hado-marimo` skill is included under
`.agents/skills/hado-marimo/` (also visible through `.claude/skills/`) for
agents working on HADO marimo notebooks.

## Molab

Hosted molab deployment requires either a public GitHub repository or an
authenticated workflow. The explorer notebook and default standard
bi-Maxwellian case are ready to use once the repository is public; add the
molab link here after the public deployment is verified.
