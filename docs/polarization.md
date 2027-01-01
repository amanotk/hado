# Polarization

Electromagnetic solvers provide electric-field eigenvectors and the
Gary/Stix polarization index.

## Definition

For an electric-field eigenvector with components $E_x$ and $E_y$
perpendicular to the background magnetic field, the polarization index is

```text
math
P = -i \frac{E_y}{E_x} \frac{\operatorname{Re}\omega}{|\operatorname{Re}\omega|}.
```

The sign factor uses $+1$ when $\operatorname{Re}\omega=0$.

- $\operatorname{Re}(P) > 0$: right-hand polarization (electron gyration
  sense).
- $\operatorname{Re}(P) < 0$: left-hand polarization (ion gyration sense).
- Circular polarization: $P=\pm 1$.
- Linear polarization: $\operatorname{Re}(P)=0$.
- General elliptical polarization: $P$ is complex; the real part is the
  usual handedness diagnostic.

If $E_x$ is negligibly small compared with the vector norm, the ratio is not
numerically meaningful and the polarization is returned as `nan`.

## API

```python
field = solver.electric_field(wave, omega)
P = solver.polarization(wave, omega)
P_branch = solver.branch_polarization(branch)
```

The electric field is normalized to unit norm with a deterministic phase
choice, so repeated calculations are reproducible. Overall phase and
normalization cancel from $E_y/E_x$.

For branch diagnostics, `branch_polarization(branch)` returns a complex array
with `nan` entries at non-converged branch points.

## Quick check

```python
import hado

solver = hado.ElectromagneticSolver(
    [hado.MagnetizedColdEM(wp=1.0, wc=-1.0)],
    c=10.0,
)
wave = hado.Wave(k=0.2, theta_deg=0.0)
root = solver.find_root(wave, 0.8)

P = solver.polarization(wave, root.omega)
print(P)         # approximately +1 for this right-hand mode
```

The implementation follows the same convention as the original PDPY
polarization diagnostic (`pol = Re(-i Ey/Ex * sign(Re omega))`).
