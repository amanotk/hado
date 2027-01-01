# Solvers and Diagnostics

## Solver classes

| Class | Species response | Dispersion equation |
|---|---|---|
| `ElectrostaticSolver` | scalar or tensor | Electrostatic condition |
| `ElectromagneticSolver` | tensor | 3x3 electromagnetic determinant |
| `ParallelElectromagneticSolver` | scalar | Strictly parallel electromagnetic condition |

For a fixed wave vector, `solver.prepare(wave)` returns a prepared dispersion
equation. The preparation step performs all wave-dependent work (Bessel
arrays, harmonic indices, quadrature) once; root finding then repeatedly
evaluates only the frequency dependence.

## Dispersion equations

With scaled susceptibilities $S_s(\omega)=\chi_s(\omega)\omega^2$:

- Scalar electrostatic:

  ```text
  math
  D(\omega) = \omega^2 + \sum_s S_s(\omega).
  ```

- Tensor electrostatic:

  ```text
  math
  D(\omega) =
  \hat{\mathbf{k}}^{\mathsf{T}}
  \left(\omega^2 I + \sum_s S_s(\omega)\right)
  \hat{\mathbf{k}}.
  ```

- Electromagnetic:

  ```text
  math
  D(\omega) =
  \det\left[
  \omega^2 I + \sum_s S_s(\omega)
  + c^2\left(\mathbf{k}\mathbf{k} - k^2 I\right)
  \right].
  ```

- Strictly parallel electromagnetic:

  ```text
  math
  D(\omega) = \omega^2 - (k_\parallel c)^2 + \sum_s S_s(\omega).
  ```

The solvers divide the determinant/residual by the appropriate power of `c`
for numerical scaling; this does not change the roots.

## Root finding

```python
root = solver.find_root(
    wave,
    guess=0.1 + 0.02j,
    options=hado.RootOptions(method="muller"),
)
```

`RootOptions` supports:

- `"muller"` (default): complex Muller iteration with safeguards,
- `"secant"`: package safeguards around the secant method,
- `"newton"`: `scipy.optimize.newton`; without an analytic derivative SciPy
  uses its secant fallback.

Convergence is checked using both the iteration change and the dispersion
residual. The returned `RootResult` contains `omega`, `residual`, `iterations`,
`converged`, and `message`.

`find_root` accepts `known_roots` for deflation. `search_seeds` scans a grid
of real and imaginary guesses and uses deflation to avoid returning the same
root repeatedly.

## Branch tracing

```python
seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
branch = solver.trace(seed, "k", np.linspace(0.05, 0.5, 25))
```

`solver.trace(seed, parameter, values)` traces a branch along `"k"` or
`"theta_deg"` using linear continuation from previous converged roots. The
returned `Branch` contains:

- `values`, `omega`, `residual`, `iterations`, `converged`,
- `omega_real` and `omega_imag`,
- `wave_at(index)` to reconstruct the wave vector at a branch point,
- `to_dict()` and `write_ascii(...)`.

Branch tracing is currently one-dimensional.

## Electromagnetic diagnostics

For electromagnetic equations, the solver provides:

```python
field = solver.electric_field(wave, root.omega)
polarization = solver.polarization(wave, root.omega)
branch_polarization = solver.branch_polarization(branch)
```

`electric_field` returns the normalized electric-field eigenvector obtained
from the null space of the dispersion tensor. `polarization` returns the
complex Gary/Stix polarization index; see [Polarization](polarization.md) for
the sign convention and interpretation. Electrostatic solvers do not define
an electromagnetic polarization and raise `NotImplementedError` if asked.
