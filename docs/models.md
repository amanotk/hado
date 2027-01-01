# Models

Every susceptibility model is an immutable `Species` object. Calling
`solver.prepare(wave)` converts all species to normalized, wave-dependent
`PreparedSusceptibility` objects once for repeated frequency evaluations.

## Model overview

| Class | Response | Physics | Main parameters |
|---|---|---|---|
| `UnmagnetizedKineticES` | scalar | Unmagnetized kinetic electrostatic | `wp`, `vt`, `vd` |
| `UnmagnetizedKineticEM` | tensor | Unmagnetized kinetic electromagnetic | `wp`, `vt`, `vd` |
| `MagnetizedColdEM` | tensor | Magnetized cold electromagnetic | `wp`, `wc`, `vd` |
| `MagnetizedKineticEM` | tensor | Isotropic magnetized kinetic | `wp`, `wc`, `vt`, `vd`, `n_max`, `mode` |
| `MagnetizedAnisotropicKineticEM` | tensor | Bi-Maxwellian magnetized kinetic | `wp`, `wc`, `vt_para`, `vt_perp`, `vd`, `n_max`, `mode` |
| `MagnetizedRingKineticEM` | tensor | Maxwellian ring-beam magnetized kinetic | `wp`, `wc`, `vt_para`, `vt_perp`, `v_ring`, `vd`, `n_max`, `integration` |
| `ParallelColdEM` | scalar | Cold parallel-propagating EM | `wp`, `wc`, `vd` |
| `ParallelKineticEM` | scalar | Kinetic parallel-propagating EM | `wp`, `wc`, `vt`, `vd` |

## Unmagnetized models

`UnmagnetizedKineticES` describes an electrostatic drifting Maxwellian:

```text
math
f(v) \propto \exp\left[-\frac{(v-v_d)^2}{2 v_t^2}\right].
```

It is a scalar susceptibility used by `ElectrostaticSolver`.
`UnmagnetizedKineticEM` is the corresponding tensor model with drift along the
wave vector; it is used by `ElectromagneticSolver`.

## Magnetized cold model

`MagnetizedColdEM` provides the closed-form cold-plasma 3x3 tensor with
parallel drift. It is useful as a fluid limit for kinetic models and for
analytic root checks.

## Magnetized isotropic kinetic model

`MagnetizedKineticEM` uses an isotropic Maxwellian with parallel drift. Its
`mode` can be `"auto"`, `"parallel"`, `"perpendicular"`, or `"oblique"`.
`auto` resolves the propagation geometry from `k_para` and `k_perp`.
The harmonic sum in oblique and perpendicular propagation runs from `-n_max`
to `+n_max`.

## Magnetized anisotropic kinetic model

`MagnetizedAnisotropicKineticEM` describes a bi-Maxwellian distribution with
parallel and perpendicular thermal velocities:

```text
math
\frac{T_\perp}{T_\parallel} \approx \left(\frac{v_{t\perp}}{v_{t\parallel}}\right)^2.
```

It supports `"auto"`, `"parallel"`, and `"oblique"` modes. Perpendicular
propagation is not implemented for this model.

## Magnetized ring-beam model

`MagnetizedRingKineticEM` uses a separable Maxwellian ring-beam distribution:

```text
math
f(v_\parallel, v_\perp) =
\frac{1}{\sqrt{2\pi} v_{t\parallel}}
\exp\left[-\frac{(v_\parallel-v_d)^2}{2 v_{t\parallel}^2}\right]
\frac{1}{2\pi A v_{t\perp}^2}
\exp\left[-\frac{(v_\perp-v_{\mathrm{ring}})^2}{2 v_{t\perp}^2}\right].
```

The perpendicular-velocity Bessel integrals are evaluated numerically.
`integration` selects `"quad"` (adaptive `quad_vec`) or `"simpson"` (fixed
Simpson grid with `n_samples`). The model matches direct velocity-space
Vlasov integration and independent BO/PASS-K roots; see
[Validation and Limitations](validation.md) for the published Figure 1
caveat.

## Parallel-propagating models

`ParallelColdEM` and `ParallelKineticEM` are scalar models for strictly
parallel propagation (`theta_deg` a multiple of 180 degrees). They are used
with `ParallelElectromagneticSolver`.

## Preparing models directly

```python
import hado

species = hado.MagnetizedKineticEM(wp=1.0, wc=-0.5, vt=0.3, n_max=16)
wave = hado.Wave(k=0.5, theta_deg=30.0)
normalization = hado.Normalization()
prepared = species.prepare(wave.normalized(normalization), normalization)

tensor = prepared(1.2 + 0.05j)
```

The prepared object holds Bessel arrays, harmonic indices, and quadrature
results, so repeated frequency evaluations are inexpensive.
