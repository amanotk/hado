# Notation and Units

HADO uses compact plasma-physics notation in Python identifiers:

- `wp`: plasma frequency.
- `wc`: signed cyclotron frequency. Electrons normally use negative `wc`;
  reversing the sign of the background magnetic field reverses the sign of
  `wc` for every species.
- `vt`: isotropic thermal velocity, defined as the Gaussian width in
  $f(v) \propto \exp[-(v-v_d)^2/(2 v_t^2)]$.
- `vt_para`, `vt_perp`: parallel and perpendicular thermal velocities for
  anisotropic and ring models.
- `vd`: drift velocity. It is parallel to the background magnetic field in
  magnetized models and along the wave vector in unmagnetized models.
- `v_ring`: perpendicular ring speed in the ring-beam distribution.
- `theta_deg`: angle between the wave vector and the background magnetic
  field, in degrees.
- `k`: signed scalar wavenumber for `Wave`.
- `k_para`, `k_perp`: wave-vector components parallel and perpendicular to
  the background magnetic field.
- `k_mag`: non-negative wave-vector magnitude.
- `omega`: complex frequency $\omega = \omega_r + i\gamma$. Positive
  imaginary part means growth; negative imaginary part means damping.
- `P`: electric-field polarization index (see [Polarization](polarization.md)).

Python identifiers use `para` and `perp`; user-facing mode strings
(`"parallel"`, `"perpendicular"`, `"oblique"`), class names, and prose use
full words.

## Wave-vector geometry

`Wave(k, theta_deg)` places the wave vector in the $x$-$z$ plane with the
background magnetic field along $z$:

```text
math
\mathbf{k} = (k_\perp, 0, k_\parallel)
```

with

```text
math
k_\parallel = k \cos\theta, \qquad k_\perp = k \sin\theta.
```

`NormalizedWave` stores dimensionless `k_para`, `k_perp`, and signed `k`, and
provides `k_mag`, `k_hat`, and `k_vector`.

## Susceptibility scaling

Species models return the scaled susceptibility

```text
math
S(\omega) = \chi(\omega)\omega^2.
```

This makes the electrostatic and electromagnetic dispersion functions
directly polynomial-like in $\omega^2$ and avoids repeated division by
$\omega^2$.

## Normalization

`Normalization(frequency, velocity)` defines the reference frequency and
velocity used to make equations dimensionless:

- frequencies are divided by `frequency`,
- velocities are divided by `velocity`,
- wavenumbers are multiplied by `velocity / frequency`,
- `normalization.length = velocity / frequency`.

Species parameters supplied to a `Species` object are in physical units. A
solver converts them to dimensionless values internally with its
`normalization`. Root frequencies and branch frequencies are returned in the
solver's normalized frequency unit.

## Sign conventions

- `wc` is signed everywhere. The Landau contour selected by the plasma
  dispersion function depends on the sign of `k_para`, not on the sign of
  `wc`.
- Flipping the sign of the background magnetic field flips every species'
  `wc` consistently.
- Ring-model Bessel integrals are evaluated with a positive argument and
  acquire the appropriate sign factor for the odd `Bn` terms.
