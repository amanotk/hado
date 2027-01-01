# Validation and Limitations

HADO treats physics and mathematics validation as a priority over
performance. Run the test suite with:

```bash
uv sync
uv run pytest
```

## Validation coverage

The test suite includes:

- plasma dispersion function and scaled modified Bessel function identities,
- direct reference-value tests for every built-in susceptibility model,
- cold-limit checks of kinetic models against the full cold-fluid tensor
  including drift and oblique wave-vector terms,
- isotropic-limit equivalence of the anisotropic kinetic model,
- electrostatic and electromagnetic known-root checks,
- parallel cold-plasma polynomial and two-fluid comparators,
- digitized published reference points from Gary, Gosling & Forslund (1981)
  and Gary & Madland (1985),
- ion-beam and electron-anisotropy benchmark roots and branch tracing,
- ring-distribution quadrature convergence, harmonic convergence, direct
  velocity-space Vlasov-integral cross-checks, and independent BO/PASS-K
  root comparisons,
- electric-field polarization checks for circular, linear, and branch
  diagnostics,
- normalization scaling and parameter/mode validation.

## Ring-beam known limitation

The Maxwellian ring-beam susceptibility matches direct velocity-space Vlasov
integration and independent BO/PASS-K calculations for the Umeda et al. (2012)
configuration. However, the high-frequency branch plotted in Umeda et al.
(2012) Figure 1 is not reproduced from the stated parameters and equations.
For example, at $\theta=40^\circ$ and $k=0.2$, independent BO/PASS-K and HADO
give approximately $3.173+0.231i$ in units of the electron cyclotron
frequency, whereas the published high-frequency curve is near $3.9$.

The published high-frequency curve should therefore not be used as a
regression target without resolving the source of that discrepancy. The ring
model itself is validated by direct Vlasov integration and independent solver
comparisons.

## Other current limitations

- Branch tracing is currently one-dimensional in `k` or `theta_deg`.
- Ring distributions are not exposed as a preset in the explorer yet.
- Hosted molab deployment awaits a public repository or authenticated
  workflow.
- Optional performance work (for example compiled kernels) is not included;
  the current implementation is pure Python/NumPy/SciPy.
