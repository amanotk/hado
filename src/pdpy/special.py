"""Special functions used by plasma susceptibility models."""

from __future__ import annotations

import numpy as np
from scipy import special

SQRT_PI = np.sqrt(np.pi)
SQRT_2 = np.sqrt(2.0)


def _sign(value: float, name: str) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    raise ValueError(f"{name} must be nonzero to select the Landau contour")


def plasma_z(z, k_sign: float = 1.0):
    """Plasma dispersion function :math:`Z(\\zeta)`.

    The analytic continuation is selected by ``k_sign``, the sign of the
    relevant wavenumber (usually ``k_parallel``). For positive ``k_sign``
    and real ``z`` this returns the standard Landau contour value with the
    usual positive imaginary part; changing the sign of ``k_sign`` selects
    the opposite side of the real axis.
    """

    s = _sign(float(k_sign), "k_sign")
    z = np.asarray(z, dtype=np.complex128)
    return 1j * SQRT_PI * s * special.wofz(s * z)


def plasma_zp(z, k_sign: float = 1.0):
    """Derivative :math:`Z'(\\zeta)` of the plasma dispersion function.

    Uses the identity ``Z'(z) = -2 * (1 + z * Z(z))``.
    """

    z = np.asarray(z, dtype=np.complex128)
    return -2.0 * (1.0 + z * plasma_z(z, k_sign))


def scaled_iv(n, x):
    """Exponentially scaled modified Bessel function ``exp(-x) I_n(x)``."""

    return special.ive(n, x)


def scaled_ivp(n, x):
    """Exponentially scaled derivative ``exp(-x) I'_n(x)``."""

    return 0.5 * (special.ive(n - 1, x) + special.ive(n + 1, x))
