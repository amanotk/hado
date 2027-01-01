"""Magnetized kinetic susceptibility for a ring distribution."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import integrate, special

from ..normalization import Normalization
from ..special import SQRT_2, SQRT_PI, plasma_z, plasma_zp
from ..susceptibility import (
    PreparedTensor,
    Species,
    as_complex_array,
    make_tensor,
)
from ..wave import NormalizedWave
from ._util import (
    require_int,
    require_nonnegative,
    require_nonzero,
    require_positive,
)


def _bessel_j(n: np.ndarray, x) -> np.ndarray:
    return special.jv(n, x)


def _bessel_j_derivative(n: np.ndarray, x) -> np.ndarray:
    return 0.5 * (special.jv(n - 1.0, x) - special.jv(n + 1.0, x))


@dataclass(frozen=True)
class _PreparedMagnetizedRingKineticEM(PreparedTensor):
    wp2: float
    wc: float
    vt_para: float
    vt_perp: float
    vd: float
    k_para: float
    k_perp: float
    harmonics: np.ndarray
    an1: np.ndarray
    an2: np.ndarray
    bn1: np.ndarray
    bn2: np.ndarray
    cn1: np.ndarray
    cn2: np.ndarray

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        nn = self.harmonics
        vt_para = SQRT_2 * self.vt_para
        vt_perp = SQRT_2 * self.vt_perp
        vd = self.vd / vt_para
        tau = vt_perp / vt_para
        ww = z / (self.k_para * vt_para)
        k_para_scaled = (self.k_para * vt_para) / self.wc
        k_perp_scaled = (self.k_perp * vt_perp) / self.wc
        # The Landau contour depends on the sign of k_para, not on the
        # signed cyclotron frequency.
        sig = 1.0 if self.k_para > 0.0 else -1.0
        ww_expanded = ww[..., np.newaxis]
        zeta = ww_expanded - vd - nn / k_para_scaled
        eta = ww_expanded - nn / k_para_scaled
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            zn1 = plasma_z(zeta, sig)
            zn2 = plasma_zp(zeta, sig)

            xx = -np.sum(
                (nn**2 / k_perp_scaled**2)
                * (tau**2 * self.an1 * zn2 - 2.0 * nn / k_para_scaled * self.an2 * zn1),
                axis=-1,
            )
            xy = -np.sum(
                1.0j
                * nn
                / k_perp_scaled
                * (tau**2 * self.bn1 * zn2 - 2.0 * nn / k_para_scaled * self.bn2 * zn1),
                axis=-1,
            )
            xz = -np.sum(
                nn
                / k_perp_scaled
                * (
                    tau * eta * self.an1 * zn2
                    - 2.0 / tau * nn / k_para_scaled * eta * self.an2 * zn1
                ),
                axis=-1,
            )
            yy = -np.sum(
                tau**2 * self.cn1 * zn2 - 2.0 * nn / k_para_scaled * self.cn2 * zn1,
                axis=-1,
            )
            yz = np.sum(
                1.0j
                * (
                    tau * eta * self.bn1 * zn2
                    - 2.0 / tau * nn / k_para_scaled * eta * self.bn2 * zn1
                ),
                axis=-1,
            )
            zz = -np.sum(
                eta**2
                * (self.an1 * zn2 - 2.0 / tau**2 * nn / k_para_scaled * self.an2 * zn1),
                axis=-1,
            )

            xx = xx - 1.0
            xz = xz + self.k_perp / self.k_para
            yy = yy - 1.0
            zz = zz - (self.k_perp / self.k_para) ** 2
            tensor = make_tensor(
                xx,
                xy,
                xz,
                -xy,
                yy,
                yz,
                xz,
                -yz,
                zz,
            )
        return tensor * self.wp2


@dataclass(frozen=True)
class MagnetizedRingKineticEM(Species):
    """Electromagnetic susceptibility for a magnetized ring distribution.

    Perpendicular-velocity integrals are evaluated numerically. The
    distribution uses ``v_ring`` as the ring speed and ``vt_para``/``vt_perp``
    as parallel and perpendicular thermal spreads. ``wc`` is the signed
    cyclotron frequency; the Bessel integrals and Landau contour are consistent
    with this signed convention.

    Parameters
    ----------
    wp, wc:
        Plasma frequency and signed cyclotron frequency.
    vt_para, vt_perp:
        Parallel and perpendicular thermal velocities.
    v_ring:
        Ring speed.
    vd:
        Parallel drift velocity.
    n_max:
        Maximum absolute cyclotron harmonic number.
    integration:
        ``"quad"`` for adaptive QUADPACK integration or ``"simpson"`` for a
        fixed Simpson grid.
    n_samples:
        Number of Simpson grid points.
    xmin, xmax_factor:
        Integration bounds in the normalized perpendicular-velocity variable:
        ``xmin`` and ``xmax_factor * v_ring / (sqrt(2) vt_perp)``.
    """

    wp: float
    wc: float
    vt_para: float
    vt_perp: float
    v_ring: float
    vd: float = 0.0
    n_max: int = 20
    integration: str = "quad"
    n_samples: int = 501
    xmin: float = 0.0
    xmax_factor: float = 5.0

    response_kind = "tensor"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        require_nonzero(self.wc, "wc")
        require_positive(self.vt_para, "vt_para")
        require_positive(self.vt_perp, "vt_perp")
        require_positive(self.v_ring, "v_ring")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")
        require_int(self.n_max, "n_max", minimum=0)
        if self.integration not in {"quad", "simpson"}:
            raise ValueError("integration must be 'quad' or 'simpson'")
        require_int(self.n_samples, "n_samples", minimum=3)
        if not math.isfinite(self.xmin) or self.xmin < 0.0:
            raise ValueError("xmin must be finite and non-negative")
        require_positive(self.xmax_factor, "xmax_factor")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedTensor:
        k_para = require_nonzero(wave.k_para, "wave.k_para")
        k_perp = require_nonzero(wave.k_perp, "wave.k_perp")
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vt_para = self.vt_para / normalization.velocity
        vt_perp = self.vt_perp / normalization.velocity
        v_ring = self.v_ring / normalization.velocity
        vd = self.vd / normalization.velocity

        harmonics = np.arange(-self.n_max, self.n_max + 1, dtype=np.float64)
        b = v_ring / (SQRT_2 * vt_perp)
        a = SQRT_2 * k_perp * vt_perp / abs(wc)
        f0 = 2.0 / (np.exp(-(b**2)) + SQRT_PI * b * special.erfc(-b))
        xmin = self.xmin
        xmax = self.xmax_factor * b
        if xmax <= xmin:
            raise ValueError("integration upper bound must exceed xmin")

        if self.integration == "quad":
            an1, an2, bn1, bn2, cn1, cn2 = self._integrate_quad(
                harmonics, a, b, xmin, xmax
            )
        else:
            an1, an2, bn1, bn2, cn1, cn2 = self._integrate_simpson(
                harmonics, a, b, xmin, xmax
            )

        # The paper's Bessel argument is k_perp * v_perp / wc with the signed
        # cyclotron frequency. The quadrature uses |wc| for a positive
        # argument; J_n^2 and J_n'^2 are even under a sign flip, while
        # J_n J_n' is odd, so the B_n integrals acquire sign(wc).
        bn_sign = 1.0 if wc > 0.0 else -1.0
        return _PreparedMagnetizedRingKineticEM(
            wp2=wp**2,
            wc=wc,
            vt_para=vt_para,
            vt_perp=vt_perp,
            vd=vd,
            k_para=k_para,
            k_perp=k_perp,
            harmonics=harmonics,
            an1=f0 * an1,
            an2=f0 * an2,
            bn1=f0 * bn_sign * bn1,
            bn2=f0 * bn_sign * bn2,
            cn1=f0 * cn1,
            cn2=f0 * cn2,
        )

    def _integrate_quad(
        self,
        harmonics: np.ndarray,
        a: float,
        b: float,
        xmin: float,
        xmax: float,
    ) -> tuple[np.ndarray, ...]:
        def integrate_vector(func) -> np.ndarray:
            value, _ = integrate.quad_vec(func, xmin, xmax)
            return np.asarray(value, dtype=np.float64)

        def j1(x):
            return _bessel_j(harmonics, a * x)

        def j2(x):
            return _bessel_j_derivative(harmonics, a * x)

        def gaussian(x):
            return np.exp(-((x - b) ** 2))

        an1 = integrate_vector(lambda x: j1(x) ** 2 * gaussian(x) * x)
        an2 = integrate_vector(lambda x: j1(x) ** 2 * gaussian(x) * (x - b))
        bn1 = integrate_vector(lambda x: j1(x) * j2(x) * gaussian(x) * x * x)
        bn2 = integrate_vector(lambda x: j1(x) * j2(x) * gaussian(x) * (x - b) * x)
        cn1 = integrate_vector(lambda x: j2(x) ** 2 * gaussian(x) * x * x**2)
        cn2 = integrate_vector(lambda x: j2(x) ** 2 * gaussian(x) * (x - b) * x**2)
        return an1, an2, bn1, bn2, cn1, cn2

    def _integrate_simpson(
        self,
        harmonics: np.ndarray,
        a: float,
        b: float,
        xmin: float,
        xmax: float,
    ) -> tuple[np.ndarray, ...]:
        x = np.linspace(xmin, xmax, self.n_samples)
        n_grid = harmonics[:, np.newaxis]
        x_grid = x[np.newaxis, :]
        j1 = _bessel_j(n_grid, a * x_grid)
        j2 = _bessel_j_derivative(n_grid, a * x_grid)
        gaussian = np.exp(-((x_grid - b) ** 2))
        ja = j1 * j1 * gaussian
        jb = j1 * j2 * gaussian
        jc = j2 * j2 * gaussian
        an1 = integrate.simpson(ja * (x_grid - 0.0), x=x, axis=-1)
        an2 = integrate.simpson(ja * (x_grid - b), x=x, axis=-1)
        bn1 = integrate.simpson(jb * (x_grid - 0.0) * x_grid, x=x, axis=-1)
        bn2 = integrate.simpson(jb * (x_grid - b) * x_grid, x=x, axis=-1)
        cn1 = integrate.simpson(jc * (x_grid - 0.0) * x_grid**2, x=x, axis=-1)
        cn2 = integrate.simpson(jc * (x_grid - b) * x_grid**2, x=x, axis=-1)
        return (
            np.asarray(an1, dtype=np.float64),
            np.asarray(an2, dtype=np.float64),
            np.asarray(bn1, dtype=np.float64),
            np.asarray(bn2, dtype=np.float64),
            np.asarray(cn1, dtype=np.float64),
            np.asarray(cn2, dtype=np.float64),
        )
