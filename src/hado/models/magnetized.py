"""Magnetized plasma susceptibility models."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..normalization import Normalization
from ..special import (
    SQRT_2,
    plasma_z,
    plasma_zp,
    scaled_iv,
    scaled_ivp,
)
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
    resolve_propagation_mode,
)


@dataclass(frozen=True)
class _PreparedMagnetizedColdEM(PreparedTensor):
    k_para: float
    k_perp: float
    wp2: float
    wc: float
    vd: float

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            wd = z - self.k_para * self.vd
            denominator = self.wc**2 - wd**2
            q = self.wp2 / denominator
            k_perp_vd = self.k_perp * self.vd
            xx = (wd**2) * q
            xy = 1j * wd * self.wc * q
            xz = wd * k_perp_vd * q
            yz = -1j * self.wc * k_perp_vd * q
            zz = -(self.wp2 * z**2) / (wd**2) + q * (k_perp_vd**2)
            return make_tensor(
                xx,
                xy,
                xz,
                -xy,
                xx,
                yz,
                xz,
                -yz,
                zz,
            )


@dataclass(frozen=True)
class MagnetizedColdEM(Species):
    """Magnetized cold electromagnetic susceptibility.

    Parameters
    ----------
    wp:
        Plasma frequency.
    wc:
        Signed cyclotron frequency.
    vd:
        Drift velocity parallel to the background magnetic field.
    """

    wp: float
    wc: float
    vd: float = 0.0

    response_kind = "tensor"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        if not math.isfinite(self.wc):
            raise ValueError("wc must be finite")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedTensor:
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vd = self.vd / normalization.velocity
        return _PreparedMagnetizedColdEM(
            k_para=wave.k_para,
            k_perp=wave.k_perp,
            wp2=wp**2,
            wc=wc,
            vd=vd,
        )


@dataclass(frozen=True)
class _PreparedMagnetizedKineticEM(PreparedTensor):
    mode: str
    k_para: float
    k_perp: float
    wp2: float
    wc: float
    vt: float
    vd: float
    rho: float
    sqrt_rho: float
    p: float
    sign_k: float
    sign_wc: float
    v0: float
    harmonics: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    e3: np.ndarray

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.mode == "parallel":
                tensor = self._parallel(z)
            elif self.mode == "perpendicular":
                tensor = self._perpendicular(z)
            else:
                tensor = self._oblique(z)
        return tensor * self.wp2

    def _parallel(self, z: np.ndarray) -> np.ndarray:
        w = z - self.k_para * self.vd
        xi0 = w * self.p
        xip = (w - self.wc) * self.p
        xim = (w + self.wc) * self.p
        zp_value = plasma_z(xip, self.sign_k)
        z0_value = plasma_zp(xi0, self.sign_k)
        zm_value = plasma_z(xim, self.sign_k)

        xx = 0.5 * xi0 * (zp_value + zm_value)
        xy = 0.5 * xi0 * (zp_value - zm_value) * 1.0j
        zz = -((z * self.p) ** 2) * z0_value
        return make_tensor(
            xx,
            xy,
            0.0,
            -xy,
            xx,
            0.0,
            0.0,
            0.0,
            zz,
        )

    def _perpendicular(self, z: np.ndarray) -> np.ndarray:
        harmonics = self.harmonics
        e1 = self.e1
        e3 = self.e3
        v0 = self.v0
        z_expanded = z[..., np.newaxis]
        xi = z_expanded / (z_expanded - harmonics * self.wc)
        s_n2_e1_xi = np.sum((harmonics**2 * e1) * xi, axis=-1)
        s_e3_xi = np.sum(e3 * xi, axis=-1)
        s_n_e1_xi = np.sum(harmonics * e1 * xi, axis=-1)
        s_n_e3_xi = np.sum(harmonics * e3 * xi, axis=-1)
        s_e1_xi = np.sum(e1 * xi, axis=-1)

        xx = -s_n2_e1_xi / self.rho
        xy = 1.0j * s_n_e3_xi
        xz = -s_n_e1_xi * v0 / self.sqrt_rho
        yy = -s_e3_xi * 2.0 * self.rho + xx
        yz = -s_e3_xi * v0 * 1.0j * self.sqrt_rho
        zz = s_e1_xi * (v0**2 - 1.0) + v0**2
        return make_tensor(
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

    def _oblique(self, z: np.ndarray) -> np.ndarray:
        harmonics = self.harmonics
        e1 = self.e1
        e3 = self.e3
        v0 = self.v0
        p = self.p
        w = z - self.k_para * self.vd
        w_expanded = w[..., np.newaxis]
        xi0 = w / p
        xin = (w_expanded - harmonics * self.wc) / p
        zn1 = plasma_z(xin, self.sign_k)
        zn2 = plasma_zp(xin, self.sign_k) / SQRT_2
        zn3 = v0 * zn1 - zn2

        s_n2_e1_zn1 = np.sum((harmonics**2 * e1) * zn1, axis=-1)
        s_n_e3_zn1 = np.sum(harmonics * e3 * zn1, axis=-1)
        s_n_e1_zn3 = np.sum(harmonics * e1 * zn3, axis=-1)
        s_e3_zn1 = np.sum(e3 * zn1, axis=-1)
        s_e3_zn3 = np.sum(e3 * zn3, axis=-1)
        s_e1_zz = np.sum(
            e1 * (-SQRT_2 * xin * zn2 - 2.0 * v0 * zn2 + v0**2 * zn1),
            axis=-1,
        )

        xx = s_n2_e1_zn1 * xi0 / self.rho
        xy = -s_n_e3_zn1 * xi0 * 1.0j
        xz = s_n_e1_zn3 * xi0 / self.sqrt_rho * self.sign_wc
        yy = s_e3_zn1 * xi0 * 2.0 * self.rho + xx
        yz = s_e3_zn3 * xi0 * 1.0j * self.sqrt_rho * self.sign_wc
        zz = s_e1_zz * xi0 + v0**2
        return make_tensor(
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


@dataclass(frozen=True)
class MagnetizedKineticEM(Species):
    """Magnetized kinetic electromagnetic susceptibility with isotropic temperature.

    Parameters
    ----------
    wp, wc, vt, vd:
        Plasma frequency, signed cyclotron frequency, isotropic thermal
        velocity, and parallel drift velocity.
    n_max:
        Maximum absolute cyclotron harmonic number included in oblique and
        perpendicular sums. The sum runs from ``-n_max`` to ``+n_max``.
    mode:
        ``"auto"`` selects parallel, perpendicular, or oblique propagation
        from the wave-vector components. Explicit modes are useful to make
        the geometric limit unambiguous.
    """

    wp: float
    wc: float
    vt: float
    vd: float = 0.0
    n_max: int = 20
    mode: str = "auto"

    response_kind = "tensor"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        require_nonzero(self.wc, "wc")
        require_positive(self.vt, "vt")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")
        require_int(self.n_max, "n_max", minimum=0)
        if self.mode not in {"auto", "parallel", "perpendicular", "oblique"}:
            raise ValueError(
                "mode must be 'auto', 'parallel', 'perpendicular', or 'oblique'"
            )

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedTensor:
        mode = resolve_propagation_mode(
            self.mode,
            wave.k_para,
            wave.k_perp,
            allowed=("parallel", "perpendicular", "oblique"),
        )
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vt = self.vt / normalization.velocity
        vd = self.vd / normalization.velocity
        sign_k = 1.0 if wave.k_para > 0.0 else -1.0
        sign_wc = 1.0 if wc > 0.0 else -1.0

        if mode == "parallel":
            harmonics = np.arange(3, dtype=np.float64) - 1.0
            empty = np.zeros(3, dtype=np.float64)
            return _PreparedMagnetizedKineticEM(
                mode=mode,
                k_para=wave.k_para,
                k_perp=wave.k_perp,
                wp2=wp**2,
                wc=wc,
                vt=vt,
                vd=vd,
                rho=0.0,
                sqrt_rho=0.0,
                p=1.0 / (SQRT_2 * wave.k_para * vt),
                sign_k=sign_k,
                sign_wc=sign_wc,
                v0=vd / vt,
                harmonics=harmonics,
                e1=empty,
                e2=empty,
                e3=empty,
            )

        rho = (wave.k_perp * vt / wc) ** 2
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(
                "failed to compute a positive finite rho = (k_perp vt / wc)^2"
            )
        harmonics = np.arange(-self.n_max, self.n_max + 1, dtype=np.float64)
        e1 = np.asarray(scaled_iv(harmonics, rho), dtype=np.float64)
        e2 = np.asarray(scaled_ivp(harmonics, rho), dtype=np.float64)
        e3 = e1 - e2
        p = SQRT_2 * wave.k_para * vt if mode == "oblique" else 0.0
        return _PreparedMagnetizedKineticEM(
            mode=mode,
            k_para=wave.k_para,
            k_perp=wave.k_perp,
            wp2=wp**2,
            wc=wc,
            vt=vt,
            vd=vd,
            rho=rho,
            sqrt_rho=math.sqrt(rho),
            p=p,
            sign_k=sign_k,
            sign_wc=sign_wc,
            v0=vd / vt,
            harmonics=harmonics,
            e1=e1,
            e2=e2,
            e3=e3,
        )


@dataclass(frozen=True)
class _PreparedMagnetizedAnisotropicKineticEM(PreparedTensor):
    mode: str
    k_para: float
    k_perp: float
    wp2: float
    wc: float
    vt_para: float
    vt_perp: float
    vd: float
    tau: float
    v0: float
    v1: float
    rho: float
    sqrt_rho: float
    p: float
    sign_k: float
    sign_wc: float
    harmonics: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    e3: np.ndarray

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if self.mode == "parallel":
                tensor = self._parallel(z)
            else:
                tensor = self._oblique(z)
        return tensor * self.wp2

    def _parallel(self, z: np.ndarray) -> np.ndarray:
        harmonics = np.array([-1.0, 0.0, 1.0])
        w = z - self.k_para * self.vd
        q = harmonics * self.wc
        r = w[..., np.newaxis] - q
        xn = r / self.p
        yn = (r * self.tau + q) / self.p
        zn1 = plasma_z(xn, self.sign_k)
        zn2 = plasma_zp(xn, self.sign_k) / SQRT_2
        zn3 = self.v0 * zn1 - zn2
        pn = (self.tau - 1.0) + yn * zn1
        qn = (self.v0 * (self.tau - 1.0) + yn * zn3) / math.sqrt(self.tau)

        p_minus = pn[..., 0]
        p_plus = pn[..., 2]
        q_zero = qn[..., 1]
        xx = 0.5 * (p_plus + p_minus)
        xy = 0.5j * (p_plus - p_minus)
        zz = (z * q_zero + self.v1 * z) / (self.k_para * self.vt_perp)
        return make_tensor(
            xx,
            xy,
            0.0,
            -xy,
            xx,
            0.0,
            0.0,
            0.0,
            zz,
        )

    def _oblique(self, z: np.ndarray) -> np.ndarray:
        harmonics = self.harmonics
        e1 = self.e1
        e3 = self.e3
        w = z - self.k_para * self.vd
        w_expanded = w[..., np.newaxis]
        q = harmonics * self.wc
        r = w_expanded - q
        s = z[..., np.newaxis] - q
        xn = r / self.p
        yn = (r * self.tau + q) / self.p
        zn1 = plasma_z(xn, self.sign_k)
        zn2 = plasma_zp(xn, self.sign_k) / SQRT_2
        zn3 = self.v0 * zn1 - zn2
        pn = (self.tau - 1.0) + yn * zn1
        qn = (self.v0 * (self.tau - 1.0) + yn * zn3) / math.sqrt(self.tau)

        xx = np.sum((harmonics**2 * e1) * pn, axis=-1) / self.rho
        xy = -np.sum(harmonics * e3 * pn, axis=-1) * 1.0j
        xz = np.sum(harmonics * e1 * qn, axis=-1) / self.sqrt_rho * self.sign_wc
        yy = np.sum(e3 * pn, axis=-1) * 2.0 * self.rho + xx
        yz = np.sum(e3 * qn, axis=-1) * 1.0j * self.sqrt_rho * self.sign_wc
        zz = (np.sum(e1 * s * qn, axis=-1) + self.v1 * z) / (self.k_para * self.vt_perp)
        return make_tensor(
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


@dataclass(frozen=True)
class MagnetizedAnisotropicKineticEM(Species):
    """Magnetized kinetic electromagnetic susceptibility with temperature anisotropy.

    Parameters
    ----------
    wp, wc, vd:
        Plasma frequency, signed cyclotron frequency, and parallel drift.
    vt_para, vt_perp:
        Parallel and perpendicular thermal velocities. The anisotropy ratio is
        ``(vt_perp / vt_para)**2``.
    n_max:
        Maximum absolute cyclotron harmonic number used for oblique propagation.
    mode:
        ``"auto"``, ``"parallel"``, or ``"oblique"``. Perpendicular propagation
        is not implemented for the anisotropic model.
    """

    wp: float
    wc: float
    vt_para: float
    vt_perp: float
    vd: float = 0.0
    n_max: int = 20
    mode: str = "auto"

    response_kind = "tensor"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        require_nonzero(self.wc, "wc")
        require_positive(self.vt_para, "vt_para")
        require_positive(self.vt_perp, "vt_perp")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")
        require_int(self.n_max, "n_max", minimum=0)
        if self.mode not in {"auto", "parallel", "oblique"}:
            raise ValueError("mode must be 'auto', 'parallel', or 'oblique'")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedTensor:
        mode = resolve_propagation_mode(
            self.mode,
            wave.k_para,
            wave.k_perp,
            allowed=("parallel", "oblique"),
        )
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vt_para = self.vt_para / normalization.velocity
        vt_perp = self.vt_perp / normalization.velocity
        vd = self.vd / normalization.velocity
        tau = (vt_perp / vt_para) ** 2
        sign_k = 1.0 if wave.k_para > 0.0 else -1.0
        sign_wc = 1.0 if wc > 0.0 else -1.0

        if mode == "parallel":
            n_placeholder = np.array([-1.0, 0.0, 1.0])
            empty = np.zeros(3, dtype=np.float64)
            return _PreparedMagnetizedAnisotropicKineticEM(
                mode=mode,
                k_para=wave.k_para,
                k_perp=wave.k_perp,
                wp2=wp**2,
                wc=wc,
                vt_para=vt_para,
                vt_perp=vt_perp,
                vd=vd,
                tau=tau,
                v0=vd / vt_para,
                v1=vd / vt_perp,
                rho=0.0,
                sqrt_rho=0.0,
                p=SQRT_2 * wave.k_para * vt_para,
                sign_k=sign_k,
                sign_wc=sign_wc,
                harmonics=n_placeholder,
                e1=empty,
                e2=empty,
                e3=empty,
            )

        rho = (wave.k_perp * vt_perp / wc) ** 2
        if not math.isfinite(rho) or rho <= 0.0:
            raise ValueError(
                "failed to compute a positive finite rho = (k_perp vt_perp / wc)^2"
            )
        harmonics = np.arange(-self.n_max, self.n_max + 1, dtype=np.float64)
        e1 = np.asarray(scaled_iv(harmonics, rho), dtype=np.float64)
        e2 = np.asarray(scaled_ivp(harmonics, rho), dtype=np.float64)
        e3 = e1 - e2
        return _PreparedMagnetizedAnisotropicKineticEM(
            mode=mode,
            k_para=wave.k_para,
            k_perp=wave.k_perp,
            wp2=wp**2,
            wc=wc,
            vt_para=vt_para,
            vt_perp=vt_perp,
            vd=vd,
            tau=tau,
            v0=vd / vt_para,
            v1=vd / vt_perp,
            rho=rho,
            sqrt_rho=math.sqrt(rho),
            p=SQRT_2 * wave.k_para * vt_para,
            sign_k=sign_k,
            sign_wc=sign_wc,
            harmonics=harmonics,
            e1=e1,
            e2=e2,
            e3=e3,
        )
