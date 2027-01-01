"""Unmagnetized kinetic plasma susceptibility models."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..normalization import Normalization
from ..special import SQRT_2, plasma_z, plasma_zp
from ..susceptibility import (
    PreparedScalar,
    PreparedTensor,
    Species,
    as_complex_array,
    make_tensor,
)
from ..wave import NormalizedWave
from ._util import require_nonnegative, require_nonzero, require_positive


@dataclass(frozen=True)
class _PreparedUnmagnetizedKineticES(PreparedScalar):
    k_vd: float
    p: float
    q: float
    sign_k: float

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            xi = (z - self.k_vd) * self.p
            return self.q * plasma_zp(xi, self.sign_k) * z**2


@dataclass(frozen=True)
class UnmagnetizedKineticES(Species):
    """Unmagnetized kinetic electrostatic susceptibility.

    A drifting Maxwellian with thermal velocity ``vt`` (the 1D Gaussian
    parameter, so ``f(v) ~ exp(-(v-vd)**2 / (2 vt**2))``).
    """

    wp: float
    vt: float
    vd: float = 0.0

    response_kind = "scalar"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        require_positive(self.vt, "vt")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedScalar:
        k = require_nonzero(wave.k_scalar, "wave.k")
        wp = self.wp / normalization.frequency
        vt = self.vt / normalization.velocity
        vd = self.vd / normalization.velocity
        p = 1.0 / (k * vt * SQRT_2)
        q = -((wp * p) ** 2)
        return _PreparedUnmagnetizedKineticES(
            k_vd=k * vd,
            p=p,
            q=q,
            sign_k=1.0 if k > 0.0 else -1.0,
        )


@dataclass(frozen=True)
class _PreparedUnmagnetizedKineticEM(PreparedTensor):
    k: float
    vd: float
    p: float
    v1: float
    sign_k: float
    wp2: float
    ct: float
    st: float

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            w = z - self.k * self.vd
            xi = w * self.p
            z1 = plasma_z(xi, self.sign_k)
            z2 = plasma_zp(xi, self.sign_k)
            xi_v1 = xi + self.v1

            a = -(xi_v1**2) * z2
            b = xi * z1

            st2 = self.st**2
            ct2 = self.ct**2
            sct = self.st * self.ct
            xx = a * st2 + b * ct2
            yy = b
            zz = a * ct2 + b * st2
            xz = (a - b) * sct
            tensor = make_tensor(
                xx,
                0.0,
                xz,
                0.0,
                yy,
                0.0,
                xz,
                0.0,
                zz,
            )
        return tensor * self.wp2


@dataclass(frozen=True)
class UnmagnetizedKineticEM(Species):
    """Unmagnetized kinetic electromagnetic susceptibility.

    The drift is taken parallel to the wave vector, matching the original
    ``pdpy`` model. For a warm drifting Maxwellian the tensor is evaluated in
    the frame with the wave vector along x and then rotated into the x-z frame
    of the solver.

    Parameters
    ----------
    wp, vt, vd:
        Plasma frequency, thermal velocity, and drift velocity along the wave
        vector.
    """

    wp: float
    vt: float
    vd: float = 0.0

    response_kind = "tensor"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        require_positive(self.vt, "vt")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedTensor:
        k = require_nonzero(wave.k_scalar, "wave.k")
        k_abs = wave.k_magnitude
        wp = self.wp / normalization.frequency
        vt = self.vt / normalization.velocity
        vd = self.vd / normalization.velocity
        p = 1.0 / (k * vt * SQRT_2)
        ct = wave.k_parallel / k_abs
        st = wave.k_perp / k_abs
        return _PreparedUnmagnetizedKineticEM(
            k=k,
            vd=vd,
            p=p,
            v1=vd / (SQRT_2 * vt),
            sign_k=1.0 if k > 0.0 else -1.0,
            wp2=wp**2,
            ct=ct,
            st=st,
        )
