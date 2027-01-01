"""Susceptibilities for strictly parallel-propagating electromagnetic waves."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..normalization import Normalization
from ..special import SQRT_2, plasma_z
from ..susceptibility import PreparedScalar, Species, as_complex_array
from ..wave import NormalizedWave
from ._util import require_nonnegative, require_nonzero, require_positive


def _parallel_k(wave: NormalizedWave) -> float:
    k = require_nonzero(wave.k_parallel, "wave.k_parallel")
    scale = max(abs(k), abs(wave.k_perp), 1.0e-300)
    if abs(wave.k_perp) > 1.0e-12 * scale:
        raise ValueError(
            "parallel propagation models require k_perp == 0 "
            "(theta_deg must be a multiple of 180)"
        )
    return k


@dataclass(frozen=True)
class _PreparedParallelColdEM(PreparedScalar):
    k: float
    wp2: float
    wc: float
    vd: float

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            wd = z - self.k * self.vd
            return -(self.wp2) * wd / (wd + self.wc)


@dataclass(frozen=True)
class ParallelColdEM(Species):
    """Cold electromagnetic susceptibility for parallel propagation.

    Represents the R-mode response; changing the sign of ``wc`` or of the
    frequency selects the opposite circular polarization.
    """

    wp: float
    wc: float
    vd: float = 0.0

    response_kind = "scalar"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        if not math.isfinite(self.wc):
            raise ValueError("wc must be finite")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedScalar:
        k = _parallel_k(wave)
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vd = self.vd / normalization.velocity
        return _PreparedParallelColdEM(k=k, wp2=wp**2, wc=wc, vd=vd)


@dataclass(frozen=True)
class _PreparedParallelKineticEM(PreparedScalar):
    k: float
    kk: float
    wp2: float
    wc: float
    vd: float
    sign_k: float

    def evaluate(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            wd = z - self.k * self.vd
            x = wd / self.kk
            y = (wd + self.wc) / self.kk
            return self.wp2 * x * plasma_z(y, self.sign_k)


@dataclass(frozen=True)
class ParallelKineticEM(Species):
    """Kinetic electromagnetic susceptibility for parallel propagation."""

    wp: float
    wc: float
    vt: float
    vd: float = 0.0

    response_kind = "scalar"

    def __post_init__(self) -> None:
        require_nonnegative(self.wp, "wp")
        if not math.isfinite(self.wc):
            raise ValueError("wc must be finite")
        require_positive(self.vt, "vt")
        if not math.isfinite(self.vd):
            raise ValueError("vd must be finite")

    def prepare(
        self, wave: NormalizedWave, normalization: Normalization
    ) -> PreparedScalar:
        k = _parallel_k(wave)
        wp = self.wp / normalization.frequency
        wc = self.wc / normalization.frequency
        vt = self.vt / normalization.velocity
        vd = self.vd / normalization.velocity
        return _PreparedParallelKineticEM(
            k=k,
            kk=SQRT_2 * k * vt,
            wp2=wp**2,
            wc=wc,
            vd=vd,
            sign_k=1.0 if k > 0.0 else -1.0,
        )
