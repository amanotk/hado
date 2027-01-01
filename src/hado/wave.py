"""Wave-vector description."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .normalization import Normalization


@dataclass(frozen=True)
class Wave:
    """Wave vector specified by a signed wavenumber and propagation angle.

    Parameters
    ----------
    k:
        Signed wavenumber in physical units. The sign selects the propagation
        direction when the medium is not symmetric under ``k -> -k``.
    theta_deg:
        Angle between the wave vector and the background magnetic field in
        degrees. The wave vector is placed in the x-z plane:
        ``k = (k_perp, 0, k_para)``.
    """

    k: float
    theta_deg: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.k):
            raise ValueError("k must be finite")
        if not math.isfinite(self.theta_deg):
            raise ValueError("theta_deg must be finite")

    def normalized(self, normalization: Normalization) -> NormalizedWave:
        """Return dimensionless wave-vector components for a normalization."""

        q = self.k * normalization.length
        theta = math.radians(self.theta_deg)
        return NormalizedWave(
            k_para=q * math.cos(theta),
            k_perp=q * math.sin(theta),
            k=q,
        )


@dataclass(frozen=True)
class NormalizedWave:
    """Dimensionless wave-vector components used by species models.

    Attributes
    ----------
    k_para:
        Wave-vector component parallel to the background magnetic field.
    k_perp:
        Wave-vector component perpendicular to the background magnetic field.
    k:
        Signed wavenumber magnitude before projection, expected to satisfy
        ``k**2 == k_para**2 + k_perp**2``.
    """

    k_para: float
    k_perp: float
    k: float

    @property
    def k_mag(self) -> float:
        """Non-negative magnitude of the wave vector."""

        return math.hypot(self.k_para, self.k_perp)

    @property
    def k_hat(self) -> np.ndarray:
        """Unit wave vector in the x-z plane, with y = 0."""

        k_mag = self.k_mag
        if k_mag == 0.0:
            raise ValueError("wave vector is zero")
        return np.array(
            [self.k_perp / k_mag, 0.0, self.k_para / k_mag],
            dtype=np.float64,
        )

    @property
    def k_vector(self) -> np.ndarray:
        """Dimensionless wave vector in the x-z plane."""

        return np.array([self.k_perp, 0.0, self.k_para], dtype=np.float64)
