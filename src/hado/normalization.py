"""Unit normalization for plasma dispersion calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Normalization:
    """Reference frequency and velocity used to make equations dimensionless.

    Parameters
    ----------
    frequency:
        Reference frequency. All frequencies are divided by this value.
    velocity:
        Reference velocity. All velocities are divided by this value and
        wavenumbers are multiplied by ``velocity / frequency``.

    Notes
    -----
    Species parameters are supplied in physical units. A solver converts them
    to dimensionless values internally using this object. Root frequencies
    returned by solvers are in the normalized frequency unit, so multiply by
    ``frequency`` to recover the physical frequency. The default normalization
    ``(1, 1)`` therefore treats all numerical inputs and outputs as already
    being in consistent dimensionless units.
    """

    frequency: float = 1.0
    velocity: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.frequency) or self.frequency <= 0.0:
            raise ValueError("frequency must be finite and positive")
        if not math.isfinite(self.velocity) or self.velocity <= 0.0:
            raise ValueError("velocity must be finite and positive")

    @property
    def length(self) -> float:
        """Reference length ``velocity / frequency``."""

        return self.velocity / self.frequency
