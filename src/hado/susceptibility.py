"""Base classes and array helpers for plasma susceptibility models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal, TypeAlias

import numpy as np

from .normalization import Normalization
from .wave import NormalizedWave

ResponseKind: TypeAlias = Literal["scalar", "tensor"]


def as_complex_array(value) -> np.ndarray:
    """Convert a scalar or array-like to a complex128 NumPy array."""

    if isinstance(value, np.ndarray) and value.dtype == np.complex128:
        return value
    return np.asarray(value, dtype=np.complex128)


def make_tensor(xx, xy, xz, yx, yy, yz, zx, zy, zz) -> np.ndarray:
    """Build a tensor whose last two axes are the 3x3 matrix axes.

    Components may be scalars or arrays with a common leading shape (for
    example the shape of an array of frequencies). The returned array has
    shape ``omega.shape + (3, 3)``.
    """

    if (
        np.ndim(xx) == 0
        and np.ndim(xy) == 0
        and np.ndim(xz) == 0
        and np.ndim(yx) == 0
        and np.ndim(yy) == 0
        and np.ndim(yz) == 0
        and np.ndim(zx) == 0
        and np.ndim(zy) == 0
        and np.ndim(zz) == 0
    ):
        tensor = np.empty((3, 3), dtype=np.complex128)
        tensor[0, 0] = xx
        tensor[0, 1] = xy
        tensor[0, 2] = xz
        tensor[1, 0] = yx
        tensor[1, 1] = yy
        tensor[1, 2] = yz
        tensor[2, 0] = zx
        tensor[2, 1] = zy
        tensor[2, 2] = zz
        return tensor

    components = [
        np.asarray(component, dtype=np.complex128)
        for component in (xx, xy, xz, yx, yy, yz, zx, zy, zz)
    ]
    shape = np.broadcast_shapes(*(component.shape for component in components))
    tensor = np.empty(shape + (3, 3), dtype=np.complex128)
    index = 0
    for row in range(3):
        for col in range(3):
            tensor[..., row, col] = components[index]
            index += 1
    return tensor


class PreparedSusceptibility(ABC):
    """K-dependent susceptibility ready for repeated frequency evaluation.

    A prepared object holds normalized parameters and all wave-vector-only
    quantities (Bessel functions, harmonic arrays, quadrature weights). It is
    independent of frequency, so a root finder can call ``evaluate`` many
    times cheaply.
    """

    response_kind: ClassVar[ResponseKind]

    @abstractmethod
    def evaluate(self, omega) -> np.ndarray:
        """Return the scaled susceptibility ``chi(omega) * omega**2``."""

    def __call__(self, omega) -> np.ndarray:
        return self.evaluate(omega)


class PreparedScalar(PreparedSusceptibility):
    """Base class for prepared scalar susceptibilities."""

    response_kind: ClassVar[ResponseKind] = "scalar"


class PreparedTensor(PreparedSusceptibility):
    """Base class for prepared tensor susceptibilities."""

    response_kind: ClassVar[ResponseKind] = "tensor"


class Species(ABC):
    """Abstract plasma species susceptibility model.

    Subclasses are immutable parameter containers. Calling ``prepare`` with a
    normalized wave vector and unit normalization returns a
    :class:`PreparedSusceptibility` that evaluates the dimensionless response
    at one frequency or an array of frequencies.

    The response is the scaled susceptibility

    .. math:: S(\\omega) = \\chi(\\omega) \\omega^2

    because the dispersion equations in this package are written in terms of
    ``S`` rather than ``chi`` directly.
    """

    response_kind: ClassVar[ResponseKind]

    @abstractmethod
    def prepare(
        self,
        wave: NormalizedWave,
        normalization: Normalization,
    ) -> PreparedSusceptibility:
        """Prepare the species response for a fixed wave vector."""
