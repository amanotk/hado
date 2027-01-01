"""HADO: plasma dispersion relation solver in Python."""

from .branch import Branch, Seed
from .models import (
    MagnetizedAnisotropicKineticEM,
    MagnetizedColdEM,
    MagnetizedKineticEM,
    MagnetizedRingKineticEM,
    ParallelColdEM,
    ParallelKineticEM,
    UnmagnetizedKineticEM,
    UnmagnetizedKineticES,
)
from .normalization import Normalization
from .roots import RootOptions, RootResult
from .solver import (
    DispersionSolver,
    ElectromagneticSolver,
    ElectrostaticSolver,
    ParallelElectromagneticSolver,
    determinant_3x3,
    polarization_from_electric_field,
)
from .special import plasma_z, plasma_zp, scaled_iv, scaled_ivp
from .susceptibility import (
    PreparedScalar,
    PreparedSusceptibility,
    PreparedTensor,
    Species,
)
from .two_fluid import TwoFluidDispersion, get_coeff
from .wave import NormalizedWave, Wave

__version__ = "0.1.0"

__all__ = [
    "Branch",
    "DispersionSolver",
    "ElectromagneticSolver",
    "ElectrostaticSolver",
    "MagnetizedAnisotropicKineticEM",
    "MagnetizedColdEM",
    "MagnetizedKineticEM",
    "MagnetizedRingKineticEM",
    "Normalization",
    "NormalizedWave",
    "ParallelColdEM",
    "ParallelElectromagneticSolver",
    "ParallelKineticEM",
    "PreparedScalar",
    "PreparedSusceptibility",
    "PreparedTensor",
    "RootOptions",
    "RootResult",
    "Seed",
    "Species",
    "TwoFluidDispersion",
    "UnmagnetizedKineticEM",
    "UnmagnetizedKineticES",
    "Wave",
    "determinant_3x3",
    "get_coeff",
    "plasma_z",
    "plasma_zp",
    "polarization_from_electric_field",
    "scaled_iv",
    "scaled_ivp",
]
