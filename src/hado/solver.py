"""Dispersion equations, root finding, and branch tracing."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import replace

import numpy as np

from .branch import Branch, Seed, trace_branch
from .normalization import Normalization
from .roots import RootOptions, RootResult, find_root_with_options
from .susceptibility import (
    PreparedSusceptibility,
    Species,
    as_complex_array,
)
from .wave import Wave


def determinant_3x3(matrix: np.ndarray) -> np.ndarray:
    """Determinant of a batch of 3x3 matrices stored in the last two axes."""

    if matrix.ndim == 2:
        return (
            matrix[0, 0] * (matrix[1, 1] * matrix[2, 2] - matrix[1, 2] * matrix[2, 1])
            - matrix[0, 1] * (matrix[1, 0] * matrix[2, 2] - matrix[1, 2] * matrix[2, 0])
            + matrix[0, 2] * (matrix[1, 0] * matrix[2, 1] - matrix[1, 1] * matrix[2, 0])
        )
    return (
        matrix[..., 0, 0]
        * (
            matrix[..., 1, 1] * matrix[..., 2, 2]
            - matrix[..., 1, 2] * matrix[..., 2, 1]
        )
        - matrix[..., 0, 1]
        * (
            matrix[..., 1, 0] * matrix[..., 2, 2]
            - matrix[..., 1, 2] * matrix[..., 2, 0]
        )
        + matrix[..., 0, 2]
        * (
            matrix[..., 1, 0] * matrix[..., 2, 1]
            - matrix[..., 1, 1] * matrix[..., 2, 0]
        )
    )


def _electric_field_from_tensor(matrix: np.ndarray) -> np.ndarray:
    """Return the normalized null electric-field eigenvector of a tensor."""

    array = np.asarray(matrix, dtype=np.complex128)
    if array.shape[-2:] != (3, 3):
        raise ValueError("dispersion tensor must have trailing shape (3, 3)")
    _, _, vh = np.linalg.svd(array)
    vectors = vh[..., -1, :].conj()
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("dispersion tensor has no finite electric-field eigenvector")
    vectors = vectors / norms
    # Fix the arbitrary complex phase by making the largest component real positive.
    index = np.argmax(np.abs(vectors), axis=-1)
    dominant = np.take_along_axis(vectors, np.asarray(index)[..., np.newaxis], axis=-1)
    phase = dominant[..., 0] / np.abs(dominant[..., 0])
    vectors = vectors * np.conj(phase)[..., np.newaxis]
    return vectors


def polarization_from_electric_field(electric_field, omega) -> complex | np.ndarray:
    """Compute the Gary/Stix electric-field polarization index.

    The polarization index is

    .. math::

        P = -i \\frac{E_y}{E_x} \\frac{\\operatorname{Re}\\omega}
        {|\\operatorname{Re}\\omega|}.

    Positive real parts correspond to right-hand polarization (the sense of
    electron gyration) and negative real parts to left-hand polarization (the
    sense of ion gyration). Circularly polarized waves have ``P = ±1`` and
    linearly polarized waves have ``Re(P) = 0``. The sign factor uses ``+1``
    when ``Re(omega) == 0``.

    Parameters
    ----------
    electric_field:
        Complex electric-field vector with last axis length three. Leading
        axes may describe a batch of frequencies.
    omega:
        Frequency or array of frequencies matching the leading axes of
        ``electric_field``.
    """

    field = np.asarray(electric_field, dtype=np.complex128)
    if field.shape[-1] != 3:
        raise ValueError("electric_field must have last axis length three")
    z = np.asarray(omega, dtype=np.complex128)
    sign = np.where(np.real(z) < 0.0, -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = -1j * field[..., 1] / field[..., 0] * sign
    norms = np.linalg.norm(field, axis=-1)
    invalid = np.abs(field[..., 0]) <= 1.0e-12 * np.maximum(norms, 1.0e-300)
    result = np.where(invalid, complex(np.nan, np.nan), result)
    if np.ndim(result) == 0:
        return complex(result)
    return result


class PreparedEquation(ABC):
    """A dispersion equation prepared for a fixed wave vector."""

    @abstractmethod
    def residual(self, omega) -> np.ndarray:
        """Return the scalar dispersion function whose zeros are roots."""

    def dispersion_tensor(self, omega) -> np.ndarray:
        raise NotImplementedError(
            "this dispersion equation does not define a 3x3 dispersion tensor"
        )

    def electric_field(self, omega) -> np.ndarray:
        raise NotImplementedError(
            "this dispersion equation does not define an electric-field eigenvector"
        )


class _PreparedElectrostatic(PreparedEquation):
    def __init__(
        self,
        response_kind: str,
        prepared_species: tuple[PreparedSusceptibility, ...],
        k_hat: np.ndarray | None,
    ) -> None:
        self.response_kind = response_kind
        self.prepared_species = prepared_species
        self.k_hat = k_hat

    def residual(self, omega) -> np.ndarray:
        if self.response_kind == "scalar" and np.ndim(omega) == 0:
            z = complex(omega)
            z2 = z * z
            total = self.prepared_species[0].evaluate(z)
            for species in self.prepared_species[1:]:
                total = total + species.evaluate(z)
            return z2 + total

        z = as_complex_array(omega)
        z2 = z * z
        values = [species.evaluate(z) for species in self.prepared_species]
        total = values[0]
        for value in values[1:]:
            total = total + value
        if self.response_kind == "scalar":
            return z2 + total
        # Tensor electrostatic condition: k_hat . (z^2 I + sum S_s) . k_hat
        total = total + z2[..., np.newaxis, np.newaxis] * np.eye(3)
        assert self.k_hat is not None
        return np.einsum("i,...ij,j->...", self.k_hat, total, self.k_hat)


class _PreparedElectromagnetic(PreparedEquation):
    def __init__(
        self,
        prepared_species: tuple[PreparedSusceptibility, ...],
        k_para: float,
        k_perp: float,
        c_normalized: float,
    ) -> None:
        self.prepared_species = prepared_species
        self.k_para = k_para
        self.k_perp = k_perp
        self.c_normalized = c_normalized
        c2 = c_normalized**2
        self._c2_kz2 = c2 * k_para * k_para
        self._c2_kx2 = c2 * k_perp * k_perp
        self._c2_kxkz = c2 * k_perp * k_para
        self._c2_q2 = self._c2_kx2 + self._c2_kz2
        self._inv_c6 = 1.0 / (c2 * c2 * c2)

    def dispersion_tensor(self, omega) -> np.ndarray:
        z = as_complex_array(omega)
        z2 = z * z
        prepared = self.prepared_species
        total = prepared[0].evaluate(z)
        for species in prepared[1:]:
            total = total + species.evaluate(z)
        tensor = total.copy()
        tensor[..., 0, 0] += z2 - self._c2_kz2
        tensor[..., 0, 2] += self._c2_kxkz
        tensor[..., 1, 1] += z2 - self._c2_q2
        tensor[..., 2, 0] += self._c2_kxkz
        tensor[..., 2, 2] += z2 - self._c2_kx2
        return tensor

    def residual(self, omega) -> np.ndarray:
        tensor = self.dispersion_tensor(omega)
        determinant = determinant_3x3(tensor)
        return determinant * self._inv_c6

    def electric_field(self, omega) -> np.ndarray:
        return _electric_field_from_tensor(self.dispersion_tensor(omega))


class _PreparedParallel(PreparedEquation):
    def __init__(
        self,
        prepared_species: tuple[PreparedSusceptibility, ...],
        k_para: float,
        c_normalized: float,
    ) -> None:
        self.prepared_species = prepared_species
        self.k_para = k_para
        self.c_normalized = c_normalized

    def residual(self, omega) -> np.ndarray:
        if np.ndim(omega) == 0:
            z = complex(omega)
            z2 = z * z
            total = self.prepared_species[0].evaluate(z)
            for species in self.prepared_species[1:]:
                total = total + species.evaluate(z)
            c2 = self.c_normalized**2
            return (z2 - (self.k_para * self.c_normalized) ** 2 + total) / c2

        z = as_complex_array(omega)
        z2 = z * z
        values = [species.evaluate(z) for species in self.prepared_species]
        total = values[0]
        for value in values[1:]:
            total = total + value
        c2 = self.c_normalized**2
        value = z2 - (self.k_para * self.c_normalized) ** 2 + total
        return value / c2


class DispersionSolver(ABC):
    """Base class for linear plasma dispersion solvers.

    Parameters
    ----------
    species:
        Sequence of susceptibility models. A solver requires all species to
        have the same response kind (all scalar or all tensor).
    names:
        Optional names used in reports and future diagnostics.
    normalization:
        Unit normalization. Species parameters and the solver speed of light
        are interpreted in the same physical units.
    c:
        Speed of light in the chosen units. The default ``1`` is appropriate
        for already dimensionless calculations.
    root_options:
        Default root-finder settings.
    seed_residual_tol:
        Maximum residual accepted by ``search_seeds``.
    duplicate_tol:
        Relative tolerance for merging duplicate seeds. Set to zero to keep
        all converged roots returned by deflation.
    """

    def __init__(
        self,
        species: Sequence[Species],
        names: Sequence[str] | None = None,
        *,
        normalization: Normalization | None = None,
        c: float = 1.0,
        root_options: RootOptions | None = None,
        seed_residual_tol: float = 1.0e-6,
        duplicate_tol: float = 1.0e-6,
    ) -> None:
        species_tuple = tuple(species)
        if not species_tuple:
            raise ValueError("at least one species is required")
        for item in species_tuple:
            if not isinstance(item, Species):
                raise TypeError("species must contain Species instances")
        kinds = {item.response_kind for item in species_tuple}
        if len(kinds) != 1:
            raise ValueError("a solver cannot mix scalar and tensor susceptibilities")
        self.species = species_tuple
        self.response_kind = kinds.pop()

        if names is None:
            self.names = tuple(
                f"species_{index}" for index in range(len(species_tuple))
            )
        else:
            names_tuple = tuple(names)
            if len(names_tuple) != len(species_tuple):
                raise ValueError("names must have the same length as species")
            self.names = names_tuple

        if normalization is None:
            normalization = Normalization()
        if not isinstance(normalization, Normalization):
            raise TypeError("normalization must be a Normalization instance")
        self.normalization = normalization

        self.c = float(c)
        if not math.isfinite(self.c) or self.c <= 0.0:
            raise ValueError("c must be finite and positive")
        if not math.isfinite(seed_residual_tol) or seed_residual_tol <= 0.0:
            raise ValueError("seed_residual_tol must be finite and positive")
        if not math.isfinite(duplicate_tol) or duplicate_tol < 0.0:
            raise ValueError("duplicate_tol must be finite and non-negative")
        self.seed_residual_tol = float(seed_residual_tol)
        self.duplicate_tol = float(duplicate_tol)

        if root_options is None:
            root_options = RootOptions()
        if not isinstance(root_options, RootOptions):
            raise TypeError("root_options must be a RootOptions instance")
        self.root_options = root_options

    @property
    def c_normalized(self) -> float:
        return self.c / self.normalization.velocity

    @abstractmethod
    def prepare(self, wave: Wave) -> PreparedEquation:
        """Prepare the dispersion equation for a fixed wave vector."""

    def _normalized_wave(self, wave: Wave):
        if not isinstance(wave, Wave):
            raise TypeError("wave must be a Wave instance")
        return wave.normalized(self.normalization)

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def dispersion(self, wave: Wave, omega) -> np.ndarray:
        """Evaluate the scalar dispersion function at ``wave`` and ``omega``."""

        return self.prepare(wave).residual(omega)

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def dispersion_tensor(self, wave: Wave, omega) -> np.ndarray:
        """Evaluate the 3x3 dispersion tensor where supported."""

        return self.prepare(wave).dispersion_tensor(omega)

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def electric_field(self, wave: Wave, omega) -> np.ndarray:
        """Return the normalized electric-field eigenvector of a mode."""

        return self.prepare(wave).electric_field(omega)

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def polarization(self, wave: Wave, omega) -> complex | np.ndarray:
        """Return the Gary/Stix electric-field polarization index.

        The definition is ``P = -i (E_y / E_x) sign(Re omega)``. Positive
        ``Re(P)`` denotes right-hand polarization (electron gyration sense)
        and negative ``Re(P)`` denotes left-hand polarization (ion sense).
        Circular polarization has ``P = ±1``; linear polarization has
        ``Re(P) = 0``. The complex value is returned for elliptical
        polarization.
        """

        field = self.electric_field(wave, omega)
        return polarization_from_electric_field(field, omega)

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def branch_polarization(self, branch: Branch) -> np.ndarray:
        """Compute the polarization index at every converged branch point."""

        if not isinstance(branch, Branch):
            raise TypeError("branch must be a Branch instance")
        result = np.full(len(branch), complex(np.nan, np.nan), dtype=np.complex128)
        for index in range(len(branch)):
            if not bool(branch.converged[index]):
                continue
            result[index] = self.polarization(
                branch.wave_at(index),
                complex(branch.omega[index]),
            )
        return result

    @staticmethod
    def _scalar_value(value) -> complex:
        if isinstance(value, (complex, np.complexfloating)):
            return complex(value)
        array = np.asarray(value)
        if array.ndim == 0:
            return complex(array)
        if array.size != 1:
            raise ValueError("root finding requires a scalar dispersion function value")
        return complex(array.reshape(-1)[0])

    def _deflated_function(
        self,
        equation: PreparedEquation,
        known: tuple[complex, ...],
    ):
        if not known:
            residual = equation.residual
            scalar_value = self._scalar_value

            def base_function(z: complex) -> complex:
                return scalar_value(residual(z))

            return base_function

        known_array = np.asarray(known, dtype=np.complex128)
        known_abs = np.abs(known_array)

        def deflated(z: complex) -> complex:
            base = self._scalar_value(equation.residual(z))
            scale = np.prod(abs(z) + known_abs)
            if scale == 0.0:
                return complex(np.inf, 0.0)
            factor = np.prod(z - known_array) / scale
            if abs(factor) == 0.0:
                return complex(np.inf, 0.0)
            return base / factor

        return deflated

    @np.errstate(divide="ignore", invalid="ignore", over="ignore")
    def find_root(
        self,
        wave: Wave,
        guess: complex,
        guess2: complex | None = None,
        *,
        known_roots: Iterable[complex] = (),
        options: RootOptions | None = None,
    ) -> RootResult:
        """Find one complex root of the dispersion function near ``guess``.

        Guesses, known roots, and the returned frequency are all expressed in
        the solver's normalized frequency unit.
        """

        if not isinstance(wave, Wave):
            raise TypeError("wave must be a Wave instance")
        if options is None:
            options = self.root_options
        if not isinstance(options, RootOptions):
            raise TypeError("options must be a RootOptions instance")

        equation = self.prepare(wave)
        z1 = complex(guess)
        if guess2 is None:
            z2 = z1 * 1.01 if abs(z1) > 1.0e-15 else z1 + 1.0e-3
        else:
            z2 = complex(guess2)
        if abs(z1 - z2) <= 1.0e-14 * max(abs(z2), 1.0e-300):
            if z2 != 0.0:
                z1 = z2 * 0.999
            else:
                z2 = 1.0e-3

        known = tuple(complex(root) for root in known_roots)
        func = self._deflated_function(equation, known)
        result = find_root_with_options(func, z1, z2, options)

        if not known:
            converged = result.converged and math.isfinite(result.residual)
            if converged == result.converged:
                return result
            message = result.message
            if result.converged and not converged:
                message = "root residual is not finite"
            return replace(
                result,
                converged=converged,
                message=message,
            )

        try:
            base_residual = abs(self._scalar_value(equation.residual(result.omega)))
        except (ArithmeticError, ValueError, FloatingPointError):
            base_residual = math.inf
        converged = result.converged and math.isfinite(base_residual)
        message = result.message
        if result.converged and not converged:
            message = "root converged for deflated function but residual is not finite"
        return replace(
            result,
            residual=base_residual,
            converged=converged,
            message=message,
        )

    def search_seeds(
        self,
        wave: Wave,
        real_guesses,
        imag_guesses,
        *,
        residual_tol: float | None = None,
        max_seeds: int | None = None,
        options: RootOptions | None = None,
    ) -> list[Seed]:
        """Search for multiple distinct roots from a grid of initial guesses.

        Roots already found are removed from the dispersion function by
        deflation, so later guesses can converge to other roots at the same
        wave vector.
        """

        if not isinstance(wave, Wave):
            raise TypeError("wave must be a Wave instance")
        if residual_tol is None:
            residual_tol = self.seed_residual_tol
        if not math.isfinite(residual_tol) or residual_tol <= 0.0:
            raise ValueError("residual_tol must be finite and positive")
        if max_seeds is not None:
            if isinstance(max_seeds, bool) or not isinstance(max_seeds, int):
                raise TypeError("max_seeds must be an integer or None")
            if max_seeds < 1:
                raise ValueError("max_seeds must be at least 1")

        real_values = np.atleast_1d(np.asarray(real_guesses, dtype=np.float64))
        imag_values = np.atleast_1d(np.asarray(imag_guesses, dtype=np.float64))
        if real_values.ndim != 1 or imag_values.ndim != 1:
            raise ValueError("guess arrays must be one-dimensional")
        if not (np.all(np.isfinite(real_values)) and np.all(np.isfinite(imag_values))):
            raise ValueError("guess values must be finite")

        seeds: list[Seed] = []
        known: list[complex] = []
        for real_part in real_values:
            for imag_part in imag_values:
                guess = complex(real_part, imag_part)
                result = self.find_root(
                    wave,
                    guess,
                    options=options,
                    known_roots=known,
                )
                if (
                    not result.converged
                    or not math.isfinite(result.residual)
                    or result.residual > residual_tol
                ):
                    continue
                is_duplicate = False
                for existing in seeds:
                    scale = max(1.0, abs(result.omega), abs(existing.omega))
                    if abs(result.omega - existing.omega) <= (
                        self.duplicate_tol * scale
                    ):
                        is_duplicate = True
                        break
                if is_duplicate:
                    continue
                seeds.append(
                    Seed(
                        omega=result.omega,
                        wave=wave,
                        residual=result.residual,
                        iterations=result.iterations,
                    )
                )
                known.append(result.omega)
                if max_seeds is not None and len(seeds) >= max_seeds:
                    return seeds
        return seeds

    def trace(
        self,
        seed: Seed,
        parameter: str,
        values,
        *,
        options: RootOptions | None = None,
    ) -> Branch:
        """Trace a branch along ``k`` or ``theta_deg`` from a seed root."""

        if not isinstance(seed, Seed):
            raise TypeError("seed must be a Seed instance")
        return trace_branch(
            self,
            seed,
            parameter,
            values,
            options=options,
        )


class ElectrostaticSolver(DispersionSolver):
    """General electrostatic dispersion solver.

    For scalar species the dispersion function is ``z**2 + sum S_s(z)``.
    For tensor species it is ``k_hat . (z**2 I + sum S_s(z)) . k_hat``.
    """

    def prepare(self, wave: Wave) -> PreparedEquation:
        normalized_wave = self._normalized_wave(wave)
        prepared = tuple(
            species.prepare(normalized_wave, self.normalization)
            for species in self.species
        )
        k_hat = normalized_wave.k_hat if self.response_kind == "tensor" else None
        return _PreparedElectrostatic(
            self.response_kind,
            prepared,
            k_hat,
        )


class ElectromagneticSolver(DispersionSolver):
    """General electromagnetic dispersion solver using the 3x3 determinant."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.response_kind != "tensor":
            raise ValueError("ElectromagneticSolver requires tensor susceptibilities")

    def prepare(self, wave: Wave) -> PreparedEquation:
        normalized_wave = self._normalized_wave(wave)
        prepared = tuple(
            species.prepare(normalized_wave, self.normalization)
            for species in self.species
        )
        return _PreparedElectromagnetic(
            prepared_species=prepared,
            k_para=normalized_wave.k_para,
            k_perp=normalized_wave.k_perp,
            c_normalized=self.c_normalized,
        )


class ParallelElectromagneticSolver(DispersionSolver):
    """Dispersion solver for strictly parallel-propagating EM waves."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.response_kind != "scalar":
            raise ValueError(
                "ParallelElectromagneticSolver requires scalar susceptibilities"
            )

    def prepare(self, wave: Wave) -> PreparedEquation:
        normalized_wave = self._normalized_wave(wave)
        if normalized_wave.k_para == 0.0:
            raise ValueError("parallel propagation requires nonzero k_para")
        scale = max(
            abs(normalized_wave.k_para),
            abs(normalized_wave.k_perp),
            1.0e-300,
        )
        if abs(normalized_wave.k_perp) > 1.0e-12 * scale:
            raise ValueError(
                "parallel propagation requires k_perp == 0 "
                "(theta_deg must be a multiple of 180)"
            )
        prepared = tuple(
            species.prepare(normalized_wave, self.normalization)
            for species in self.species
        )
        return _PreparedParallel(
            prepared_species=prepared,
            k_para=normalized_wave.k_para,
            c_normalized=self.c_normalized,
        )
