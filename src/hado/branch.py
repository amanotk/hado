"""Root seeds and traced dispersion branches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .roots import RootOptions, RootResult
from .wave import Wave


@dataclass(frozen=True)
class Seed:
    """A converged root at a fixed wave vector."""

    omega: complex
    wave: Wave
    residual: float
    iterations: int = 0


@dataclass
class Branch:
    """A dispersion branch traced as a function of one wave parameter."""

    parameter: str
    values: np.ndarray
    omega: np.ndarray
    residual: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray
    seed: Seed

    def __len__(self) -> int:
        return len(self.values)

    def wave_at(self, index: int) -> Wave:
        """Return the wave vector corresponding to ``values[index]``."""

        return _wave_with_parameter(
            self.seed.wave,
            self.parameter,
            float(self.values[index]),
        )

    @property
    def omega_real(self) -> np.ndarray:
        return self.omega.real

    @property
    def omega_imag(self) -> np.ndarray:
        return self.omega.imag

    def to_dict(self) -> dict[str, np.ndarray]:
        return {
            "values": self.values.copy(),
            "omega": self.omega.copy(),
            "omega_real": self.omega_real.copy(),
            "omega_imag": self.omega_imag.copy(),
            "residual": self.residual.copy(),
            "iterations": self.iterations.copy(),
            "converged": self.converged.copy(),
        }

    def write_ascii(
        self,
        filename: str | Path,
        title: str = "",
        comment: str = "#",
    ) -> None:
        """Write the branch as a plain-text table."""

        values = np.asarray(self.values, dtype=float)
        with open(filename, "w", encoding="utf-8") as handle:
            if title:
                handle.write(f"{comment} {title}\n")
            handle.write(f"{comment} parameter : {self.parameter}\n")
            handle.write(
                f"{comment} seed wave  : k = {self.seed.wave.k:.15e}, "
                f"theta_deg = {self.seed.wave.theta_deg:.15e}\n"
            )
            handle.write(
                f"{comment} seed omega : {self.seed.omega.real:.15e} "
                f"{self.seed.omega.imag:+.15e}j\n"
            )
            handle.write(
                f"{comment} {'value':>23s} {'real(omega)':>23s} "
                f"{'imag(omega)':>23s} {'residual':>23s} converged\n"
            )
            for index in range(len(self)):
                handle.write(
                    f"{values[index]:23.15e} "
                    f"{self.omega[index].real:23.15e} "
                    f"{self.omega[index].imag:23.15e} "
                    f"{self.residual[index]:23.15e} "
                    f"{bool(self.converged[index])}\n"
                )


def _wave_with_parameter(seed_wave: Wave, parameter: str, value: float) -> Wave:
    if parameter == "k":
        return Wave(k=float(value), theta_deg=seed_wave.theta_deg)
    if parameter == "theta_deg":
        return Wave(k=seed_wave.k, theta_deg=float(value))
    raise ValueError("parameter must be 'k' or 'theta_deg'")


def _attempt_root(
    solver: Any,
    wave: Wave,
    guess_1: complex,
    guess_2: complex,
    options: RootOptions | None,
) -> RootResult | None:
    try:
        return solver.find_root(
            wave,
            guess_1,
            guess_2,
            options=options,
        )
    except (ValueError, ArithmeticError, FloatingPointError):
        return None


def _store_result(branch: Branch, index: int, result: RootResult) -> None:
    branch.omega[index] = result.omega
    branch.residual[index] = result.residual
    branch.iterations[index] = result.iterations
    branch.converged[index] = result.converged


def trace_branch(
    solver: Any,
    seed: Seed,
    parameter: str,
    values,
    options: RootOptions | None = None,
) -> Branch:
    """Trace a branch from ``seed`` over a monotonic one-dimensional grid."""

    if parameter not in {"k", "theta_deg"}:
        if parameter == "theta":
            raise ValueError(
                "use parameter='theta_deg' (angles are specified in degrees)"
            )
        raise ValueError("parameter must be 'k' or 'theta_deg'")

    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError("values must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(grid)):
        raise ValueError("values must be finite")

    flip_back = False
    if grid.size > 1:
        differences = np.diff(grid)
        if np.all(differences > 0.0):
            pass
        elif np.all(differences < 0.0):
            grid = grid[::-1].copy()
            flip_back = True
        else:
            raise ValueError("values must be strictly monotonic")

    count = grid.size
    omega = np.empty(count, dtype=np.complex128)
    omega[:] = complex(np.nan, np.nan)
    residual = np.full(count, np.nan, dtype=np.float64)
    iterations = np.zeros(count, dtype=np.int64)
    converged = np.zeros(count, dtype=bool)
    branch = Branch(
        parameter=parameter,
        values=grid.copy(),
        omega=omega,
        residual=residual,
        iterations=iterations,
        converged=converged,
        seed=seed,
    )

    seed_value = seed.wave.k if parameter == "k" else seed.wave.theta_deg
    seed_omega = complex(seed.omega)
    if seed_omega != 0.0:
        seed_guess_pair = (seed_omega, seed_omega * 1.001)
    else:
        seed_guess_pair = (seed_omega, 1.0e-3)

    i0 = int(np.argmin(np.abs(grid - seed_value)))
    wave_i0 = _wave_with_parameter(seed.wave, parameter, grid[i0])
    result_i0 = _attempt_root(solver, wave_i0, *seed_guess_pair, options)
    if result_i0 is None:
        result_i0 = _attempt_root(
            solver,
            wave_i0,
            seed_omega * 0.999,
            seed_omega * 1.001,
            options,
        )
    if result_i0 is None:
        return branch
    _store_result(branch, i0, result_i0)
    if not result_i0.converged:
        return branch

    def march(indices: range) -> None:
        history: list[tuple[float, complex]] = [
            (float(grid[i0]), complex(result_i0.omega)),
        ]
        if abs(float(grid[i0]) - float(seed_value)) > 1.0e-12 * max(
            1.0, abs(float(seed_value)), abs(float(grid[i0]))
        ):
            history.insert(0, (float(seed_value), seed_omega))
        for index in indices:
            value = float(grid[index])
            last_value, last_omega = history[-1]
            previous_pair = None
            if len(history) >= 2:
                prev_value, prev_omega = history[-2]
                parameter_scale = max(1.0, abs(last_value), abs(prev_value))
                if abs(last_value - prev_value) > 1.0e-12 * parameter_scale:
                    z_pred = last_omega + (last_omega - prev_omega) * (
                        (value - last_value) / (last_value - prev_value)
                    )
                    previous_pair = (z_pred, last_omega)
            if previous_pair is not None:
                result = _attempt_root(
                    solver,
                    _wave_with_parameter(seed.wave, parameter, value),
                    previous_pair[0],
                    previous_pair[1],
                    options,
                )
            else:
                result = None

            if result is None or not result.converged:
                fallback_1 = last_omega
                fallback_2 = (
                    last_omega * 1.001 if last_omega != 0.0 else last_omega + 1.0e-3
                )
                fallback = _attempt_root(
                    solver,
                    _wave_with_parameter(seed.wave, parameter, value),
                    fallback_1,
                    fallback_2,
                    options,
                )
                if fallback is not None and (
                    result is None
                    or fallback.converged
                    or fallback.residual < result.residual
                ):
                    result = fallback

            if result is None:
                break
            _store_result(branch, index, result)
            if not result.converged:
                break
            history.append((value, complex(result.omega)))

    march(range(i0 - 1, -1, -1))
    march(range(i0 + 1, count, 1))

    if flip_back:
        branch.values = branch.values[::-1].copy()
        branch.omega = branch.omega[::-1].copy()
        branch.residual = branch.residual[::-1].copy()
        branch.iterations = branch.iterations[::-1].copy()
        branch.converged = branch.converged[::-1].copy()
    return branch
