"""Complex root-finding algorithms."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal
import warnings

import numpy as np
from scipy import optimize


@dataclass(frozen=True)
class RootOptions:
    """Settings shared by all root-finding and seed-search operations.

    ``method="newton"`` uses :func:`scipy.optimize.newton`. Since the built-in
    dispersion equations do not currently provide an analytic derivative,
    SciPy uses its secant fallback in that case. ``method="secant"`` selects
    the package's own safeguarded secant implementation.
    """

    method: Literal["muller", "secant", "newton"] = "muller"
    max_iter: int = 100
    abs_tol: float = 1.0e-12
    rel_tol: float = 1.0e-12

    def __post_init__(self) -> None:
        if self.method not in {"muller", "secant", "newton"}:
            raise ValueError("method must be 'muller', 'secant', or 'newton'")
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if self.abs_tol <= 0.0 or self.rel_tol <= 0.0:
            raise ValueError("tolerances must be positive")


@dataclass(frozen=True)
class RootResult:
    """Result of a scalar complex root search."""

    omega: complex
    residual: float
    iterations: int
    converged: bool
    message: str


def _finite_complex(value: complex) -> bool:
    return math.isfinite(value.real) and math.isfinite(value.imag)


def _evaluate(func: Callable[[complex], complex], z: complex) -> complex | None:
    try:
        value = complex(func(z))
    except (ArithmeticError, FloatingPointError, ValueError, OverflowError):
        return None
    if not _finite_complex(value):
        return None
    return value


def _failure(omega: complex, residual: float, iterations: int, message: str):
    return RootResult(
        omega=complex(omega),
        residual=float(residual),
        iterations=int(iterations),
        converged=False,
        message=message,
    )


def _success(omega: complex, residual: float, iterations: int, message: str):
    return RootResult(
        omega=complex(omega),
        residual=float(residual),
        iterations=int(iterations),
        converged=True,
        message=message,
    )


def _step_is_small(z_new: complex, z_old: complex, options: RootOptions) -> bool:
    return abs(z_new - z_old) <= max(
        abs(z_new) * options.rel_tol,
        options.abs_tol,
    )


def _stagnated(
    z_new: complex,
    z_old: complex,
    residual: float,
    options: RootOptions,
) -> bool:
    """Return True for a genuinely converged stagnated iteration.

    A small iterate change alone can occur near a pole or because of an
    accidental cancellation. Requiring a modest residual as well prevents a
    false convergence from being reported as a root.
    """

    ceiling = max(options.abs_tol, 1.0e-10)
    return _step_is_small(z_new, z_old, options) and residual <= ceiling


def muller(
    func: Callable[[complex], complex],
    z0: complex,
    z1: complex,
    options: RootOptions,
) -> RootResult:
    """Find a complex root using Muller's method."""

    z0 = complex(z0)
    z1 = complex(z1)
    if z0 == z1:
        z1 = z1 + (0.01 * abs(z1) if z1 != 0.0 else 1.0e-3)
    z2 = 0.5 * (z0 + z1)

    f0 = _evaluate(func, z0)
    f1 = _evaluate(func, z1)
    f2 = _evaluate(func, z2)
    if f0 is None or f1 is None or f2 is None:
        return _failure(
            z2, math.inf, 0, "function evaluation was not finite at initial guesses"
        )

    for iteration in range(options.max_iter + 1):
        residual = abs(f2)
        if residual <= options.abs_tol:
            return _success(
                z2,
                residual,
                iteration,
                "function residual became smaller than abs_tol",
            )
        if iteration > 0 and _stagnated(z2, z1, residual, options):
            return _success(
                z2,
                residual,
                iteration,
                "difference between consecutive iterates became smaller than rel_tol",
            )
        if iteration == options.max_iter:
            break

        denominator = z1 - z0
        if abs(denominator) == 0.0:
            return _failure(
                z2, residual, iteration, "degenerate initial guesses in Muller step"
            )
        q = (z2 - z1) / denominator
        a = q * f2 - q * (1.0 + q) * f1 + (q**2) * f0
        b = (2.0 * q + 1.0) * f2 - ((1.0 + q) ** 2) * f1 + (q**2) * f0
        c = (1.0 + q) * f2
        discriminant = b * b - 4.0 * a * c
        sqrt_discriminant = np.sqrt(discriminant)
        candidate_1 = b + sqrt_discriminant
        candidate_2 = b - sqrt_discriminant
        p = (
            candidate_1
            if abs(candidate_1) > abs(candidate_2)
            else candidate_2
        )
        if abs(p) == 0.0:
            return _failure(
                z2, residual, iteration, "zero denominator in Muller step"
            )

        delta = -(z2 - z1) * 2.0 * c / p
        if not _finite_complex(delta):
            return _failure(
                z2, residual, iteration, "non-finite Muller step"
            )
        if z2 != 0.0 and abs((z2 + delta) / z2) > 10.0:
            delta *= 0.5
        z_new = z2 + delta
        if not _finite_complex(z_new):
            return _failure(
                z2, residual, iteration, "non-finite iterate in Muller method"
            )
        f_new = _evaluate(func, z_new)
        if f_new is None:
            return _failure(
                z_new,
                math.inf,
                iteration + 1,
                "non-finite function evaluation in Muller method",
            )
        z0, z1, z2 = z1, z2, z_new
        f0, f1, f2 = f1, f2, f_new

    residual = abs(f2)
    return _failure(
        z2,
        residual,
        options.max_iter,
        f"solution was not found after {options.max_iter} iterations",
    )


def secant(
    func: Callable[[complex], complex],
    z0: complex,
    z1: complex,
    options: RootOptions,
) -> RootResult:
    """Find a complex root using the secant method.

    The original code called this method ``newton`` although it uses a
    numerical secant derivative; the new API uses the mathematically accurate
    name.
    """

    z0 = complex(z0)
    z1 = complex(z1)
    if z0 == z1:
        z1 = z1 + (0.01 * abs(z1) if z1 != 0.0 else 1.0e-3)

    f0 = _evaluate(func, z0)
    f1 = _evaluate(func, z1)
    if f0 is None or f1 is None:
        return _failure(
            z1, math.inf, 0, "function evaluation was not finite at initial guesses"
        )

    for iteration in range(options.max_iter + 1):
        residual = abs(f1)
        if residual <= options.abs_tol:
            return _success(
                z1,
                residual,
                iteration,
                "function residual became smaller than abs_tol",
            )
        if iteration > 0 and _stagnated(z1, z0, residual, options):
            return _success(
                z1,
                residual,
                iteration,
                "difference between consecutive iterates became smaller than rel_tol",
            )
        if iteration == options.max_iter:
            break

        denominator = f1 - f0
        if abs(denominator) == 0.0:
            return _failure(
                z1, residual, iteration, "zero denominator in secant step"
            )
        z_new = z1 - f1 * (z1 - z0) / denominator
        if not _finite_complex(z_new):
            return _failure(
                z1, residual, iteration, "non-finite iterate in secant method"
            )
        f_new = _evaluate(func, z_new)
        if f_new is None:
            return _failure(
                z_new,
                math.inf,
                iteration + 1,
                "non-finite function evaluation in secant method",
            )
        z0, z1 = z1, z_new
        f0, f1 = f1, f_new

    residual = abs(f1)
    return _failure(
        z1,
        residual,
        options.max_iter,
        f"solution was not found after {options.max_iter} iterations",
    )


def scipy_newton(
    func: Callable[[complex], complex],
    z0: complex,
    z1: complex,
    options: RootOptions,
) -> RootResult:
    """Find a complex root using :func:`scipy.optimize.newton`.

    SciPy's scalar ``newton`` implementation works for complex variables. If
    no derivative is supplied it falls back to the secant method, using the
    second initial guess as ``x1``. SciPy stops on a small step, so the final
    residual is checked here before reporting convergence.
    """

    z0 = complex(z0)
    z1 = complex(z1)
    if z0 == z1:
        z1 = z1 + (0.01 * abs(z1) if z1 != 0.0 else 1.0e-3)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            root, info = optimize.newton(
                func,
                z0,
                x1=z1,
                tol=options.abs_tol,
                rtol=options.rel_tol,
                maxiter=options.max_iter,
                full_output=True,
                disp=False,
            )
        except (ArithmeticError, FloatingPointError, RuntimeError, ValueError) as exc:
            return _failure(
                z0, math.inf, 0, f"SciPy newton failed: {exc}"
            )

    omega = complex(root)
    value = _evaluate(func, omega)
    if value is None:
        return _failure(
            omega,
            math.inf,
            int(getattr(info, "iterations", 0)),
            "function evaluation was not finite at the SciPy newton result",
        )
    residual = abs(value)
    iterations = int(getattr(info, "iterations", 0))
    converged = bool(getattr(info, "converged", False))
    if not converged:
        return _failure(
            omega,
            residual,
            iterations,
            f"SciPy newton did not converge after {iterations} iterations",
        )

    ceiling = max(options.abs_tol, 1.0e-10)
    if residual > ceiling:
        return _failure(
            omega,
            residual,
            iterations,
            "SciPy newton stopped on step size but the residual was too large",
        )
    return _success(
        omega,
        residual,
        iterations,
        "SciPy newton converged",
    )


def find_root_with_options(
    func: Callable[[complex], complex],
    z0: complex,
    z1: complex,
    options: RootOptions,
) -> RootResult:
    """Dispatch to the root-finding algorithm selected in ``options``."""

    if options.method == "muller":
        return muller(func, z0, z1, options)
    if options.method == "newton":
        return scipy_newton(func, z0, z1, options)
    return secant(func, z0, z1, options)
