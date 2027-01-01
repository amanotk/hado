"""Shared validation helpers for species models."""

from __future__ import annotations

import math
from typing import Iterable


def require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def require_positive(value: float, name: str) -> float:
    require_finite(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def require_nonnegative(value: float, name: str) -> float:
    require_finite(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


def require_nonzero(value: float, name: str) -> float:
    require_finite(value, name)
    if value == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return value


def require_int(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def resolve_propagation_mode(
    mode: str,
    k_parallel: float,
    k_perp: float,
    *,
    allowed: Iterable[str],
) -> str:
    """Resolve an automatic propagation mode from wave-vector components."""

    allowed_set = set(allowed)
    if mode != "auto" and mode not in allowed_set:
        choices = ", ".join(sorted(allowed_set | {"auto"}))
        raise ValueError(
            f"unsupported propagation mode {mode!r}; choose from {choices}"
        )

    scale = max(abs(k_parallel), abs(k_perp))
    if scale == 0.0:
        raise ValueError("wave vector must be nonzero")
    tolerance = 1.0e-12 * scale
    is_parallel = abs(k_perp) <= tolerance
    is_perpendicular = abs(k_parallel) <= tolerance

    if mode == "auto":
        if is_parallel and not is_perpendicular:
            resolved = "parallel"
        elif is_perpendicular and not is_parallel:
            resolved = "perpendicular"
        elif is_parallel and is_perpendicular:
            raise ValueError("wave vector must be nonzero")
        else:
            resolved = "oblique"
    else:
        resolved = mode

    if resolved not in allowed_set:
        raise ValueError(
            f"propagation mode {resolved!r} is not supported by this model; "
            f"available modes are: {', '.join(sorted(allowed_set))}"
        )
    if resolved == "parallel" and not is_parallel:
        raise ValueError("parallel propagation requires k_perp == 0")
    if resolved == "perpendicular" and not is_perpendicular:
        raise ValueError("perpendicular propagation requires k_parallel == 0")
    if resolved == "oblique":
        if is_parallel:
            raise ValueError(
                "oblique propagation requires k_perp != 0; "
                "use mode='parallel' at theta=0"
            )
        if is_perpendicular:
            raise ValueError(
                "oblique propagation requires k_parallel != 0; "
                "use mode='perpendicular' at theta=90 degrees"
            )
    return resolved
