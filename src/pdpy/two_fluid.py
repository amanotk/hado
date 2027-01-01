"""Analytic cold two-fluid electromagnetic dispersion relation.

This model is useful as an independent check of the general-purpose
electromagnetic solver. The dispersion relation is a degree-10 polynomial in
``omega`` with only even powers, so it reduces to a degree-5 polynomial in
``omega**2``.
"""

from __future__ import annotations

import numpy as np


def get_coeff(
    wpe: float,
    wce: float,
    wpi: float,
    wci: float,
    k: float,
    c: float,
    ct: float,
    st: float,
) -> np.ndarray:
    """Return coefficients of the cold two-fluid dispersion polynomial.

    The returned coefficients are ordered for the polynomial in ``omega**2``:
    ``[c10, c8, c6, c4, c2, c0]``, corresponding to
    ``c10*x**5 + c8*x**4 + c6*x**3 + c4*x**2 + c2*x + c0 = 0``.
    """

    c0 = (
        -(c**4) * ct**2 * k**4 * wce**2 * wci**2 * wpi**2
        - c**4 * ct**2 * k**4 * wce**2 * wci**2 * wpe**2
    )
    c2 = (
        wce**2 * wpi**6
        + (
            (2 * wce * wci + wce**2) * wpe**2
            + (c**2 * k**2 * st**2 + (c**2 * ct**2 + c**2) * k**2) * wce**2
        )
        * wpi**4
        + (
            (wci**2 + 2 * wce * wci) * wpe**4
            + (
                (c**2 * ct**2 + c**2) * k**2 * wci**2
                + 2 * c**2 * k**2 * st**2 * wce * wci
                + (c**2 * ct**2 + c**2) * k**2 * wce**2
            )
            * wpe**2
            + ((c**2 * ct**2 + c**2) * k**2 * wce**2 + c**4 * ct**2 * k**4) * wci**2
            + (c**4 * k**4 * st**2 + c**4 * ct**2 * k**4) * wce**2
        )
        * wpi**2
        + wci**2 * wpe**6
        + (c**2 * k**2 * st**2 + (c**2 * ct**2 + c**2) * k**2) * wci**2 * wpe**4
        + (
            (
                (c**2 * ct**2 + c**2) * k**2 * wce**2
                + c**4 * k**4 * st**2
                + c**4 * ct**2 * k**4
            )
            * wci**2
            + c**4 * ct**2 * k**4 * wce**2
        )
        * wpe**2
        + (c**4 * k**4 * st**2 + c**4 * ct**2 * k**4) * wce**2 * wci**2
    )
    c4 = (
        -(wpi**6)
        + (
            -3 * wpe**2
            - 3 * wce**2
            - c**2 * k**2 * st**2
            + (-(c**2) * ct**2 - c**2) * k**2
        )
        * wpi**4
        + (
            -3 * wpe**4
            + (
                -2 * wci**2
                - 2 * wce * wci
                - 2 * wce**2
                - 2 * c**2 * k**2 * st**2
                + (-2 * c**2 * ct**2 - 2 * c**2) * k**2
            )
            * wpe**2
            + (-(wce**2) + (-(c**2) * ct**2 - c**2) * k**2) * wci**2
            + (-2 * c**2 * k**2 * st**2 + (-2 * c**2 * ct**2 - 2 * c**2) * k**2)
            * wce**2
            - c**4 * k**4 * st**2
            - c**4 * ct**2 * k**4
        )
        * wpi**2
        - wpe**6
        + (-3 * wci**2 - c**2 * k**2 * st**2 + (-(c**2) * ct**2 - c**2) * k**2) * wpe**4
        + (
            (
                -(wce**2)
                - 2 * c**2 * k**2 * st**2
                + (-2 * c**2 * ct**2 - 2 * c**2) * k**2
            )
            * wci**2
            + (-(c**2) * ct**2 - c**2) * k**2 * wce**2
            - c**4 * k**4 * st**2
            - c**4 * ct**2 * k**4
        )
        * wpe**2
        + (
            (-(c**2) * k**2 * st**2 + (-(c**2) * ct**2 - c**2) * k**2) * wce**2
            - c**4 * k**4 * st**2
            - c**4 * ct**2 * k**4
        )
        * wci**2
        + (-(c**4) * k**4 * st**2 - c**4 * ct**2 * k**4) * wce**2
    )
    c6 = (
        3 * wpi**4
        + (
            6 * wpe**2
            + wci**2
            + 3 * wce**2
            + 2 * c**2 * k**2 * st**2
            + (2 * c**2 * ct**2 + 2 * c**2) * k**2
        )
        * wpi**2
        + 3 * wpe**4
        + (
            3 * wci**2
            + wce**2
            + 2 * c**2 * k**2 * st**2
            + (2 * c**2 * ct**2 + 2 * c**2) * k**2
        )
        * wpe**2
        + (wce**2 + c**2 * k**2 * st**2 + (c**2 * ct**2 + c**2) * k**2) * wci**2
        + (c**2 * k**2 * st**2 + (c**2 * ct**2 + c**2) * k**2) * wce**2
        + c**4 * k**4 * st**2
        + c**4 * ct**2 * k**4
    )
    c8 = (
        -3 * wpi**2
        - 3 * wpe**2
        - wci**2
        - wce**2
        - c**2 * k**2 * st**2
        + (-(c**2) * ct**2 - c**2) * k**2
    )
    c10 = 1.0
    return np.array([c10, c8, c6, c4, c2, c0], dtype=np.float64)


class TwoFluidDispersion:
    """Cold two-component magnetized plasma dispersion solver."""

    def __init__(self, wp=(), wc=(), c: float = 1.0) -> None:
        self.c = float(c)
        self.wpe = wp[0]
        self.wpi = wp[1]
        self.wce = wc[0]
        self.wci = wc[1]

    def root(self, k: float, theta_deg: float) -> np.ndarray:
        """Return all ten roots (sorted by square-root value) for k and angle."""

        rad = np.deg2rad(theta_deg)
        ct = np.cos(rad)
        st = np.sin(rad)
        coeff = get_coeff(
            self.wpe,
            self.wce,
            self.wpi,
            self.wci,
            k,
            self.c,
            ct,
            st,
        )
        return np.sort(np.sqrt(np.roots(coeff)))
