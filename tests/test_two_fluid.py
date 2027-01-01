import numpy as np
import pytest

import pdpy


@pytest.mark.parametrize(
    "k, theta_deg",
    [(0.1, 0.0), (0.1, 30.0), (0.7, 80.0), (1.5, 30.0)],
)
def test_two_fluid_roots_are_zeros_of_cold_em_dispersion(k, theta_deg):
    wpe, wce = 1.0, -0.5
    wpi, wci = 0.1, 0.005
    c = 1.0
    solver = pdpy.ElectromagneticSolver(
        [
            pdpy.MagnetizedColdEM(wp=wpe, wc=wce),
            pdpy.MagnetizedColdEM(wp=wpi, wc=wci),
        ],
        c=c,
    )
    two_fluid = pdpy.TwoFluidDispersion([wpe, wpi], [wce, wci], c)
    wave = pdpy.Wave(k=k, theta_deg=theta_deg)
    roots = two_fluid.root(k, theta_deg)
    residual = np.abs(solver.dispersion(wave, roots))
    finite = np.isfinite(roots)
    assert np.all(np.isfinite(residual[finite]))
    assert np.max(residual[finite]) < 1e-9


def test_cold_em_root_matches_two_fluid_root():
    wpe, wce = 1.0, -0.5
    wpi, wci = 0.1, 0.005
    c = 1.0
    solver = pdpy.ElectromagneticSolver(
        [
            pdpy.MagnetizedColdEM(wp=wpe, wc=wce),
            pdpy.MagnetizedColdEM(wp=wpi, wc=wci),
        ],
        c=c,
    )
    two_fluid = pdpy.TwoFluidDispersion([wpe, wpi], [wce, wci], c)
    roots = two_fluid.root(0.7, 30.0)
    positive = roots[(roots.real > 0.1) & (np.abs(roots.imag) < 1e-8)]
    assert len(positive) >= 2
    wave = pdpy.Wave(k=0.7, theta_deg=30.0)
    for expected in positive[:3]:
        result = solver.find_root(wave, expected * 1.001)
        assert result.converged
        assert result.omega == pytest.approx(expected, rel=1e-9, abs=1e-9)
