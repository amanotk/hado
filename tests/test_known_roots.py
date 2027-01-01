"""Full-solver tests against known analytic or reference roots."""

import numpy as np
import pytest

import hado


def test_langmuir_known_root():
    solver = hado.ElectrostaticSolver([hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)])
    wave = hado.Wave(k=0.5)
    expected = 1.1057308230132903 - 0.002164078063937278j
    for method in ("muller", "secant", "newton"):
        result = solver.find_root(
            wave,
            1.1 - 0.002j,
            options=hado.RootOptions(method=method),
        )
        assert result.converged
        assert result.omega == pytest.approx(expected, rel=1e-9, abs=1e-10)
        assert result.residual < 1e-10


def test_unmagnetized_cold_electromagnetic_analytic_roots():
    wp_1, wp_2 = 1.0, 0.5
    wp_total = np.hypot(wp_1, wp_2)
    c = 2.0
    k = 0.7
    solver = hado.ElectromagneticSolver(
        [
            hado.MagnetizedColdEM(wp=wp_1, wc=0.0),
            hado.MagnetizedColdEM(wp=wp_2, wc=0.0),
        ],
        c=c,
    )
    wave = hado.Wave(k=k, theta_deg=35.0)
    transverse = np.sqrt(wp_total**2 + (c * k) ** 2)
    expected_roots = [
        (wp_total, 1e-9),
        (-wp_total, 1e-9),
        # The two transverse polarizations are degenerate, so the
        # determinant has a double root and root accuracy scales as sqrt(tol).
        (transverse, 1e-5),
        (-transverse, 1e-5),
    ]
    for expected, tolerance in expected_roots:
        assert abs(solver.dispersion(wave, expected)) < 1e-11
        result = solver.find_root(wave, expected * 0.999 + 1e-4j)
        assert result.converged
        assert result.omega == pytest.approx(expected, rel=tolerance, abs=tolerance)


def test_electrostatic_tensor_cold_plasma_root():
    wp_total = np.hypot(1.0, 0.5)
    solver = hado.ElectrostaticSolver(
        [
            hado.MagnetizedColdEM(wp=1.0, wc=0.0),
            hado.MagnetizedColdEM(wp=0.5, wc=0.0),
        ]
    )
    wave = hado.Wave(k=0.7, theta_deg=40.0)
    for expected in (wp_total, -wp_total):
        result = solver.find_root(wave, expected * 1.001)
        assert result.converged
        assert result.omega == pytest.approx(expected, rel=1e-10, abs=1e-10)


def test_parallel_cold_solver_matches_analytic_polynomial():
    wp = 1.0
    wc = -0.7
    vd = 0.15
    c = 2.0
    k = 0.8
    k_vd = k * vd
    c2k2 = (c * k) ** 2
    # (omega^2 - c^2 k^2)(omega - k vd + wc) - wp^2 (omega - k vd) = 0
    coeff = [
        1.0,
        wc - k_vd,
        -(c2k2 + wp**2),
        -c2k2 * (wc - k_vd) + wp**2 * k_vd,
    ]
    analytic_roots = np.roots(coeff)
    solver = hado.ParallelElectromagneticSolver(
        [hado.ParallelColdEM(wp=wp, wc=wc, vd=vd)],
        c=c,
    )
    wave = hado.Wave(k=k, theta_deg=0.0)
    for expected in analytic_roots:
        assert abs(solver.dispersion(wave, expected)) < 1e-11
        result = solver.find_root(wave, expected * 1.001 + 1e-4j)
        assert result.converged
        assert result.omega == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_bimaxwellian_oblique_drift_full_solver_cold_limit():
    """Full solver check with anisotropy, oblique propagation, and drift."""

    wave = hado.Wave(k=0.8, theta_deg=30.0)
    c = 2.0
    cold_solver = hado.ElectromagneticSolver(
        [hado.MagnetizedColdEM(wp=1.0, wc=-0.6, vd=0.25)], c=c
    )
    cold_root = cold_solver.find_root(wave, 1.0 + 0.1j)
    assert cold_root.converged

    anisotropic = hado.MagnetizedAnisotropicKineticEM(
        wp=1.0,
        wc=-0.6,
        vd=0.25,
        vt_para=1.0e-4,
        vt_perp=1.0e-4 * np.sqrt(3.0),
        n_max=10,
    )
    kinetic_solver = hado.ElectromagneticSolver(
        [anisotropic],
        c=c,
        root_options=hado.RootOptions(abs_tol=1.0e-6),
    )
    kinetic_root = kinetic_solver.find_root(wave, cold_root.omega)
    assert kinetic_root.converged
    assert kinetic_root.omega == pytest.approx(cold_root.omega, rel=1.0e-7, abs=1.0e-7)


def test_parallel_kinetic_solver_cold_limit_root():
    wp = 1.0
    wc = -0.7
    vd = 0.15
    c = 2.0
    k = 0.8
    analytic_solver = hado.ParallelElectromagneticSolver(
        [hado.ParallelColdEM(wp=wp, wc=wc, vd=vd)],
        c=c,
    )
    wave = hado.Wave(k=k, theta_deg=0.0)
    cold_root = analytic_solver.find_root(wave, 1.1 + 0.01j)
    assert cold_root.converged

    kinetic_solver = hado.ParallelElectromagneticSolver(
        [hado.ParallelKineticEM(wp=wp, wc=wc, vt=1.0e-4, vd=vd)],
        c=c,
    )
    kinetic_root = kinetic_solver.find_root(wave, cold_root.omega)
    assert kinetic_root.converged
    assert kinetic_root.omega == pytest.approx(cold_root.omega, rel=2e-3, abs=2e-3)
    assert kinetic_root.residual < 1e-9
