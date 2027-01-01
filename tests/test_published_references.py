"""Regression tests against digitized published benchmark figures.

The expected values below were read from the published figures listed in
each test. They are fixed references for future changes to the solver and
susceptibility models.
"""

import numpy as np
import pytest

import hado


def test_gary_gosling_forslund_1981_ion_beam_published_points():
    """Gary, Gosling & Forslund (1981), JGR 86(A8), 6691, Fig. 1.

    Parameters from the caption:
    n_b = 0.01 n_e; T_e = 2 T_m; T_b = 10 T_m; beta_m = 1;
    v_0b = 9.9 v_m; v_A/c = 1e-4; zero-current frame.
    """

    mass_ratio = 1836.0
    ne = 1.0
    nb = 0.01
    ni = ne - nb
    wpi = 1.0e4
    wci = 1.0
    wpe = wpi * np.sqrt(mass_ratio * ne / ni)
    wpb = wpi * np.sqrt(nb / ni)
    vdb = 9.9
    vdm = -(nb / ni) * vdb
    vtb = np.sqrt(10.0)
    vte = np.sqrt(2.0 * mass_ratio)
    c = 1.0e4 * np.sqrt(2.0)

    electron = hado.MagnetizedKineticEM(
        wp=wpe, wc=-mass_ratio, vt=vte, vd=0.0, n_max=30
    )
    core = hado.MagnetizedKineticEM(wp=wpi, wc=wci, vt=1.0, vd=vdm, n_max=30)
    beam = hado.MagnetizedKineticEM(wp=wpb, wc=wci, vt=vtb, vd=vdb, n_max=30)
    solver = hado.ElectromagneticSolver(
        [electron, core, beam],
        c=c,
        root_options=hado.RootOptions(abs_tol=1.0e-11, rel_tol=1.0e-12, max_iter=100),
    )

    cases = [
        (
            0.0,
            (0.1, 0.1671 + 0.0855j),
            [
                (0.0505, 0.0353),
                (0.1001, 0.0850),
                (0.1488, 0.0620),
                (0.2098, 0.0353),
                (0.2990, 0.0173),
                (0.3985, 0.0101),
                (0.4795, 0.0073),
            ],
        ),
        (
            np.degrees(np.arccos(0.70)),
            (0.1, 0.0661 + 0.0462j),
            [
                (0.0981, 0.0457),
                (0.1297, 0.0477),
                (0.1400, 0.0437),
                (0.1683, 0.0280),
                (0.1882, 0.0180),
                (0.2185, 0.0070),
            ],
        ),
    ]

    for theta_deg, (seed_k, seed_omega), points in cases:
        wave = hado.Wave(k=seed_k, theta_deg=theta_deg)
        seed_root = solver.find_root(wave, seed_omega)
        assert seed_root.converged
        seed = hado.Seed(
            seed_root.omega,
            wave,
            seed_root.residual,
            seed_root.iterations,
        )
        ks = np.linspace(0.002, 0.5, 250)
        branch = solver.trace(seed, "k", ks)
        assert np.all(branch.converged)

        for k, expected_growth in points:
            index = int(np.argmin(np.abs(ks - k)))
            result = solver.find_root(
                hado.Wave(k=k, theta_deg=theta_deg),
                branch.omega[index],
            )
            assert result.converged
            assert result.omega.imag == pytest.approx(expected_growth, abs=0.005)


def test_gary_madland_1985_whistler_anisotropy_published_points():
    """Gary & Madland (1985), JGR 90(A8), 7607, Fig. 1.

    Parameters from the caption:
    beta_e = 1.00; omega_pe/|Omega_e| = 100; m_i = 1836 m_e;
    T_parallel_e = T_parallel_i; T_perp_i = T_parallel_i.
    """

    mass_ratio = 1836.0
    wpe = 100.0
    wce = -1.0
    wci = 1.0 / mass_ratio
    wpi = wpe / np.sqrt(mass_ratio)
    vte = np.sqrt(0.5) / wpe
    vti = vte / np.sqrt(mass_ratio)
    c = 1.0

    published = {
        1.0: {
            "guess": 92.78,
            "points": [(25.38, -81.43)],
        },
        1.5: {
            "guess": 119.995,
            "points": [
                (19.84, 41.22),
                (25.00, 47.14),
                (35.39, -75.68),
                (40.23, -177.14),
            ],
        },
        2.0: {
            "guess": 148.28,
            "points": [
                (20.21, 129.23),
                (25.19, 189.50),
                (30.05, 191.07),
                (35.18, 140.60),
                (45.19, -52.74),
            ],
        },
    }

    for tau, data in published.items():
        electron = hado.MagnetizedAnisotropicKineticEM(
            wp=wpe,
            wc=wce,
            vt_para=vte,
            vt_perp=vte * np.sqrt(tau),
            n_max=20,
        )
        ion = hado.MagnetizedAnisotropicKineticEM(
            wp=wpi,
            wc=wci,
            vt_para=vti,
            vt_perp=vti,
            n_max=20,
        )
        solver = hado.ElectromagneticSolver(
            [electron, ion],
            c=c,
            root_options=hado.RootOptions(
                abs_tol=1.0e-3, rel_tol=1.0e-12, max_iter=100
            ),
        )
        wave = hado.Wave(k=10.0 * wpi, theta_deg=0.0)
        seed_root = solver.find_root(wave, data["guess"] / mass_ratio)
        assert seed_root.converged
        seed = hado.Seed(
            seed_root.omega,
            wave,
            seed_root.residual,
            seed_root.iterations,
        )
        xs = np.linspace(1.0, 50.0, 197)
        branch = solver.trace(seed, "k", xs * wpi)

        for x_value, expected_growth in data["points"]:
            index = int(np.argmin(np.abs(xs - x_value)))
            assert branch.converged[index]
            result = solver.find_root(
                hado.Wave(k=x_value * wpi, theta_deg=0.0),
                branch.omega[index],
            )
            assert result.converged
            growth_over_ion_cyclotron = result.omega.imag * mass_ratio
            assert growth_over_ion_cyclotron == pytest.approx(
                expected_growth, rel=0.05, abs=15.0
            )


def test_umeda2012_ring_beam_configuration_independent_roots():
    """Umeda et al. (2012) ring-beam roots cross-checked against BO/PASS-K.

    The expected roots below are from an independent BO/PASS-K calculation
    with the same parameters. The published Figure 1 high-frequency curve is
    deliberately not used as a reference; it is not reproduced by either
    direct Vlasov integration or independent solvers.
    """

    wc = 0.3
    background = hado.MagnetizedKineticEM(
        wp=np.sqrt(0.9), wc=wc, vt=1.0, vd=0.0, n_max=24
    )
    beam = hado.MagnetizedRingKineticEM(
        wp=np.sqrt(0.1),
        wc=wc,
        vt_para=1.0,
        vt_perp=1.0,
        v_ring=5.0,
        vd=10.0,
        n_max=20,
        integration="quad",
    )
    solver = hado.ElectromagneticSolver(
        [background, beam],
        c=100.0,
        root_options=hado.RootOptions(abs_tol=1.0e-12, rel_tol=1.0e-12),
    )
    cases = [
        (0.2, 3.173124374741 + 0.230974350548j),
        (0.3, 3.746274880031 + 0.089351498500j),
    ]
    for k, expected in cases:
        wave = hado.Wave(k=k, theta_deg=40.0)
        result = solver.find_root(wave, wc * expected)
        assert result.converged
        assert result.omega / wc == pytest.approx(expected, rel=2.0e-3, abs=2.0e-3)
        assert result.residual < 1.0e-10
