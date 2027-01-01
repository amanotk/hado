"""Direct reference tests for each built-in susceptibility implementation."""

import numpy as np
import pytest
from scipy import special

import hado

NORM = hado.Normalization()


def prepare(species, k_para, k_perp):
    wave = hado.Wave(
        k=np.hypot(k_para, k_perp),
        theta_deg=np.degrees(np.arctan2(k_perp, k_para)),
    )
    return species.prepare(wave.normalized(NORM), NORM)


def test_unmagnetized_kinetic_es_value():
    species = hado.UnmagnetizedKineticES(wp=1.3, vt=0.7, vd=0.2)
    value = prepare(species, 0.8, 0.0)(1.1 + 0.1j)
    expected = -1.3513581016718983 + 2.764323565256263j
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_unmagnetized_kinetic_em_tensor_reference():
    species = hado.UnmagnetizedKineticEM(wp=1.0, vt=0.6, vd=0.2)
    value = prepare(species, 0.8, 0.3)(1.2 + 0.05j)
    expected = np.array(
        [
            [
                -1.2587264396367457 + 0.4935150513451403j,
                0.0 + 0.0j,
                -0.0647876504930414 + 0.4448883665171854j,
            ],
            [0.0 + 0.0j, -1.234431070701855 + 0.3266819139011958j, 0.0 + 0.0j],
            [
                -0.0647876504930414 + 0.4448883665171854j,
                0.0 + 0.0j,
                -1.407198138683299 + 1.5130508912803569j,
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_magnetized_kinetic_parallel_tensor_reference():
    species = hado.MagnetizedKineticEM(wp=1.0, wc=-0.7, vt=0.35, vd=0.15, n_max=12)
    value = prepare(species, 0.8, 0.0)(1.2 + 0.1j)
    expected = np.array(
        [
            [
                -1.4845795765273149 + 0.8382095543022756j,
                0.8588314027891631 + 0.8603880038918643j,
                0.0 + 0.0j,
            ],
            [
                -0.8588314027891631 - 0.8603880038918643j,
                -1.4845795765273149 + 0.8382095543022756j,
                0.0 + 0.0j,
            ],
            [0.0 + 0.0j, 0.0 + 0.0j, -1.5816798191382209 + 0.1768213562087068j],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_magnetized_kinetic_perpendicular_tensor_reference():
    species = hado.MagnetizedKineticEM(wp=1.0, wc=-0.7, vt=0.35, vd=0.15, n_max=12)
    value = prepare(species, 0.0, 0.4)(1.2 + 0.1j)
    expected = np.array(
        [
            [
                -1.3514708214428317 + 0.1735541134715783j,
                0.1863739653498797 + 0.6949095325297363j,
                0.0663893616986582 - 0.0142101524818004j,
            ],
            [
                -0.1863739653498797 - 0.6949095325297363j,
                -1.3199851480772875 + 0.1622328556414553j,
                0.0121299191037033 + 0.0337346500345115j,
            ],
            [
                0.0663893616986582 - 0.0142101524818004j,
                -0.0121299191037033 - 0.0337346500345115j,
                -0.647043170427287 + 0.0043569874295221j,
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_parallel_cold_and_kinetic_values():
    z = 1.2 + 0.1j
    cold = hado.ParallelColdEM(wp=1.0, wc=-0.7, vd=0.15)
    cold_value = prepare(cold, 0.8, 0.0)(z)
    expected_cold = -2.72279792746114 + 0.4533678756476681j
    assert cold_value == pytest.approx(expected_cold, rel=1e-12, abs=1e-12)

    kinetic = hado.ParallelKineticEM(wp=1.0, wc=-0.7, vt=0.35, vd=0.15)
    kinetic_value = prepare(kinetic, 0.8, 0.0)(z)
    expected_kinetic = -2.3449675804191794 + 1.6970409570914389j
    assert kinetic_value == pytest.approx(expected_kinetic, rel=1e-12, abs=1e-12)


def test_anisotropic_oblique_drift_firehose_side_reference():
    """Anisotropy T_perp < T_parallel with oblique k and finite drift."""

    species = hado.MagnetizedAnisotropicKineticEM(
        wp=1.0,
        wc=-0.9,
        vt_para=0.4,
        vt_perp=0.25,
        vd=0.15,
        n_max=10,
    )
    value = prepare(species, 0.7, 0.4)(1.15 + 0.08j)
    expected = np.array(
        [
            [
                -1.1849334787415793 + 1.5092129855687269j,
                1.5099581609887673 + 0.6424303347132636j,
                0.1200377805471582 + 0.2192521239956804j,
            ],
            [
                -1.5099581609887673 - 0.6424303347132636j,
                -1.1810478930655803 + 1.4726685949873426j,
                -0.2098433960938685 + 0.1770236970784768j,
            ],
            [
                0.1200377805471582 + 0.2192521239956804j,
                0.2098433960938685 - 0.1770236970784768j,
                -1.5449273928320295 + 0.2204406237444282j,
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_anisotropic_oblique_drift_matches_legacy_fortran_reference():
    """Frozen numeric reference from a legacy Fortran calculation.

    Covers anisotropic bi-Maxwellian species with oblique propagation and
    finite drift. No legacy Fortran source code is included or required.
    """

    mass_ratio = 1836.0
    electron = hado.MagnetizedAnisotropicKineticEM(
        wp=1.0,
        wc=-1.0,
        vt_para=0.1,
        vt_perp=0.06,
        vd=-0.3,
        n_max=20,
    )
    ion = hado.MagnetizedAnisotropicKineticEM(
        wp=1.0 / np.sqrt(mass_ratio),
        wc=1.0 / mass_ratio,
        vt_para=0.3,
        vt_perp=0.4,
        vd=0.2,
        n_max=20,
    )
    solver = hado.ElectromagneticSolver([electron, ion], c=1.0)
    wave = hado.Wave(k=0.8, theta_deg=60.0)
    actual = solver.dispersion_tensor(wave, 0.7 + 0.05j)
    expected = np.array(
        [
            [
                2.255449968974673 + 0.8816536730869133j,
                0.8253170987554042 - 2.3744393322092976j,
                -0.2504545930795916 - 0.1975430640424877j,
            ],
            [
                -0.8253170987554042 + 2.3744393322092976j,
                1.7653029515076089 + 0.8788545034335707j,
                0.1941572015123086 - 0.6392112110455642j,
            ],
            [
                -0.2504545930795916 - 0.1975430640424877j,
                -0.1941572015123086 + 0.6392112110455642j,
                -0.5730295891726837 + 0.1062557701931209j,
            ],
        ]
    )
    assert actual == pytest.approx(expected, rel=1e-3, abs=2e-3)


def test_ring_bessel_harmonic_sum_convergence():
    """The ring-model harmonic sum must converge as n_max increases."""

    species_kwargs = {
        "wp": np.sqrt(0.1),
        "wc": -1.0,
        "vt_para": 1.0,
        "vt_perp": 1.0,
        "v_ring": 2.0,
        "vd": 1.0,
        "integration": "quad",
    }
    wave = hado.Wave(k=2.0, theta_deg=60.0)
    omega = 1.2 + 0.15j
    n_max_values = [2, 4, 6, 8, 12, 16, 20, 24, 32]
    tensors = []
    for n_max in n_max_values:
        species = hado.MagnetizedRingKineticEM(**species_kwargs, n_max=n_max)
        tensors.append(species.prepare(wave.normalized(NORM), NORM)(omega))

    reference = tensors[-1]
    reference_scale = np.max(np.abs(reference))
    errors = [
        np.max(np.abs(tensor - reference)) / reference_scale for tensor in tensors[:-1]
    ]
    assert all(errors[index + 1] < errors[index] for index in range(len(errors) - 1))
    assert errors[n_max_values.index(16)] < 1.0e-5
    assert errors[n_max_values.index(24)] < 1.0e-12


def test_ring_tensor_matches_direct_vlasov_integral():
    """Cross-check the analytic ring tensor against velocity-space quadrature."""

    wp, wc = 1.0, 0.7
    vt_para, vt_perp = 0.3, 0.25
    v_ring, vd = 0.4, 0.1
    k, theta_deg = np.hypot(0.6, 0.25), np.degrees(np.arctan2(0.25, 0.6))
    n_max = 6
    omega = 1.1 + 0.2j
    k_para = k * np.cos(np.radians(theta_deg))
    k_perp = k * np.sin(np.radians(theta_deg))

    b = v_ring / (np.sqrt(2.0) * vt_perp)
    A = np.exp(-(b**2)) + np.sqrt(np.pi) * b * special.erfc(-b)
    f_perp_norm = 1.0 / (2.0 * np.pi * A * vt_perp**2)

    nodes, weights = np.polynomial.legendre.leggauss(80)
    v_para = vd + 10.0 * vt_para * nodes
    v_perp = 10.0 * vt_perp * (nodes + 1.0)
    w_para = 10.0 * vt_para * weights
    w_perp = 10.0 * vt_perp * weights
    V_PAR, V_PER = np.meshgrid(v_para, v_perp, indexing="ij")
    W_PAR, W_PER = np.meshgrid(w_para, w_perp, indexing="ij")
    F_para = np.exp(-((V_PAR - vd) ** 2) / (2.0 * vt_para**2)) / (
        np.sqrt(2.0 * np.pi) * vt_para
    )
    dF_para = -((V_PAR - vd) / vt_para**2) * F_para
    F_perp = f_perp_norm * np.exp(-((V_PER - v_ring) ** 2) / (2.0 * vt_perp**2))
    dF_perp = -((V_PER - v_ring) / vt_perp**2) * F_perp
    dF_dv_para = dF_para * F_perp
    dF_dv_perp = F_para * dF_perp
    measure = 2.0 * np.pi * V_PER * W_PAR * W_PER

    direct = np.zeros((3, 3), dtype=np.complex128)
    for n in range(-n_max, n_max + 1):
        denominator = omega - k_para * V_PAR - n * wc
        argument = k_perp * V_PER / wc
        J = special.jv(n, argument)
        Jp = 0.5 * (special.jv(n - 1, argument) - special.jv(n + 1, argument))
        U = V_PER * k_para * dF_dv_para + (omega - k_para * V_PAR) * dF_dv_perp
        W = (omega - n * wc) * dF_dv_para + (n * wc * V_PAR / V_PER) * dF_dv_perp
        matrix = np.empty((80, 80, 3, 3), dtype=np.complex128)
        matrix[..., 0, 0] = (n**2 * wc**2) / (k_perp**2 * V_PER) * J**2 * U
        matrix[..., 0, 1] = 1j * n * wc / k_perp * J * Jp * U
        matrix[..., 0, 2] = n * wc / k_perp * J**2 * W
        matrix[..., 1, 0] = -1j * n * wc / k_perp * J * Jp * U
        matrix[..., 1, 1] = V_PER * Jp**2 * U
        matrix[..., 1, 2] = -1j * V_PER * J * Jp * W
        matrix[..., 2, 0] = n * wc * V_PAR / (k_perp * V_PER) * J**2 * U
        matrix[..., 2, 1] = 1j * V_PAR * J * Jp * U
        matrix[..., 2, 2] = V_PAR * J**2 * W
        integrand = (matrix / denominator[..., None, None]) * measure[..., None, None]
        direct += integrand.sum(axis=(0, 1))
    direct *= wp**2

    species = hado.MagnetizedRingKineticEM(
        wp=wp,
        wc=wc,
        vt_para=vt_para,
        vt_perp=vt_perp,
        v_ring=v_ring,
        vd=vd,
        n_max=n_max,
        integration="quad",
    )
    wave = hado.Wave(k=k, theta_deg=theta_deg)
    analytic = species.prepare(wave.normalized(NORM), NORM)(omega)
    assert analytic == pytest.approx(direct, rel=1e-6, abs=1e-8)


def test_cold_magnetized_tensor_elements_match_closed_form():
    wp, wc, vd = 1.0, -0.6, 0.25
    k_para, k_perp = 0.7, 0.3
    z = 1.15 + 0.08j
    value = prepare(hado.MagnetizedColdEM(wp=wp, wc=wc, vd=vd), k_para, k_perp)(z)

    wd = z - k_para * vd
    q = wp**2 / (wc**2 - wd**2)
    k_perp_vd = k_perp * vd
    expected = np.array(
        [
            [wd**2 * q, 1j * wd * wc * q, wd * k_perp_vd * q],
            [-1j * wd * wc * q, wd**2 * q, -1j * wc * k_perp_vd * q],
            [
                wd * k_perp_vd * q,
                1j * wc * k_perp_vd * q,
                -(wp**2 * z**2) / (wd**2) + q * (k_perp_vd**2),
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-13, abs=1e-13)
