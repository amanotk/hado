import numpy as np
import pytest

import hado

NORM = hado.Normalization()


def prepare(species, k, theta_deg, normalization=NORM):
    wave = hado.Wave(k=k, theta_deg=theta_deg)
    return species.prepare(wave.normalized(normalization), normalization)


def test_cold_kinetic_limit_with_drift_and_oblique_k():
    wp, wc, vd = 1.0, 0.6, 0.3
    k_para, k_perp = 0.8, 0.4
    k = np.hypot(k_para, k_perp)
    theta = np.degrees(np.arctan2(k_perp, k_para))
    z = 1.1 + 0.12j
    cold = prepare(hado.MagnetizedColdEM(wp=wp, wc=wc, vd=vd), k, theta)(z)
    kinetic = prepare(
        hado.MagnetizedKineticEM(wp=wp, wc=wc, vt=1.0e-4, vd=vd, n_max=10),
        k,
        theta,
    )(z)
    assert kinetic == pytest.approx(cold, rel=2e-5, abs=2e-5)


@pytest.mark.parametrize("theta_deg", [0.0, 30.0])
def test_anisotropic_oblique_drift_cold_limit(theta_deg):
    """Cover anisotropy + oblique propagation + finite drift together."""

    wp, wc, vd = 1.0, -0.6, 0.25
    anisotropy = 3.0
    k = 0.8
    z = 1.1 + 0.12j
    wave = hado.Wave(k=k, theta_deg=theta_deg)
    cold = prepare(hado.MagnetizedColdEM(wp=wp, wc=wc, vd=vd), k, theta_deg)(z)

    errors = []
    for eps in (1.0e-2, 1.0e-3, 1.0e-4):
        anisotropic = hado.MagnetizedAnisotropicKineticEM(
            wp=wp,
            wc=wc,
            vd=vd,
            vt_para=eps,
            vt_perp=eps * np.sqrt(anisotropy),
            n_max=10,
        )
        kinetic = anisotropic.prepare(wave.normalized(NORM), NORM)(z)
        errors.append(np.max(np.abs(kinetic - cold)))

    assert errors[1] < errors[0] * 0.05
    assert errors[2] < errors[1] * 0.05
    assert errors[2] < 1.0e-5


def test_anisotropic_reduces_to_isotropic_model():
    wp, wc, vt, vd = 1.0, -0.7, 0.35, 0.15
    isotropic = hado.MagnetizedKineticEM(wp=wp, wc=wc, vt=vt, vd=vd, n_max=10)
    anisotropic = hado.MagnetizedAnisotropicKineticEM(
        wp=wp, wc=wc, vt_para=vt, vt_perp=vt, vd=vd, n_max=10
    )
    z = 1.2 + 0.1j
    for k, theta in [(0.8, 0.0), (np.hypot(0.8, 0.4), 26.565051177)]:
        expected = prepare(isotropic, k, theta)(z)
        actual = prepare(anisotropic, k, theta)(z)
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_isotropic_oblique_tensor_reference():
    species = hado.MagnetizedKineticEM(wp=1.0, wc=-0.7, vt=0.35, vd=0.15, n_max=12)
    value = prepare(species, np.hypot(0.8, 0.4), np.degrees(np.arctan2(0.4, 0.8)))(
        1.2 + 0.1j
    )
    expected = np.array(
        [
            [
                -1.399153509231535 + 0.8529244844573391j,
                0.8399783886465121 + 0.7502647185019188j,
                -0.0507051143476154 + 0.2441770136154465j,
            ],
            [
                -0.8399783886465121 - 0.7502647185019188j,
                -1.372208718993249 + 0.7909549082680972j,
                -0.2199127021344382 + 0.0311081993860718j,
            ],
            [
                -0.0507051143476154 + 0.2441770136154465j,
                0.2199127021344382 - 0.0311081993860718j,
                -1.5475593113560167 + 0.2538810882314232j,
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_anisotropic_oblique_tensor_reference():
    species = hado.MagnetizedAnisotropicKineticEM(
        wp=1.0, wc=-0.8, vt_para=0.3, vt_perp=0.5, vd=0.1, n_max=8
    )
    value = prepare(species, np.hypot(0.7, 0.4), np.degrees(np.arctan2(0.4, 0.7)))(
        1.2 + 0.1j
    )
    expected = np.array(
        [
            [
                -1.6386842134889628 + 1.2257099974264136j,
                1.1686624900393152 + 0.9686538787269562j,
                -0.0715190407268507 + 0.2780444270194785j,
            ],
            [
                -1.1686624900393152 - 0.9686538787269562j,
                -1.5693237746959907 + 1.0858118603323959j,
                -0.2518598378833858 - 0.0020397279329855j,
            ],
            [
                -0.0715190407268507 + 0.2780444270194785j,
                0.2518598378833858 + 0.0020397279329855j,
                -1.2473221756090689 + 0.1155834662707775j,
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_ring_global_cyclotron_sign_invariance():
    """Flipping the sign of B for every species leaves the dispersion unchanged."""

    wave = hado.Wave(k=0.1, theta_deg=20.0)
    omega = 1.0 + 0.2j
    dispersions = []
    for sign in (1.0, -1.0):
        wc = sign * 0.3
        background = hado.MagnetizedKineticEM(
            wp=np.sqrt(0.9), wc=wc, vt=1.0, vd=0.0, n_max=12
        )
        ring = hado.MagnetizedRingKineticEM(
            wp=np.sqrt(0.1),
            wc=wc,
            vt_para=1.0,
            vt_perp=1.0,
            v_ring=5.0,
            vd=10.0,
            n_max=12,
            integration="quad",
        )
        solver = hado.ElectromagneticSolver([background, ring], c=100.0)
        dispersions.append(solver.dispersion(wave, omega))
    assert dispersions[0] == pytest.approx(dispersions[1], rel=1e-11, abs=1e-12)


def test_ring_tensor_reference_and_quadrature_convergence():
    kwargs = {
        "wp": 1.0,
        "wc": -0.7,
        "vt_para": 0.3,
        "vt_perp": 0.25,
        "v_ring": 0.4,
        "vd": 0.1,
        "n_max": 6,
    }
    k = np.hypot(0.6, 0.25)
    theta = np.degrees(np.arctan2(0.25, 0.6))
    z = 1.1 + 0.05j
    quad = prepare(
        hado.MagnetizedRingKineticEM(**kwargs, integration="quad"), k, theta
    )(z)
    simpson = prepare(
        hado.MagnetizedRingKineticEM(**kwargs, integration="simpson", n_samples=1001),
        k,
        theta,
    )(z)
    assert simpson == pytest.approx(quad, rel=2e-4, abs=2e-4)
    expected = np.array(
        [
            [
                -1.97636661 + 0.83994862j,
                0.83384454 + 1.33581451j,
                -0.10800954 + 0.16104195j,
            ],
            [
                -0.83384454 - 1.33581451j,
                -1.93634054 + 0.80743285j,
                -0.15539834 - 0.06898792j,
            ],
            [
                -0.10800954 + 0.16104195j,
                0.15539834 + 0.06898792j,
                -1.24320001 + 0.05523384j,
            ],
        ]
    )
    assert quad == pytest.approx(expected, rel=5e-7, abs=5e-7)


def test_tensor_symmetries_and_array_frequency_shape():
    species_list = [
        hado.MagnetizedColdEM(wp=1.0, wc=-0.7, vd=0.2),
        hado.MagnetizedKineticEM(wp=1.0, wc=-0.7, vt=0.2, vd=0.1, n_max=5),
        hado.MagnetizedAnisotropicKineticEM(
            wp=1.0, wc=-0.7, vt_para=0.2, vt_perp=0.3, vd=0.1, n_max=5
        ),
    ]
    z = np.array([1.0 + 0.1j, 1.2 + 0.05j, 0.8 - 0.02j])
    for species in species_list:
        prepared = prepare(species, np.hypot(0.6, 0.3), 30.0)
        tensor = prepared(z)
        assert tensor.shape == (3, 3, 3)
        # yx = -xy, zx = xz, zy = -yz
        assert tensor[:, 1, 0] == pytest.approx(-tensor[:, 0, 1])
        assert tensor[:, 2, 0] == pytest.approx(tensor[:, 0, 2])
        assert tensor[:, 2, 1] == pytest.approx(-tensor[:, 1, 2])


def test_unmagnetized_em_cold_limit_parallel_drift():
    wp, vd = 1.0, 0.25
    z = 1.2 + 0.1j
    kinetic = prepare(hado.UnmagnetizedKineticEM(wp=wp, vt=1.0e-4, vd=vd), 0.8, 0.0)(z)
    cold = prepare(hado.MagnetizedColdEM(wp=wp, wc=0.0, vd=vd), 0.8, 0.0)(z)
    assert kinetic == pytest.approx(cold, rel=2e-5, abs=2e-5)


def test_parallel_kinetic_cold_limit():
    wp, wc, vd = 1.0, -0.7, 0.15
    z = 1.2 + 0.1j
    kinetic = prepare(hado.ParallelKineticEM(wp=wp, wc=wc, vt=1.0e-4, vd=vd), 0.8, 0.0)(
        z
    )
    cold = prepare(hado.ParallelColdEM(wp=wp, wc=wc, vd=vd), 0.8, 0.0)(z)
    assert kinetic == pytest.approx(cold, rel=2e-5, abs=2e-5)


def test_unmagnetized_es_cold_limit():
    species = hado.UnmagnetizedKineticES(wp=1.0, vt=1.0e-4, vd=0.2)
    k = 0.8
    z = 1.2 + 0.1j
    value = prepare(species, k, 0.0)(z)
    # In the cold limit S_ES -> -wp^2 * omega^2 / (omega - k vd)^2.
    expected = -((z / (z - k * 0.2)) ** 2)
    assert value == pytest.approx(expected, rel=2e-3, abs=2e-3)


def test_scalar_frequency_array_shape():
    species = hado.UnmagnetizedKineticES(wp=1.0, vt=0.2)
    prepared = prepare(species, 0.5, 0.0)
    omega = np.array([0.8 + 0.01j, 1.0 - 0.02j])
    assert prepared(omega).shape == omega.shape
    assert np.ndim(prepared(1.0 + 0.01j)) == 0


def test_invalid_parameter_and_propagation_modes():
    with pytest.raises(ValueError):
        hado.MagnetizedKineticEM(wp=1.0, wc=0.0, vt=0.2)
    with pytest.raises(ValueError):
        hado.MagnetizedKineticEM(wp=1.0, wc=-1.0, vt=0.0)
    with pytest.raises(ValueError):
        hado.MagnetizedKineticEM(wp=1.0, wc=-1.0, vt=0.2, n_max=-1)
    with pytest.raises(ValueError):
        hado.MagnetizedKineticEM(wp=1.0, wc=-1.0, vt=0.2, mode="bad")
    species = hado.MagnetizedKineticEM(wp=1.0, wc=-1.0, vt=0.2)
    with pytest.raises(ValueError):
        prepare(species, 0.0, 0.0)
    with pytest.raises(ValueError):
        prepare(hado.ParallelColdEM(wp=1.0, wc=-1.0), 0.5, 30.0)
    with pytest.raises(ValueError):
        prepare(
            hado.MagnetizedAnisotropicKineticEM(
                wp=1.0, wc=-1.0, vt_para=0.2, vt_perp=0.3
            ),
            0.5,
            90.0,
        )
    with pytest.raises(ValueError):
        hado.MagnetizedRingKineticEM(
            wp=1.0, wc=-1.0, vt_para=0.2, vt_perp=0.3, v_ring=0.4, integration="bad"
        )
