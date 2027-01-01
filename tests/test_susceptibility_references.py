"""Direct reference tests for each built-in susceptibility implementation."""

import numpy as np
import pytest

import pdpy


NORM = pdpy.Normalization()


def prepare(species, k_parallel, k_perp):
    wave = pdpy.Wave(
        k=np.hypot(k_parallel, k_perp),
        theta_deg=np.degrees(np.arctan2(k_perp, k_parallel)),
    )
    return species.prepare(wave.normalized(NORM), NORM)


def test_unmagnetized_kinetic_es_value():
    species = pdpy.UnmagnetizedKineticES(wp=1.3, vt=0.7, vd=0.2)
    value = prepare(species, 0.8, 0.0)(1.1 + 0.1j)
    expected = -1.3513581016718983 + 2.764323565256263j
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_unmagnetized_kinetic_em_tensor_reference():
    species = pdpy.UnmagnetizedKineticEM(wp=1.0, vt=0.6, vd=0.2)
    value = prepare(species, 0.8, 0.3)(1.2 + 0.05j)
    expected = np.array(
        [
            [-1.2587264396367457 + 0.4935150513451403j,
             0.0 + 0.0j,
             -0.0647876504930414 + 0.4448883665171854j],
            [0.0 + 0.0j,
             -1.234431070701855 + 0.3266819139011958j,
             0.0 + 0.0j],
            [-0.0647876504930414 + 0.4448883665171854j,
             0.0 + 0.0j,
             -1.407198138683299 + 1.5130508912803569j],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_magnetized_kinetic_parallel_tensor_reference():
    species = pdpy.MagnetizedKineticEM(
        wp=1.0, wc=-0.7, vt=0.35, vd=0.15, n_max=12
    )
    value = prepare(species, 0.8, 0.0)(1.2 + 0.1j)
    expected = np.array(
        [
            [-1.4845795765273149 + 0.8382095543022756j,
             0.8588314027891631 + 0.8603880038918643j,
             0.0 + 0.0j],
            [-0.8588314027891631 - 0.8603880038918643j,
             -1.4845795765273149 + 0.8382095543022756j,
             0.0 + 0.0j],
            [0.0 + 0.0j, 0.0 + 0.0j,
             -1.5816798191382209 + 0.1768213562087068j],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_magnetized_kinetic_perpendicular_tensor_reference():
    species = pdpy.MagnetizedKineticEM(
        wp=1.0, wc=-0.7, vt=0.35, vd=0.15, n_max=12
    )
    value = prepare(species, 0.0, 0.4)(1.2 + 0.1j)
    expected = np.array(
        [
            [-1.3514708214428317 + 0.1735541134715783j,
             0.1863739653498797 + 0.6949095325297363j,
             0.0663893616986582 - 0.0142101524818004j],
            [-0.1863739653498797 - 0.6949095325297363j,
             -1.3199851480772875 + 0.1622328556414553j,
             0.0121299191037033 + 0.0337346500345115j],
            [0.0663893616986582 - 0.0142101524818004j,
             -0.0121299191037033 - 0.0337346500345115j,
             -0.647043170427287 + 0.0043569874295221j],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_parallel_cold_and_kinetic_values():
    z = 1.2 + 0.1j
    cold = pdpy.ParallelColdEM(wp=1.0, wc=-0.7, vd=0.15)
    cold_value = prepare(cold, 0.8, 0.0)(z)
    expected_cold = -2.72279792746114 + 0.4533678756476681j
    assert cold_value == pytest.approx(expected_cold, rel=1e-12, abs=1e-12)

    kinetic = pdpy.ParallelKineticEM(
        wp=1.0, wc=-0.7, vt=0.35, vd=0.15
    )
    kinetic_value = prepare(kinetic, 0.8, 0.0)(z)
    expected_kinetic = -2.3449675804191794 + 1.6970409570914389j
    assert kinetic_value == pytest.approx(
        expected_kinetic, rel=1e-12, abs=1e-12
    )


def test_cold_magnetized_tensor_elements_match_closed_form():
    wp, wc, vd = 1.0, -0.6, 0.25
    k_parallel, k_perp = 0.7, 0.3
    z = 1.15 + 0.08j
    value = prepare(
        pdpy.MagnetizedColdEM(wp=wp, wc=wc, vd=vd), k_parallel, k_perp
    )(z)

    wd = z - k_parallel * vd
    q = wp**2 / (wc**2 - wd**2)
    vperp_drift = k_perp * vd
    expected = np.array(
        [
            [wd**2 * q, 1j * wd * wc * q, wd * vperp_drift * q],
            [-1j * wd * wc * q, wd**2 * q, -1j * wc * vperp_drift * q],
            [
                wd * vperp_drift * q,
                1j * wc * vperp_drift * q,
                -(wp**2 * z**2) / (wd**2) + q * (vperp_drift**2),
            ],
        ]
    )
    assert value == pytest.approx(expected, rel=1e-13, abs=1e-13)
