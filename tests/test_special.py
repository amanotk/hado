import numpy as np
import pytest
from scipy import special

import pdpy


@pytest.mark.parametrize("z", [0.2 + 0.3j, 1.5 - 0.4j, -0.7 + 0.1j, 2.0])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_plasma_z_derivative_identity(z, sign):
    value = pdpy.plasma_z(z, sign)
    derivative = pdpy.plasma_zp(z, sign)
    assert derivative == pytest.approx(-2.0 * (1.0 + z * value), rel=1e-13, abs=1e-13)


def test_plasma_z_real_axis_contours():
    x = 0.8
    upper = pdpy.plasma_z(x, +1.0)
    lower = pdpy.plasma_z(x, -1.0)
    assert upper.imag > 0.0
    assert lower == pytest.approx(np.conj(upper), rel=1e-14, abs=1e-14)


def test_plasma_z_matches_wofz():
    z = 0.4 + 0.2j
    expected = 1j * np.sqrt(np.pi) * special.wofz(z)
    assert pdpy.plasma_z(z, 1.0) == pytest.approx(expected, rel=1e-14, abs=1e-14)


@pytest.mark.parametrize("order", [-3, -1, 0, 1, 4])
@pytest.mark.parametrize("x", [0.01, 0.5, 2.0, 5.0])
def test_scaled_bessel_functions(order, x):
    iv = pdpy.scaled_iv(order, x)
    ivp = pdpy.scaled_ivp(order, x)
    assert iv == pytest.approx(special.ive(order, x), rel=1e-14, abs=1e-14)
    expected_derivative = 0.5 * (
        special.ive(order - 1, x) + special.ive(order + 1, x)
    )
    assert ivp == pytest.approx(expected_derivative, rel=1e-14, abs=1e-14)


def test_scaled_bessel_small_argument_limits():
    assert pdpy.scaled_iv(0, 0.0) == pytest.approx(1.0)
    assert pdpy.scaled_iv(1, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert pdpy.scaled_ivp(0, 0.0) == pytest.approx(0.0, abs=1e-15)
    assert pdpy.scaled_ivp(1, 0.0) == pytest.approx(0.5)
