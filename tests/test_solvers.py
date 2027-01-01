import numpy as np
import pytest

import hado
from hado.roots import RootOptions


def langmuir_solver():
    species = hado.UnmagnetizedKineticES(wp=1.0, vt=0.5, vd=0.0)
    return hado.ElectrostaticSolver([species])


def test_langmuir_landau_damping_and_multiple_seeds():
    solver = langmuir_solver()
    wave = hado.Wave(k=0.5)
    result = solver.find_root(wave, 1.1 - 0.002j)
    assert result.converged
    assert result.residual < 1e-10
    assert result.omega.imag < 0.0
    assert result.omega.real == pytest.approx(1.10573, rel=2e-3)

    seeds = solver.search_seeds(
        wave,
        real_guesses=[-1.2, -1.0, 1.0, 1.2],
        imag_guesses=[-0.02, 0.0, 0.02],
    )
    assert len(seeds) >= 2
    assert all(seed.residual < 1e-6 for seed in seeds)
    assert any(seed.omega.real > 0.0 for seed in seeds)
    assert any(seed.omega.real < 0.0 for seed in seeds)
    for i, first in enumerate(seeds):
        for second in seeds[i + 1 :]:
            assert abs(first.omega - second.omega) > 1e-4


def test_muller_secant_and_scipy_newton_agree():
    solver = langmuir_solver()
    wave = hado.Wave(k=0.5)
    roots = [
        solver.find_root(
            wave,
            1.1 - 0.002j,
            options=RootOptions(method=method),
        )
        for method in ("muller", "secant", "newton")
    ]
    assert all(root.converged for root in roots)
    for root in roots[1:]:
        assert root.omega == pytest.approx(roots[0].omega, rel=1e-9, abs=1e-9)
    assert all(root.residual < 1e-10 for root in roots)


def test_normalization_scaling():
    normalized_solver = hado.ElectrostaticSolver(
        [hado.UnmagnetizedKineticES(wp=1.0, vt=0.2)]
    )
    root_normalized = normalized_solver.find_root(hado.Wave(k=0.5), 1.0)
    assert root_normalized.converged

    frequency = 3.0
    velocity = 2.0
    normalization = hado.Normalization(frequency=frequency, velocity=velocity)
    physical_solver = hado.ElectrostaticSolver(
        [hado.UnmagnetizedKineticES(wp=1.0 * frequency, vt=0.2 * velocity)],
        normalization=normalization,
    )
    k_physical = 0.5 * frequency / velocity
    root_physical = physical_solver.find_root(
        hado.Wave(k=k_physical), root_normalized.omega
    )
    assert root_physical.converged
    # Root frequencies are returned in the solver's normalized frequency unit.
    assert root_physical.omega == pytest.approx(
        root_normalized.omega, rel=1e-10, abs=1e-10
    )


def ion_beam_solver():
    mass_ratio = 1836.0
    ne = 1.0
    nb = 0.01
    ni = ne - nb
    wci, wpi, vti = 1.0, 100.0, 0.5
    wcb, wpb, vtb, vdb = 1.0, wpi * np.sqrt(nb / ni), 5.0, 10.0
    wce = -wci * mass_ratio
    wpe = wpi * np.sqrt(mass_ratio / ni)
    vte = 0.5 * np.sqrt(mass_ratio * ni)
    core = hado.MagnetizedKineticEM(wp=wpi, wc=wci, vt=vti, n_max=20)
    beam = hado.MagnetizedKineticEM(wp=wpb, wc=wcb, vt=vtb, vd=vdb, n_max=20)
    electron = hado.MagnetizedKineticEM(wp=wpe, wc=wce, vt=vte, n_max=20)
    return hado.ElectromagneticSolver(
        [electron, core, beam],
        names=["electron", "core ion", "beam ion"],
        c=wpi / wci,
        root_options=RootOptions(abs_tol=1e-13, rel_tol=1e-13),
    )


def test_ion_beam_instability_seed_and_branch_tracing():
    solver = ion_beam_solver()
    wave = hado.Wave(k=0.1, theta_deg=0.1)
    seeds = solver.search_seeds(
        wave, real_guesses=[0.1209019], imag_guesses=[0.0884364]
    )
    assert len(seeds) == 1
    seed = seeds[0]
    assert seed.omega == pytest.approx(0.1209018931 + 0.0884364088j, rel=2e-6, abs=2e-6)
    assert seed.residual < 1e-10

    branch_k = solver.trace(seed, "k", np.linspace(0.02, 0.5, 25))
    assert len(branch_k) == 25
    assert np.all(branch_k.converged)
    assert np.all(branch_k.residual < 1e-8)
    assert np.max(branch_k.omega_imag) > 0.05

    branch_theta = solver.trace(seed, "theta_deg", np.arange(0.1, 89.6, 2.0))
    assert len(branch_theta) == 45
    assert np.all(branch_theta.converged)
    assert np.all(branch_theta.residual < 1e-8)


def electron_anisotropy_solver():
    mass_ratio = 1836.0
    c = 1.0
    temperature_ratio = 4.67
    s = 4.0
    beta_para = 0.01
    wpe = 1.0
    wce = -wpe / s
    vea = np.sqrt(beta_para / 2.0) / s * c
    vee = vea * np.sqrt(temperature_ratio)
    wpi = wpe / np.sqrt(mass_ratio)
    wci = -wce / mass_ratio
    via = vea / np.sqrt(mass_ratio)
    vie = via
    electron = hado.MagnetizedAnisotropicKineticEM(
        wp=wpe, wc=wce, vt_para=vea, vt_perp=vee, n_max=20
    )
    ion = hado.MagnetizedAnisotropicKineticEM(
        wp=wpi, wc=wci, vt_para=via, vt_perp=vie, n_max=20
    )
    return hado.ElectromagneticSolver(
        [electron, ion],
        c=c,
        root_options=RootOptions(abs_tol=1e-14, rel_tol=1e-14),
    )


def test_electron_anisotropy_instability_seed_and_branch_tracing():
    solver = electron_anisotropy_solver()
    wave = hado.Wave(k=1.1, theta_deg=5.0)
    seeds = solver.search_seeds(wave, real_guesses=[0.12], imag_guesses=[0.0])
    assert len(seeds) == 1
    seed = seeds[0]
    assert seed.omega == pytest.approx(0.1395393565 + 7.5221e-8j, rel=2e-6, abs=1e-6)

    branch_theta = solver.trace(seed, "theta_deg", np.arange(0.0, 61.0, 2.0))
    assert len(branch_theta) == 31
    assert np.all(branch_theta.converged)
    assert np.all(branch_theta.residual < 1e-9)
    # theta = 0 uses the isotropic parallel-limit formula automatically.
    assert branch_theta.parameter == "theta_deg"
    assert branch_theta.values[0] == 0.0

    parallel_seed = hado.Seed(
        omega=branch_theta.omega[0],
        wave=hado.Wave(k=seed.wave.k, theta_deg=0.0),
        residual=branch_theta.residual[0],
    )
    branch_k = solver.trace(parallel_seed, "k", np.linspace(1.0, 2.0, 11))
    assert np.all(branch_k.converged)


def test_trace_ordering_single_point_and_validation(tmp_path):
    solver = langmuir_solver()
    seed = solver.search_seeds(hado.Wave(0.5), [1.0], [-0.02])[0]

    ascending = solver.trace(seed, "k", [0.3, 0.4, 0.5, 0.6])
    assert np.all(ascending.converged)
    descending = solver.trace(seed, "k", [0.6, 0.5, 0.4, 0.3])
    assert np.all(descending.converged)
    assert descending.values == pytest.approx([0.6, 0.5, 0.4, 0.3])
    assert descending.omega == pytest.approx(ascending.omega[::-1])

    single = solver.trace(seed, "k", [0.5])
    assert len(single) == 1
    assert single.converged[0]

    with pytest.raises(ValueError):
        solver.trace(seed, "k", [0.3, 0.5, 0.4])
    with pytest.raises(ValueError):
        solver.trace(seed, "theta", [0.0, 1.0])
    with pytest.raises(ValueError):
        solver.trace(seed, "k", [])

    output_path = tmp_path / "branch.dat"
    ascending.write_ascii(output_path, title="Langmuir")
    text = output_path.read_text(encoding="utf-8")
    assert "Langmuir" in text
    assert text.count("\n") >= len(ascending) + 4


def test_electrostatic_tensor_dispersion_identity():
    species = hado.MagnetizedKineticEM(wp=1.0, wc=-0.7, vt=0.2, vd=0.05, n_max=8)
    solver = hado.ElectrostaticSolver([species])
    wave = hado.Wave(k=0.8, theta_deg=35.0)
    z = 1.1 + 0.05j
    normalized_wave = wave.normalized(solver.normalization)
    tensor = species.prepare(normalized_wave, solver.normalization)(z)
    k_hat = normalized_wave.k_hat
    expected = z**2 + k_hat @ tensor @ k_hat
    assert solver.dispersion(wave, z) == pytest.approx(expected, rel=1e-13, abs=1e-13)


def test_electromagnetic_dispersion_tensor_identity():
    species = hado.MagnetizedColdEM(wp=1.0, wc=-0.6, vd=0.1)
    c = 2.0
    solver = hado.ElectromagneticSolver([species], c=c)
    wave = hado.Wave(k=0.7, theta_deg=40.0)
    z = 1.2 + 0.03j
    normalized_wave = wave.normalized(solver.normalization)
    total = z**2 * np.eye(3) + species.prepare(normalized_wave, solver.normalization)(z)
    kx = normalized_wave.k_perp
    kz = normalized_wave.k_para
    projection = np.array(
        [[kz**2, 0.0, -kx * kz], [0.0, kx**2 + kz**2, 0.0], [-kx * kz, 0.0, kx**2]]
    )
    expected = total - c**2 * projection
    actual = solver.dispersion_tensor(wave, z)
    assert actual == pytest.approx(expected, rel=1e-13, abs=1e-13)
    expected_residual = np.linalg.det(expected) / c**6
    assert solver.dispersion(wave, z) == pytest.approx(
        expected_residual, rel=1e-12, abs=1e-12
    )


def test_solver_validation_and_root_options():
    scalar = hado.UnmagnetizedKineticES(wp=1.0, vt=0.2)
    tensor = hado.MagnetizedColdEM(wp=1.0, wc=-1.0)
    with pytest.raises(ValueError):
        hado.ElectrostaticSolver([])
    with pytest.raises(ValueError):
        hado.ElectrostaticSolver([scalar, tensor])
    with pytest.raises(ValueError):
        hado.ElectromagneticSolver([scalar])
    with pytest.raises(ValueError):
        hado.ParallelElectromagneticSolver([tensor])
    with pytest.raises(ValueError):
        hado.ElectrostaticSolver([scalar], c=0.0)
    with pytest.raises(ValueError):
        hado.ElectrostaticSolver([scalar], names=["too", "many"])
    with pytest.raises(ValueError):
        hado.ParallelElectromagneticSolver(
            [hado.ParallelColdEM(wp=1.0, wc=-1.0)]
        ).prepare(hado.Wave(k=0.5, theta_deg=30.0))
    with pytest.raises(ValueError):
        RootOptions(method="bad")
    with pytest.raises(ValueError):
        RootOptions(max_iter=0)
    with pytest.raises(ValueError):
        RootOptions(abs_tol=0.0)


def test_polarization_definition_and_branch_diagnostic():
    right = hado.polarization_from_electric_field([1.0, 1.0j, 0.0], 1.0)
    left = hado.polarization_from_electric_field([1.0, -1.0j, 0.0], 1.0)
    flipped = hado.polarization_from_electric_field([1.0, 1.0j, 0.0], -1.0)
    linear = hado.polarization_from_electric_field([1.0, 1.0, 0.0], 1.0)
    undefined = hado.polarization_from_electric_field([0.0, 1.0, 0.0], 1.0)
    assert right == pytest.approx(1.0)
    assert left == pytest.approx(-1.0)
    assert flipped == pytest.approx(-1.0)
    assert linear.real == pytest.approx(0.0)
    assert np.isnan(undefined.real)

    batch = hado.polarization_from_electric_field(
        np.array([[1.0, 1.0j, 0.0], [1.0, -1.0j, 0.0]]),
        np.array([1.0, 1.0]),
    )
    assert batch == pytest.approx([1.0, -1.0])

    solver = hado.ElectromagneticSolver(
        [hado.MagnetizedColdEM(wp=1.0, wc=-1.0)],
        c=10.0,
    )
    wave = hado.Wave(k=0.2, theta_deg=0.0)
    root = solver.find_root(wave, 0.8)
    assert root.converged
    field = solver.electric_field(wave, root.omega)
    assert np.linalg.norm(field) == pytest.approx(1.0)
    tensor = solver.prepare(wave).dispersion_tensor(root.omega)
    assert np.linalg.norm(tensor @ field) < 1.0e-4
    assert solver.polarization(wave, root.omega) == pytest.approx(1.0)

    seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
    branch = solver.trace(seed, "k", [0.15, 0.2, 0.25])
    assert np.all(branch.converged)
    polarization = solver.branch_polarization(branch)
    assert polarization == pytest.approx(np.ones(3))
    assert branch.wave_at(1) == wave

    electrostatic = hado.ElectrostaticSolver(
        [hado.UnmagnetizedKineticES(wp=1.0, vt=0.5)]
    )
    with pytest.raises(NotImplementedError):
        electrostatic.polarization(hado.Wave(k=0.5), 1.1)
