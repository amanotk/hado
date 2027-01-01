"""Generate visual validation plots for sample HADO dispersion solutions."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hado

OUTPUT_DIR = Path(__file__).resolve().parent / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    }
)


def save(fig: plt.Figure, name: str) -> Path:
    path = OUTPUT_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def make_langmuir_plot() -> Path:
    solver = hado.ElectrostaticSolver(
        [hado.UnmagnetizedKineticES(wp=1.0, vt=0.5, vd=0.0)]
    )
    seed = solver.search_seeds(hado.Wave(k=0.5), [1.1], [-0.002])[0]
    k_values = np.linspace(0.2, 0.8, 61)
    branch = solver.trace(seed, "k", k_values)
    if not np.all(branch.converged):
        raise RuntimeError("Langmuir branch did not converge at every point")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    axes[0].plot(branch.values, branch.omega_real, color="tab:blue", lw=2)
    axes[0].set_xlabel(r"$k\,\lambda_D$ / normalized $k$")
    axes[0].set_ylabel(r"$\mathrm{Re}(\omega/\omega_0)$")
    axes[0].set_title("Langmuir wave: real frequency")
    axes[0].grid(True)

    axes[1].plot(branch.values, branch.omega_imag, color="tab:red", lw=2)
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel(r"$k\,\lambda_D$ / normalized $k$")
    axes[1].set_ylabel(r"$\mathrm{Im}(\omega/\omega_0)$")
    axes[1].set_title("Langmuir wave: Landau damping")
    axes[1].grid(True)

    fig.suptitle(
        "Unmagnetized kinetic electrostatic plasma ($v_t=0.5$, $\\omega_p=1$)",
        y=1.02,
    )
    return save(fig, "sample_langmuir_landau.png")


def make_ion_beam_plot() -> Path:
    mass_ratio = 1836.0
    ne = 1.0
    nb = 0.01
    ni = ne - nb
    wci, wpi, vti = 1.0, 100.0, 0.5
    wcb, wpb, vtb, vdb = 1.0, wpi * np.sqrt(nb / ni), 5.0, 10.0
    wce = -wci * mass_ratio
    wpe = wpi * np.sqrt(mass_ratio / ni)
    vte = 0.5 * np.sqrt(mass_ratio * ni)
    core = hado.MagnetizedKineticEM(wp=wpi, wc=wci, vt=vti, n_max=30)
    beam = hado.MagnetizedKineticEM(wp=wpb, wc=wcb, vt=vtb, vd=vdb, n_max=30)
    electron = hado.MagnetizedKineticEM(wp=wpe, wc=wce, vt=vte, n_max=30)
    solver = hado.ElectromagneticSolver(
        [electron, core, beam],
        names=["electron", "core ion", "beam ion"],
        c=wpi / wci,
        root_options=hado.RootOptions(abs_tol=1e-13, rel_tol=1e-13),
    )
    seed = solver.search_seeds(
        hado.Wave(k=0.1, theta_deg=0.1),
        [0.1209019],
        [0.0884364],
    )[0]
    branch_k = solver.trace(seed, "k", np.linspace(0.02, 0.5, 49))
    branch_theta = solver.trace(seed, "theta_deg", np.linspace(0.1, 89.5, 45))
    if not (np.all(branch_k.converged) and np.all(branch_theta.converged)):
        raise RuntimeError("Ion-beam branch did not converge at every point")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    axes[0, 0].plot(branch_k.values, branch_k.omega_real, color="tab:blue", lw=2)
    axes[0, 0].set_xlabel(r"normalized $k$")
    axes[0, 0].set_ylabel(r"$\mathrm{Re}(\omega/\omega_0)$")
    axes[0, 0].set_title(r"Branch vs $k$ ($\theta=0.1^\circ$)")
    axes[0, 0].grid(True)

    axes[0, 1].plot(branch_k.values, branch_k.omega_imag, color="tab:red", lw=2)
    axes[0, 1].axhline(0.0, color="black", lw=0.8)
    axes[0, 1].set_xlabel(r"normalized $k$")
    axes[0, 1].set_ylabel(r"$\mathrm{Im}(\omega/\omega_0)$")
    axes[0, 1].set_title(r"Growth rate vs $k$ ($\theta=0.1^\circ$)")
    axes[0, 1].grid(True)

    axes[1, 0].plot(
        branch_theta.values, branch_theta.omega_real, color="tab:blue", lw=2
    )
    axes[1, 0].set_xlabel(r"$\theta$ [deg]")
    axes[1, 0].set_ylabel(r"$\mathrm{Re}(\omega/\omega_0)$")
    axes[1, 0].set_title(r"Branch vs $\theta$ ($k=0.1$)")
    axes[1, 0].grid(True)

    axes[1, 1].plot(branch_theta.values, branch_theta.omega_imag, color="tab:red", lw=2)
    axes[1, 1].axhline(0.0, color="black", lw=0.8)
    axes[1, 1].set_xlabel(r"$\theta$ [deg]")
    axes[1, 1].set_ylabel(r"$\mathrm{Im}(\omega/\omega_0)$")
    axes[1, 1].set_title(r"Growth rate vs $\theta$ ($k=0.1$)")
    axes[1, 1].grid(True)

    fig.suptitle(
        "Electromagnetic ion-beam instability (electron + core ion + beam ion)",
        y=0.995,
    )
    fig.tight_layout()
    return save(fig, "sample_ion_beam_instability.png")


def make_anisotropy_plot() -> Path:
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
    solver = hado.ElectromagneticSolver(
        [electron, ion],
        c=c,
        root_options=hado.RootOptions(abs_tol=1e-14, rel_tol=1e-14),
    )
    seed = solver.search_seeds(hado.Wave(k=1.1, theta_deg=5.0), [0.12], [0.0])[0]
    theta_values = np.arange(0.0, 61.0, 1.0)
    branch_theta = solver.trace(seed, "theta_deg", theta_values)
    if not np.all(branch_theta.converged):
        raise RuntimeError("Anisotropy theta branch did not converge")

    angles = [0.0, 20.0, 40.0]
    k_grid = np.arange(1.0, 5.0, 0.05)
    branches_k = {}
    for angle in angles:
        index = int(np.argmin(np.abs(branch_theta.values - angle)))
        angle_seed = hado.Seed(
            omega=branch_theta.omega[index],
            wave=hado.Wave(k=1.1, theta_deg=float(angle)),
            residual=branch_theta.residual[index],
            iterations=int(branch_theta.iterations[index]),
        )
        branch = solver.trace(angle_seed, "k", k_grid)
        if not np.all(branch.converged):
            raise RuntimeError(f"Anisotropy k branch failed at theta={angle}")
        branches_k[angle] = branch

    # A branch at k=2.5 shows the oblique instability window more clearly.
    branch_parallel = branches_k[0.0]
    k_index = int(np.argmin(np.abs(branch_parallel.values - 2.5)))
    oblique_seed = hado.Seed(
        omega=branch_parallel.omega[k_index],
        wave=hado.Wave(k=float(branch_parallel.values[k_index]), theta_deg=0.0),
        residual=branch_parallel.residual[k_index],
        iterations=int(branch_parallel.iterations[k_index]),
    )
    branch_oblique = solver.trace(oblique_seed, "theta_deg", np.arange(0.0, 61.0, 1.0))
    if not np.all(branch_oblique.converged):
        raise RuntimeError("Anisotropy oblique branch did not converge")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    axes[0, 0].plot(
        branch_oblique.values, branch_oblique.omega_real, color="tab:blue", lw=2
    )
    axes[0, 0].set_xlabel(r"$\theta$ [deg]")
    axes[0, 0].set_ylabel(r"$\mathrm{Re}(\omega/\omega_0)$")
    axes[0, 0].set_title(r"Branch vs $\theta$ ($k=2.5$)")
    axes[0, 0].grid(True)

    axes[0, 1].plot(
        branch_oblique.values, branch_oblique.omega_imag, color="tab:red", lw=2
    )
    axes[0, 1].axhline(0.0, color="black", lw=0.8)
    axes[0, 1].set_xlabel(r"$\theta$ [deg]")
    axes[0, 1].set_ylabel(r"$\mathrm{Im}(\omega/\omega_0)$")
    axes[0, 1].set_title(r"Growth rate vs $\theta$ ($k=2.5$)")
    axes[0, 1].grid(True)

    for angle, color in zip(angles, ["tab:green", "tab:orange", "tab:purple"]):
        branch = branches_k[angle]
        axes[1, 0].plot(
            branch.values,
            branch.omega_real,
            lw=1.8,
            color=color,
            label=rf"$\theta={angle:.0f}^\circ$",
        )
        axes[1, 1].plot(
            branch.values,
            branch.omega_imag,
            lw=1.8,
            color=color,
            label=rf"$\theta={angle:.0f}^\circ$",
        )
    axes[1, 0].set_xlabel(r"normalized $k$")
    axes[1, 0].set_ylabel(r"$\mathrm{Re}(\omega/\omega_0)$")
    axes[1, 0].set_title(r"Branches vs $k$")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].axhline(0.0, color="black", lw=0.8)
    axes[1, 1].set_xlabel(r"normalized $k$")
    axes[1, 1].set_ylabel(r"$\mathrm{Im}(\omega/\omega_0)$")
    axes[1, 1].set_title(r"Growth rates vs $k$")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    fig.suptitle(
        "Electron temperature-anisotropy instability ($T_\\perp/T_\\parallel=4.67$)",
        y=0.995,
    )
    fig.tight_layout()
    return save(fig, "sample_electron_anisotropy.png")


if __name__ == "__main__":
    paths = [
        make_langmuir_plot(),
        make_ion_beam_plot(),
        make_anisotropy_plot(),
    ]
    for path in paths:
        print(path)
