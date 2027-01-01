# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo>=0.10",
#     "matplotlib>=3.7",
#     "hado @ https://amanotk.github.io/hado/assets/wheels/hado-0.1.0-py3-none-any.whl",
# ]
# ///

"""Interactive HADO plasma dispersion explorer.

Run with marimo:

    uv run marimo edit notebooks/explorer.py
    uv run marimo run notebooks/explorer.py

Run non-interactively with defaults:

    uv run notebooks/explorer.py

The PEP 723 metadata lets sandboxed environments, including molab, install
HADO and the notebook dependencies automatically. The wheel is hosted on the
documentation site for WebAssembly/Pyodide compatibility; once HADO is
published on PyPI, the URL dependency can be replaced by ``hado>=0.1.0``.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    import hado

    return hado, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        "# HADO dispersion explorer\n\n"
        "Solve a linear plasma dispersion relation, inspect the root, and "
        "trace the corresponding branch in `k` or propagation angle "
        "`theta_deg`. Electromagnetic cases also show the electric-field "
        "polarization. Frequencies are returned in the solver's normalized "
        "frequency unit."
    )
    return


@app.cell
def _(hado, np):
    def build_case(name):
        if name == "Langmuir damping":
            solver = hado.ElectrostaticSolver(
                [hado.UnmagnetizedKineticES(wp=1.0, vt=0.5, vd=0.0)]
            )
            return {
                "solver": solver,
                "k": 0.5,
                "theta": 0.0,
                "guess": 1.1 - 0.002j,
                "branch_parameter": "k",
                "ranges": {
                    "k": (0.2, 0.8, 61),
                    "theta_deg": (0.0, 60.0, 31),
                },
            }

        if name == "Ion beam instability":
            mass_ratio = 1836.0
            ne = 1.0
            nb = 0.01
            ni = ne - nb
            wci, wpi, vti = 1.0, 100.0, 0.5
            wcb, wpb, vtb, vdb = 1.0, wpi * np.sqrt(nb / ni), 5.0, 10.0
            wce = -wci * mass_ratio
            wpe = wpi * np.sqrt(mass_ratio / ni)
            vte = 0.5 * np.sqrt(mass_ratio * ni)
            solver = hado.ElectromagneticSolver(
                [
                    hado.MagnetizedKineticEM(wp=wpe, wc=wce, vt=vte, n_max=20),
                    hado.MagnetizedKineticEM(wp=wpi, wc=wci, vt=vti, n_max=20),
                    hado.MagnetizedKineticEM(wp=wpb, wc=wcb, vt=vtb, vd=vdb, n_max=20),
                ],
                names=["electron", "core ion", "beam ion"],
                c=wpi / wci,
                root_options=hado.RootOptions(abs_tol=1e-13, rel_tol=1e-13),
            )
            return {
                "solver": solver,
                "k": 0.1,
                "theta": 0.1,
                "guess": 0.1209019 + 0.0884364j,
                "branch_parameter": "k",
                "ranges": {
                    "k": (0.02, 0.5, 25),
                    "theta_deg": (0.1, 89.5, 30),
                },
            }

        if name == "Standard bi-Maxwellian":
            mass_ratio = 1836.0
            c = 1.0
            anisotropy = 4.67
            s = 4.0
            beta_para = 0.01
            wpe = 1.0
            wce = -wpe / s
            vea = np.sqrt(beta_para / 2.0) / s * c
            vee = vea * np.sqrt(anisotropy)
            wpi = wpe / np.sqrt(mass_ratio)
            wci = -wce / mass_ratio
            via = vea / np.sqrt(mass_ratio)
            vie = via
            solver = hado.ElectromagneticSolver(
                [
                    hado.MagnetizedAnisotropicKineticEM(
                        wp=wpe, wc=wce, vt_para=vea, vt_perp=vee, n_max=20
                    ),
                    hado.MagnetizedAnisotropicKineticEM(
                        wp=wpi, wc=wci, vt_para=via, vt_perp=vie, n_max=20
                    ),
                ],
                c=c,
                root_options=hado.RootOptions(abs_tol=1e-14, rel_tol=1e-14),
            )
            return {
                "solver": solver,
                "k": 1.1,
                "theta": 5.0,
                "guess": 0.12 + 0.0j,
                "branch_parameter": "theta_deg",
                "ranges": {
                    "k": (1.0, 2.0, 21),
                    "theta_deg": (0.0, 60.0, 31),
                },
            }

        raise ValueError(f"unknown preset: {name}")

    preset_names = [
        "Standard bi-Maxwellian",
        "Langmuir damping",
        "Ion beam instability",
    ]
    return build_case, preset_names


@app.cell
def _(mo, preset_names):
    preset = mo.ui.dropdown(
        options=preset_names,
        value=preset_names[0],
        label="Physics example",
    )
    preset
    return (preset,)


@app.cell
def _(build_case, preset):
    case = build_case(preset.value)
    return (case,)


@app.cell
def _(case, mo):
    k_widget = mo.ui.number(value=case["k"], label="k", step=0.01, full_width=True)
    theta_widget = mo.ui.number(
        value=case["theta"], label="theta_deg", step=0.1, full_width=True
    )
    guess_re = mo.ui.number(
        value=float(case["guess"].real),
        label="Re(guess omega)",
        step=0.001,
        full_width=True,
    )
    guess_im = mo.ui.number(
        value=float(case["guess"].imag),
        label="Im(guess omega)",
        step=0.001,
        full_width=True,
    )
    branch_parameter = mo.ui.dropdown(
        options=["k", "theta_deg"],
        value=case["branch_parameter"],
        label="Trace parameter",
    )
    return branch_parameter, guess_im, guess_re, k_widget, theta_widget


@app.cell
def _(branch_parameter, case, mo):
    start, stop, points = case["ranges"][branch_parameter.value]
    trace_start = mo.ui.number(
        value=start, label="Trace start", step=0.01, full_width=True
    )
    trace_stop = mo.ui.number(
        value=stop, label="Trace stop", step=0.01, full_width=True
    )
    trace_points = mo.ui.number(
        value=points,
        label="Trace points",
        start=2,
        stop=200,
        step=1,
        full_width=True,
    )
    return trace_points, trace_start, trace_stop


@app.cell
def _(
    branch_parameter,
    guess_im,
    guess_re,
    k_widget,
    mo,
    preset,
    trace_points,
    trace_start,
    trace_stop,
    theta_widget,
):
    run_button = mo.ui.run_button(label="Solve and trace")
    controls = mo.vstack(
        [
            mo.md("## Controls"),
            preset,
            mo.hstack([k_widget, theta_widget]),
            mo.hstack([guess_re, guess_im]),
            branch_parameter,
            mo.hstack([trace_start, trace_stop, trace_points]),
            run_button,
        ],
        align="stretch",
    )
    controls
    return controls, run_button


@app.cell
def _(
    branch_parameter,
    case,
    guess_im,
    guess_re,
    hado,
    k_widget,
    mo,
    np,
    plt,
    run_button,
    theta_widget,
    trace_points,
    trace_start,
    trace_stop,
):
    is_script_mode = mo.app_meta().mode == "script"

    if is_script_mode or run_button.value:
        wave = hado.Wave(
            k=float(k_widget.value),
            theta_deg=float(theta_widget.value),
        )
        guess = complex(float(guess_re.value), float(guess_im.value))
        root = case["solver"].find_root(wave, guess)

        if root.converged:
            parameter = branch_parameter.value
            values = np.linspace(
                float(trace_start.value),
                float(trace_stop.value),
                int(trace_points.value),
            )
            seed = hado.Seed(root.omega, wave, root.residual, root.iterations)
            branch = case["solver"].trace(seed, parameter, values)
            has_polarization = isinstance(case["solver"], hado.ElectromagneticSolver)

            ncols = 3 if has_polarization else 2
            fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
            axes[0].plot(branch.values, branch.omega_real, color="tab:blue", lw=1.8)
            axes[0].set_xlabel(parameter)
            axes[0].set_ylabel(r"Re($\omega$)")
            axes[0].set_title("Real frequency")
            axes[0].grid(alpha=0.25)

            axes[1].plot(branch.values, branch.omega_imag, color="tab:red", lw=1.8)
            axes[1].axhline(0.0, color="black", lw=0.8)
            axes[1].set_xlabel(parameter)
            axes[1].set_ylabel(r"Im($\omega$)")
            axes[1].set_title("Growth / damping rate")
            axes[1].grid(alpha=0.25)

            polarization_text = ""
            if has_polarization:
                polarization = case["solver"].branch_polarization(branch)
                root_polarization = case["solver"].polarization(wave, root.omega)
                axes[2].plot(
                    branch.values,
                    polarization.real,
                    color="tab:green",
                    lw=1.8,
                )
                axes[2].axhline(0.0, color="black", lw=0.8)
                axes[2].axhline(1.0, color="gray", lw=0.6, ls="--")
                axes[2].axhline(-1.0, color="gray", lw=0.6, ls="--")
                axes[2].set_ylim(-1.1, 1.1)
                axes[2].set_xlabel(parameter)
                axes[2].set_ylabel(r"Re($P$)")
                axes[2].set_title("Polarization (right + / left -)")
                axes[2].grid(alpha=0.25)
                polarization_text = (
                    f"\n\n**Polarization:** `P = {root_polarization.real:+.6g} "
                    f"{root_polarization.imag:+.6g}j`"
                )
            fig.tight_layout()

            output = mo.vstack(
                [
                    mo.md(
                        f"""
                        **Root:** `{root.omega.real:.8g} {root.omega.imag:+.8g}j`

                        **Residual:** `{root.residual:.3e}`  
                        **Branch points converged:** `{branch.converged.sum()} / {len(branch)}`{polarization_text}
                        """
                    ),
                    fig,
                ]
            )
        else:
            output = mo.md(f"Root search did not converge: {root.message}")
    else:
        output = mo.md(
            "Choose a physics example and parameters, then click **Solve and trace**."
        )

    output
    return


if __name__ == "__main__":
    app.run()
