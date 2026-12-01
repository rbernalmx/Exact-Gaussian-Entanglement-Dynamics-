"""Generate every figure used by the revised manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from oscillator_entanglement import (
    ModelParameters,
    common_stiffness,
    duan_violation_score,
    log_negativity_closed,
    log_negativity_from_covariance,
    optimized_duan_ratio,
    physical_covariance,
    solve_dynamics,
    squeeze_coordinates,
    target_entanglement,
)
from extend_figures import figure_angle_mechanism, figure_control_combined


COLORS = {"slow": "#3b82f6", "resonant": "#dc2626", "fast": "#059669"}


def save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def figure_dynamics(out: Path) -> None:
    regimes = [(0.20, "slow"), (2.00, "resonant"), (8.00, "fast")]
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.3), sharex="col")
    for row, (nu, label) in enumerate(regimes):
        p = ModelParameters(epsilon=0.25, drive_nu=nu, coupling=0.12)
        t_end = 40.0 if label != "fast" else 20.0
        d = solve_dynamics(p, (0.0, t_end), n_points=3001)
        axes[row, 0].plot(d.t, d.rho_plus, color="#1d4ed8", lw=1.4, label=r"$\rho_+$")
        axes[row, 0].plot(d.t, d.rho_minus, color="#b91c1c", lw=1.2, ls="--", label=r"$\rho_-$")
        axes[row, 0].set_ylabel(label + "\n" + r"$\rho_\pm$")
        axes[row, 0].grid(alpha=0.25)
        en = log_negativity_closed(d)
        axes[row, 1].plot(d.t, en, color=COLORS[label], lw=1.5)
        axes[row, 1].set_ylabel(r"$E_{\mathcal{N}}$")
        axes[row, 1].grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, ncol=2, loc="upper right")
    axes[-1, 0].set_xlabel(r"$\omega_0 t$")
    axes[-1, 1].set_xlabel(r"$\omega_0 t$")
    axes[0, 0].set_title("Ermakov amplitudes")
    axes[0, 1].set_title("Logarithmic negativity")
    fig.suptitle("Separable initial state: slow, resonant, and fast stiffness modulation", y=1.01)
    fig.tight_layout()
    save(fig, out, "fig_dynamics_regimes")


def figure_baselines(out: Path) -> None:
    p_drive = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    p_static = ModelParameters(epsilon=0.0, drive_nu=2.0, coupling=0.12)
    t_end = 30.0
    d_drive = solve_dynamics(p_drive, (0, t_end), n_points=2501, preparation="physical_product")
    d_static = solve_dynamics(p_static, (0, t_end), n_points=2501, preparation="physical_product")
    d_ground = solve_dynamics(p_drive, (0, t_end), n_points=2501, preparation="coupled_ground")
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.plot(d_drive.t, log_negativity_closed(d_drive), lw=1.7, label="Driven, separable input")
    ax.plot(d_static.t, log_negativity_closed(d_static), lw=1.4, ls="--", label="Static, separable input")
    ax.plot(d_ground.t, log_negativity_closed(d_ground), lw=1.2, ls=":", label="Driven, coupled-ground input")
    ax.set(xlabel=r"$\omega_0 t$", ylabel=r"$E_{\mathcal{N}}$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.set_title("Initial-state choice and the meaning of entanglement generation")
    fig.tight_layout()
    save(fig, out, "fig_initial_state_baselines")


def figure_control(out: Path) -> dict[str, float]:
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    target = 4.0 * np.pi / p.drive_nu
    xis = np.geomspace(0.35, 2.85, 181)
    ent = np.array([target_entanglement(p, target, x) for x in xis])
    result = minimize_scalar(
        lambda log_x: target_entanglement(p, target, float(np.exp(log_x))),
        bounds=(np.log(xis.min()), np.log(xis.max())),
        method="bounded",
        options={"xatol": 1e-7},
    )
    xi_min = float(np.exp(result.x))
    en_min = float(result.fun)
    xi_max = float(xis[np.argmax(ent)])
    en_max = float(np.max(ent))

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.semilogx(xis, ent, color="#7c3aed", lw=1.8)
    ax.scatter([xi_min], [en_min], color="#111827", zorder=3, label=rf"minimum: $\xi={xi_min:.3f}$")
    ax.scatter([xi_max], [en_max], color="#dc2626", zorder=3, label=rf"largest in range: $\xi={xi_max:.2f}$")
    ax.axvline(1.0, color="#6b7280", lw=1.0, ls="--", label=r"unsqueezed input $\xi=1$")
    ax.set(xlabel=r"initial width factor $\xi$", ylabel=rf"$E_{{\mathcal{{N}}}}(T)$, $T={target:.2f}/\omega_0$")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Initial-width control landscape for a separable input")
    fig.tight_layout()
    save(fig, out, "fig_control_landscape")
    return {"target": target, "xi_min": xi_min, "en_min": en_min, "xi_max": xi_max, "en_max": en_max}


def figure_measures(out: Path) -> None:
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    d = solve_dynamics(p, (0, 30), n_points=2501)
    en = log_negativity_closed(d)
    ratio = optimized_duan_ratio(d)
    score = duan_violation_score(d)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
    axes[0].plot(d.t, en, color="#1d4ed8", label=r"$E_{\mathcal{N}}$")
    axes[0].plot(d.t, score, color="#ea580c", ls="--", label=r"$W_D=1-\mathcal{D}_{\mathrm{opt}}/\mathcal{D}_{\mathrm{sep}}$")
    axes[0].set(xlabel=r"$\omega_0t$", ylabel="diagnostic value")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].scatter(en[::12], ratio[::12], s=9, alpha=0.65, color="#0f766e", label="numerics")
    xx = np.linspace(0, en.max(), 200)
    axes[1].plot(xx, np.exp(-xx), color="#111827", lw=1.3, label=r"$e^{-E_{\mathcal{N}}}$")
    axes[1].axhline(1, color="#6b7280", ls=":")
    axes[1].set(xlabel=r"$E_{\mathcal{N}}$", ylabel=r"$\mathcal{D}_{\mathrm{opt}}/\mathcal{D}_{\mathrm{sep}}$")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Logarithmic negativity and the optimized Duan witness")
    fig.tight_layout()
    save(fig, out, "fig_entanglement_measures")


def figure_su11(out: Path) -> None:
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    d = solve_dynamics(p, (0, 18), n_points=1801, xi=1.4)
    rp, tp = squeeze_coordinates(d.rho_plus, d.rhodot_plus, p.omega0)
    rm, tm = squeeze_coordinates(d.rho_minus, d.rhodot_minus, p.omega0)
    zp = np.tanh(rp) * np.exp(2j * tp)
    zm = np.tanh(rm) * np.exp(2j * tm)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    circle = plt.Circle((0, 0), 1, fill=False, color="#9ca3af", lw=1)
    ax.add_patch(circle)
    ax.plot(zp.real, zp.imag, color="#1d4ed8", lw=1.4, label=r"$+$ mode")
    ax.plot(zm.real, zm.imag, color="#b91c1c", lw=1.4, ls="--", label=r"$-$ mode")
    ax.scatter([zp.real[-1], zm.real[-1]], [zp.imag[-1], zm.imag[-1]], c=["#1d4ed8", "#b91c1c"], s=24)
    ax.set(xlim=(-1.02, 1.02), ylim=(-1.02, 1.02), xlabel=r"$\Re z$", ylabel=r"$\Im z$")
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    ax.set_title(r"SU(1,1) disk trajectories, $z=\tanh r\,e^{2i\theta}$")
    fig.tight_layout()
    save(fig, out, "fig_su11_disk")


def validate() -> dict[str, float]:
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    d = solve_dynamics(p, (0, 25), n_points=2001)
    cov = physical_covariance(d)
    en_closed = log_negativity_closed(d)
    en_general = log_negativity_from_covariance(cov, p.hbar)
    det_modes = []
    for i in (0, len(d.t) // 2, -1):
        det_modes.append(np.linalg.det(cov[i]))
    max_err = float(np.max(np.abs(en_closed - en_general)))
    purity_det_err = float(np.max(np.abs(np.asarray(det_modes) - (p.hbar / 2) ** 4)))
    initial_en = float(en_closed[0])
    duan_relation = float(np.max(np.abs(optimized_duan_ratio(d) - np.exp(-en_closed))))
    if max_err > 2e-6 or initial_en > 2e-7 or duan_relation > 2e-10 or purity_det_err > 2e-8:
        raise AssertionError((max_err, initial_en, duan_relation, purity_det_err))
    return {
        "max_closed_vs_cm_error": max_err,
        "initial_product_entanglement": initial_en,
        "max_duan_relation_error": duan_relation,
        "global_purity_determinant_error": purity_det_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure_dynamics(args.output)
    figure_baselines(args.output)
    control = figure_control_combined(args.output)
    angle_representative = figure_angle_mechanism(args.output)
    figure_measures(args.output)
    figure_su11(args.output)
    checks = validate()
    print("CONTROL", control)
    print("ANGLE_REPRESENTATIVE", angle_representative)
    print("VALIDATION", checks)


if __name__ == "__main__":
    main()
