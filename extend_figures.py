"""Additional figures for the revised (AoP) manuscript: 2D chirp control
landscape and the angle-driven entanglement mechanism.  Imports the same
validated engine as generate_figures.py."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from oscillator_entanglement import (ModelParameters, solve_dynamics,
    find_disentangling_point, log_negativity_closed, target_entanglement,
    squeeze_coordinates)

OUT = Path(__file__).resolve().parents[1] / "figures"

def save(fig, name, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out/f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

def figure_control_combined(out=OUT):
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    T = 4*np.pi/p.drive_nu
    # 1D slice chi=0
    xis = np.geomspace(0.35, 2.85, 181)
    ent = np.array([target_entanglement(p, T, x) for x in xis])
    res = minimize_scalar(lambda lx: target_entanglement(p,T,float(np.exp(lx))),
                          bounds=(np.log(xis.min()),np.log(xis.max())),
                          method="bounded", options={"xatol":1e-7})
    xi_min=float(np.exp(res.x)); en_min=float(res.fun)
    xi_max=float(xis[np.argmax(ent)]); en_max=float(ent.max())
    # 2D (xi,chi) grid
    xg = np.linspace(0.4, 2.6, 60); cg = np.linspace(-0.6, 0.6, 55)
    Z = np.empty((cg.size, xg.size))
    for i,c in enumerate(cg):
        for j,x in enumerate(xg):
            Z[i,j] = target_entanglement(p, T, x, chirp=c)
    xstar, cstar, residuals = find_disentangling_point(p, T)
    estar = target_entanglement(p, T, xstar, chirp=cstar)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax=axes[0]
    ax.semilogx(xis, ent, color="#7c3aed", lw=1.8)
    ax.scatter([xi_min],[en_min], color="#111827", zorder=3, label=rf"minimum $\xi={xi_min:.3f}$")
    ax.scatter([xi_max],[en_max], color="#dc2626", zorder=3, label=rf"boundary $\xi={xi_max:.2f}$")
    ax.axvline(1.0, color="#6b7280", lw=1.0, ls="--", label=r"$\xi=1$")
    ax.set(xlabel=r"initial width factor $\xi$",
           ylabel=rf"$E_{{\mathcal{{N}}}}(T)$, $T=2\pi/\omega_0$")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)
    ax.set_title(r"(a) width control ($\chi=0$)")
    ax=axes[1]
    pcm=ax.pcolormesh(xg, cg, Z, shading="auto", cmap="viridis")
    ax.contour(xg, cg, Z, levels=8, colors="white", linewidths=0.5, alpha=0.6)
    ax.scatter([xstar],[cstar], marker="*", s=115, color="#ffffff",
               edgecolor="k", zorder=4,
               label=rf"exact match $(\xi_*,\chi_*)=({xstar:.3f},{cstar:.3f})$")
    ax.scatter([1.0],[0.0], marker="x", color="#ff4d4d", s=60, zorder=4, label=r"$(\xi,\chi)=(1,0)$")
    ax.set(xlabel=r"initial width factor $\xi$", ylabel=r"initial chirp $\chi=\rho\dot\rho$")
    ax.set_title(r"(b) width$\,+\,$chirp control")
    fig.colorbar(pcm, ax=ax, label=r"$E_{\mathcal{N}}(T;\xi,\chi)$")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig,"fig_control_landscape",out)
    return dict(xi_min=xi_min,en_min=en_min,xi_max=xi_max,en_max=en_max,
                xi_star=xstar,chirp_star=cstar,en_star=estar,
                residual_inf=float(np.linalg.norm(residuals, ord=np.inf)))

def figure_angle_mechanism(out=OUT):
    p = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    d = solve_dynamics(p,(0,16),n_points=4000,xi=1.4)
    rp,tp = squeeze_coordinates(d.rho_plus,d.rhodot_plus,p.omega0)
    rm,tm = squeeze_coordinates(d.rho_minus,d.rhodot_minus,p.omega0)
    en = log_negativity_closed(d)
    en_mag = np.abs(rp-rm)                      # aligned-axes (magnitude-only) prediction
    dtheta = ((tp-tm)+np.pi/2)%np.pi-np.pi/2
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))
    ax=axes[0]
    ax.plot(d.t, en, color="#1d4ed8", lw=1.7, label=r"$E_{\mathcal{N}}$ (full)")
    ax.plot(d.t, en_mag, color="#059669", lw=1.5, ls="--",
            label=r"$|r_+-r_-|$ (magnitude only)")
    ax.fill_between(d.t, en_mag, en, color="#f59e0b", alpha=0.25, label="angle contribution")
    ax.set(xlabel=r"$\omega_0 t$", ylabel="entanglement")
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)
    ax.set_title("(a) magnitude vs. angle contribution")
    ax=axes[1]
    l1,=ax.plot(d.t, np.abs(rp-rm), color="#059669", lw=1.5, label=r"$|r_+-r_-|$")
    ax.set_ylabel(r"$|r_+-r_-|$", color="#059669")
    ax.tick_params(axis="y", labelcolor="#059669")
    ax2=ax.twinx()
    l2,=ax2.plot(d.t, 2*np.abs(dtheta), color="#b91c1c", lw=1.5, ls="--",
                 label=r"$2|\theta_+-\theta_-|$")
    ax2.set_ylabel(r"$2|\theta_+-\theta_-|$", color="#b91c1c")
    ax2.tick_params(axis="y", labelcolor="#b91c1c")
    ax.set(xlabel=r"$\omega_0 t$"); ax.grid(alpha=0.25)
    ax.legend(handles=[l1,l2], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("(b) small magnitude gap, growing angle gap")
    fig.tight_layout()
    save(fig,"fig_angle_mechanism",out)
    # report a representative equal-magnitude/large-EN point
    mask=(np.abs(rp-rm)<0.02)&(en>0.5)
    i=np.where(mask)[0]
    rep = None
    if len(i):
        k=i[len(i)//2]; rep=dict(t=float(d.t[k]),rp=float(rp[k]),rm=float(rm[k]),
            dr=float(abs(rp[k]-rm[k])),twodth=float(2*abs(dtheta[k])),en=float(en[k]))
    return rep

if __name__=="__main__":
    c=figure_control_combined(); print("CONTROL2D",c)
    r=figure_angle_mechanism(); print("ANGLE_REP",r)
