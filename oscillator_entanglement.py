"""Exact Gaussian dynamics for two symmetrically coupled parametric oscillators.

The module solves the two Ermakov--Pinney equations in the normal-mode basis,
constructs the physical two-mode covariance matrix, and evaluates Gaussian
entanglement diagnostics.  Units are m = hbar = 1 unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import root


Preparation = Literal["physical_product", "coupled_ground"]


@dataclass(frozen=True)
class ModelParameters:
    """Dimensionless parameters of the driven oscillator pair.

    The common stiffness is modulated as
        omega_sq(t) = omega0**2 * (1 + epsilon*sin(drive_nu*t)),
    and the two normal-mode stiffnesses are omega_sq(t) +/- coupling.
    """

    omega0: float = 1.0
    epsilon: float = 0.25
    drive_nu: float = 2.0
    coupling: float = 0.12
    hbar: float = 1.0

    def validate(self) -> None:
        if self.omega0 <= 0 or self.drive_nu <= 0 or self.hbar <= 0:
            raise ValueError("omega0, drive_nu, and hbar must be positive")
        if abs(self.epsilon) >= 1:
            raise ValueError("|epsilon| must be smaller than one")
        min_stiffness = self.omega0**2 * (1 - abs(self.epsilon))
        if abs(self.coupling) >= min_stiffness:
            raise ValueError(
                "The instantaneous quadratic potential is not positive definite: "
                "require |coupling| < omega0**2*(1-|epsilon|)."
            )


@dataclass
class Dynamics:
    t: NDArray[np.float64]
    rho_plus: NDArray[np.float64]
    rhodot_plus: NDArray[np.float64]
    phase_plus: NDArray[np.float64]
    rho_minus: NDArray[np.float64]
    rhodot_minus: NDArray[np.float64]
    phase_minus: NDArray[np.float64]
    parameters: ModelParameters
    preparation: Preparation
    xi: float
    chirp: float


def common_stiffness(t: ArrayLike, p: ModelParameters) -> NDArray[np.float64]:
    """Return omega^2(t), not omega(t)."""

    t_arr = np.asarray(t, dtype=float)
    return p.omega0**2 * (1.0 + p.epsilon * np.sin(p.drive_nu * t_arr))


def normal_stiffness(t: ArrayLike, sign: int, p: ModelParameters) -> NDArray[np.float64]:
    if sign not in (-1, 1):
        raise ValueError("sign must be +1 or -1")
    return common_stiffness(t, p) + sign * p.coupling


def initial_conditions(
    p: ModelParameters,
    preparation: Preparation = "physical_product",
    xi: float = 1.0,
    chirp: float = 0.0,
) -> NDArray[np.float64]:
    """Initial data [rho+, rhodot+, theta+, rho-, rhodot-, theta-].

    ``physical_product`` uses identical normal-mode covariance matrices at
    t=0.  After the 50:50 normal-mode transformation this is a separable
    product of identical physical-mode Gaussians.  ``xi`` is their common
    width relative to the omega0 vacuum, and ``chirp = rho*rhodot``.

    ``coupled_ground`` uses the instantaneous normal-mode ground widths.
    For nonzero coupling this is the ground state of the coupled Hamiltonian
    and is already entangled in the physical partition.
    """

    p.validate()
    if xi <= 0:
        raise ValueError("xi must be positive")

    if preparation == "physical_product":
        rho_p = rho_m = xi / np.sqrt(p.omega0)
    elif preparation == "coupled_ground":
        omega_p = np.sqrt(float(normal_stiffness(0.0, +1, p)))
        omega_m = np.sqrt(float(normal_stiffness(0.0, -1, p)))
        rho_p = xi / np.sqrt(omega_p)
        rho_m = xi / np.sqrt(omega_m)
    else:
        raise ValueError(f"Unknown preparation: {preparation}")

    # chirp is the dimensionless covariance rho*rhodot.
    return np.array(
        [rho_p, chirp / rho_p, 0.0, rho_m, chirp / rho_m, 0.0], dtype=float
    )


def _rhs(t: float, y: NDArray[np.float64], p: ModelParameters) -> NDArray[np.float64]:
    rp, vp, _, rm, vm, _ = y
    kp = float(normal_stiffness(t, +1, p))
    km = float(normal_stiffness(t, -1, p))
    return np.array(
        [
            vp,
            rp ** (-3) - kp * rp,
            rp ** (-2),
            vm,
            rm ** (-3) - km * rm,
            rm ** (-2),
        ],
        dtype=float,
    )


def solve_dynamics(
    p: ModelParameters,
    t_span: tuple[float, float],
    *,
    n_points: int = 2001,
    preparation: Preparation = "physical_product",
    xi: float = 1.0,
    chirp: float = 0.0,
    rtol: float = 2e-10,
    atol: float = 2e-12,
) -> Dynamics:
    """Integrate both Ermakov equations and LR phase integrals."""

    if n_points < 2:
        raise ValueError("n_points must be at least two")
    y0 = initial_conditions(p, preparation, xi, chirp)
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = solve_ivp(
        lambda t, y: _rhs(t, y, p),
        t_span,
        y0,
        t_eval=t_eval,
        method="DOP853",
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    if np.any(sol.y[0] <= 0) or np.any(sol.y[3] <= 0):
        raise RuntimeError("The numerical Ermakov solution lost positivity")
    return Dynamics(
        t=sol.t,
        rho_plus=sol.y[0],
        rhodot_plus=sol.y[1],
        phase_plus=sol.y[2],
        rho_minus=sol.y[3],
        rhodot_minus=sol.y[4],
        phase_minus=sol.y[5],
        parameters=p,
        preparation=preparation,
        xi=xi,
        chirp=chirp,
    )


def mode_covariance(
    rho: ArrayLike, rhodot: ArrayLike, hbar: float = 1.0
) -> NDArray[np.float64]:
    """Return covariance block(s) with final shape (..., 2, 2)."""

    rho_arr, vel_arr = np.broadcast_arrays(
        np.asarray(rho, dtype=float), np.asarray(rhodot, dtype=float)
    )
    out = np.empty(rho_arr.shape + (2, 2), dtype=float)
    out[..., 0, 0] = rho_arr**2
    out[..., 0, 1] = out[..., 1, 0] = rho_arr * vel_arr
    out[..., 1, 1] = vel_arr**2 + rho_arr ** (-2)
    return 0.5 * hbar * out


def physical_covariance(d: Dynamics) -> NDArray[np.float64]:
    """Physical CM in ordering (x1,p1,x2,p2), shape (time,4,4)."""

    hp = d.parameters.hbar
    sig_p = mode_covariance(d.rho_plus, d.rhodot_plus, hp)
    sig_m = mode_covariance(d.rho_minus, d.rhodot_minus, hp)
    a = 0.5 * (sig_p + sig_m)
    c = 0.5 * (sig_p - sig_m)
    out = np.empty((d.t.size, 4, 4), dtype=float)
    out[:, :2, :2] = a
    out[:, :2, 2:] = c
    out[:, 2:, :2] = c
    out[:, 2:, 2:] = a
    return out


def ermakov_invariant_x(d: Dynamics) -> NDArray[np.float64]:
    """Single dimensionless invariant controlling entanglement."""

    rp, rm = d.rho_plus, d.rho_minus
    vp, vm = d.rhodot_plus, d.rhodot_minus
    w = rp * vm - rm * vp
    ratio = rp / rm
    return w**2 + ratio**2 + ratio ** (-2)


def log_negativity_closed(d: Dynamics) -> NDArray[np.float64]:
    """Natural-logarithm logarithmic negativity for this pure symmetric family."""

    x = np.maximum(ermakov_invariant_x(d), 2.0)
    return 0.5 * np.arccosh(0.5 * x)


def partial_transpose_symplectic_eigenvalue(d: Dynamics) -> NDArray[np.float64]:
    """Smallest partially-transposed symplectic eigenvalue."""

    x = np.maximum(ermakov_invariant_x(d), 2.0)
    # Stable identity: sqrt((X-sqrt(X^2-4))/2) = exp[-arcosh(X/2)/2].
    normalized = np.exp(-0.5 * np.arccosh(0.5 * x))
    return 0.5 * d.parameters.hbar * normalized


def log_negativity_from_covariance(cov: NDArray[np.float64], hbar: float = 1.0) -> NDArray[np.float64]:
    """General two-mode Gaussian logarithmic negativity from 4x4 CM blocks."""

    cov = np.asarray(cov, dtype=float)
    if cov.shape[-2:] != (4, 4):
        raise ValueError("cov must have final shape (4,4)")
    a, b, c = cov[..., :2, :2], cov[..., 2:, 2:], cov[..., :2, 2:]
    det_a = np.linalg.det(a)
    det_b = np.linalg.det(b)
    det_c = np.linalg.det(c)
    det_sigma = np.linalg.det(cov)
    delta_tilde = det_a + det_b - 2.0 * det_c
    disc = np.maximum(delta_tilde**2 - 4.0 * det_sigma, 0.0)
    nu_sq = np.maximum(0.5 * (delta_tilde - np.sqrt(disc)), 0.0)
    nu = np.sqrt(nu_sq)
    return np.maximum(0.0, -np.log(np.maximum(2.0 * nu / hbar, 1e-300)))


def optimized_duan_ratio(d: Dynamics) -> NDArray[np.float64]:
    """Optimized Duan EPR variance divided by its separability bound.

    For the pure, exchange-symmetric Gaussian family studied here, local
    symplectic standardization gives D_opt/D_sep = 2*nu_tilde/hbar.
    The state is entangled exactly when the returned ratio is below one.
    """

    return 2.0 * partial_transpose_symplectic_eigenvalue(d) / d.parameters.hbar


def duan_violation_score(d: Dynamics) -> NDArray[np.float64]:
    """Bounded witness score, not an independent entanglement measure."""

    return np.maximum(0.0, 1.0 - optimized_duan_ratio(d))


def squeeze_coordinates(
    rho: ArrayLike,
    rhodot: ArrayLike,
    reference_frequency: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return squeeze magnitude r and principal-axis angle theta.

    Coordinates are defined from the dimensionless pure covariance matrix
    M = 2*sigma/hbar in (sqrt(Omega_r)Q, P/sqrt(Omega_r)).
    """

    if reference_frequency <= 0:
        raise ValueError("reference_frequency must be positive")
    rho_arr, vel_arr = np.broadcast_arrays(
        np.asarray(rho, dtype=float), np.asarray(rhodot, dtype=float)
    )
    m11 = reference_frequency * rho_arr**2
    m22 = (vel_arr**2 + rho_arr ** (-2)) / reference_frequency
    m12 = rho_arr * vel_arr
    cosh_2r = np.maximum(0.5 * (m11 + m22), 1.0)
    r = 0.5 * np.arccosh(cosh_2r)
    theta = 0.5 * np.arctan2(2.0 * m12, m11 - m22)
    return r, theta


def target_entanglement(
    p: ModelParameters,
    target_time: float,
    xi: float,
    *,
    chirp: float = 0.0,
    preparation: Preparation = "physical_product",
) -> float:
    d = solve_dynamics(
        p,
        (0.0, target_time),
        n_points=2,
        preparation=preparation,
        xi=xi,
        chirp=chirp,
    )
    return float(log_negativity_closed(d)[-1])


def target_matching_residuals(
    p: ModelParameters,
    target_time: float,
    xi: float,
    chirp: float,
) -> NDArray[np.float64]:
    """Return the two normal-mode matching residuals at ``target_time``.

    Exact disentanglement for the pure exchange-symmetric family occurs when
    both residuals vanish: rho_+(T)=rho_-(T) and rhodot_+(T)=rhodot_-(T).
    """

    d = solve_dynamics(
        p,
        (0.0, target_time),
        n_points=2,
        preparation="physical_product",
        xi=xi,
        chirp=chirp,
    )
    return np.array(
        [d.rho_plus[-1] - d.rho_minus[-1],
         d.rhodot_plus[-1] - d.rhodot_minus[-1]],
        dtype=float,
    )


def find_disentangling_point(
    p: ModelParameters,
    target_time: float,
    *,
    initial_guess: tuple[float, float] = (0.81, 0.071),
) -> tuple[float, float, NDArray[np.float64]]:
    """Solve both target-time matching conditions for ``(xi, chirp)``.

    The nonlinear solve is performed in ``log(xi)`` so the width factor stays
    positive.  The returned tuple is ``(xi, chirp, residuals)``.
    """

    xi0, chirp0 = initial_guess
    if xi0 <= 0:
        raise ValueError("The initial xi guess must be positive")

    def residuals(control: NDArray[np.float64]) -> NDArray[np.float64]:
        return target_matching_residuals(
            p, target_time, float(np.exp(control[0])), float(control[1])
        )

    solution = root(residuals, np.array([np.log(xi0), chirp0]), method="hybr")
    xi = float(np.exp(solution.x[0]))
    chirp = float(solution.x[1])
    final_residuals = target_matching_residuals(p, target_time, xi, chirp)
    if not solution.success or np.linalg.norm(final_residuals, ord=np.inf) > 1e-9:
        raise RuntimeError(
            "Disentangling-point solve did not converge: "
            f"{solution.message}; residuals={final_residuals}"
        )
    return xi, chirp, final_residuals

