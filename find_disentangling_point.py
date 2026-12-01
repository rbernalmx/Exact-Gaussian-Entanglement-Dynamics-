"""Reproduce the exact target-time disentangling point reported in the paper."""

import numpy as np

from oscillator_entanglement import (
    ModelParameters,
    ermakov_invariant_x,
    find_disentangling_point,
    log_negativity_closed,
    log_negativity_from_covariance,
    physical_covariance,
    solve_dynamics,
)


if __name__ == "__main__":
    parameters = ModelParameters(epsilon=0.25, drive_nu=2.0, coupling=0.12)
    target_time = 4.0 * np.pi / parameters.drive_nu
    xi_star, chirp_star, residuals = find_disentangling_point(
        parameters, target_time
    )
    dynamics = solve_dynamics(
        parameters,
        (0.0, target_time),
        n_points=2,
        xi=xi_star,
        chirp=chirp_star,
    )
    en_covariance = log_negativity_from_covariance(
        physical_covariance(dynamics), parameters.hbar
    )[-1]

    print(f"target_time = {target_time:.12f}")
    print(f"xi_star = {xi_star:.12f}")
    print(f"chirp_star = {chirp_star:.12f}")
    print(f"rho_plus(T) = {dynamics.rho_plus[-1]:.12f}")
    print(f"rho_minus(T) = {dynamics.rho_minus[-1]:.12f}")
    print(f"rhodot_plus(T) = {dynamics.rhodot_plus[-1]:.12f}")
    print(f"rhodot_minus(T) = {dynamics.rhodot_minus[-1]:.12f}")
    print(f"matching_residuals = {residuals}")
    print(f"X(T)-2 = {ermakov_invariant_x(dynamics)[-1] - 2.0:.3e}")
    print(f"closed-form E_N(T) = {log_negativity_closed(dynamics)[-1]:.3e}")
    print(f"covariance E_N(T) = {en_covariance:.3e}")
