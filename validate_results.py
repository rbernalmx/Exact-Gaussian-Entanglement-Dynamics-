"""Run numerical consistency checks without regenerating figures."""

import numpy as np

from generate_figures import validate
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
    for name, value in validate().items():
        print(f"{name}: {value:.16g}")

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
    covariance_en = float(
        log_negativity_from_covariance(
            physical_covariance(dynamics), parameters.hbar
        )[-1]
    )
    print(f"disentangling_xi: {xi_star:.12g}")
    print(f"disentangling_chirp: {chirp_star:.12g}")
    print(f"matching_residual_inf: {np.linalg.norm(residuals, ord=np.inf):.3e}")
    print(f"X_minus_2: {ermakov_invariant_x(dynamics)[-1] - 2.0:.3e}")
    print(f"closed_EN: {log_negativity_closed(dynamics)[-1]:.3e}")
    print(f"covariance_EN: {covariance_en:.3e}")

