"""Finite-difference operator with node-wise coefficients."""

import numpy as np
import pytest

from cbresearch.pricing.finite_difference import BlackScholesOperator

N, DX, SIGMA = 41, 0.05, 0.3


def _u() -> np.ndarray:
    x = np.linspace(-1.0, 1.0, N)
    return np.maximum(np.exp(x) - 1.0, 0.0) + 0.1 * x**2


def test_constant_arrays_reproduce_scalar_coefficients() -> None:
    scalar = BlackScholesOperator(SIGMA, 0.01, 0.05, DX)
    arrays = BlackScholesOperator(SIGMA, np.full(N, 0.01), np.full(N, 0.05), DX)
    u = _u()
    np.testing.assert_allclose(arrays.apply(u), scalar.apply(u), rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        arrays.theta_step(u, 0.01, 0.5, 0.0, 1.5),
        scalar.theta_step(u, 0.01, 0.5, 0.0, 1.5),
        rtol=0,
        atol=1e-13,
    )
    src = 0.02 * u
    floor = u - 0.01
    cap = np.full(N, np.inf)
    a, _ = arrays.penalized_theta_step(u, 0.01, 0.5, 0.0, 1.5, src, floor, cap)
    s, _ = scalar.penalized_theta_step(u, 0.01, 0.5, 0.0, 1.5, src, floor, cap)
    np.testing.assert_allclose(a, s, rtol=0, atol=1e-12)


def test_variable_coefficients_match_a_dense_solve() -> None:
    """One implicit step against a dense matrix built row by row."""
    rng = np.random.default_rng(0)
    nu = 0.05 * rng.standard_normal(N)
    rho = 0.03 + 0.05 * rng.random(N)
    op = BlackScholesOperator(SIGMA, nu, rho, DX)
    u, dt = _u(), 0.02
    out = op.theta_step(u, dt, 1.0, 0.0, 2.0)
    d = SIGMA**2 / (2 * DX**2)
    A = np.eye(N)
    for j in range(1, N - 1):
        a, b, c = d - nu[j] / (2 * DX), -2 * d - rho[j], d + nu[j] / (2 * DX)
        A[j, j - 1 : j + 2] = [-dt * a, 1 - dt * b, -dt * c]
    rhs = u.copy()
    rhs[0], rhs[-1] = 0.0, 2.0
    np.testing.assert_allclose(out, np.linalg.solve(A, rhs), rtol=0, atol=1e-12)


def test_peclet_and_boundary_rates_use_node_values() -> None:
    op = BlackScholesOperator(SIGMA, np.linspace(-0.2, 0.1, N), np.linspace(0.01, 0.09, N), DX)
    assert op.peclet == pytest.approx(0.2 * DX / SIGMA**2)
    assert op.boundary_rho(0) == pytest.approx(0.01)
    assert op.boundary_rho(-1) == pytest.approx(0.09)


def test_upwind_only_where_the_peclet_number_exceeds_one() -> None:
    nu = np.linspace(-30.0, 0.05, N)  # large negative drift on the lower nodes
    central = BlackScholesOperator(SIGMA, nu, 0.05, DX)
    upwind = BlackScholesOperator(SIGMA, nu, 0.05, DX, upwind=True)
    a_c, b_c, c_c = (np.broadcast_to(v, (N - 2,)) for v in central.coefficients)
    a_u, b_u, c_u = (np.broadcast_to(v, (N - 2,)) for v in upwind.coefficients)
    big = np.abs(nu[1:-1]) * DX / SIGMA**2 > 1.0
    assert big.any()
    assert not big.all()
    assert np.all(a_u >= 0.0)
    assert np.all(c_u >= 0.0)
    assert np.any(a_c[big] < 0.0) or np.any(c_c[big] < 0.0)
    np.testing.assert_array_equal(a_u[~big], a_c[~big])
    np.testing.assert_array_equal(c_u[~big], c_c[~big])
    # row sums are unchanged: (a + b + c) = −ρ in both schemes
    np.testing.assert_allclose(a_u + b_u + c_u, a_c + b_c + c_c, atol=1e-9)
