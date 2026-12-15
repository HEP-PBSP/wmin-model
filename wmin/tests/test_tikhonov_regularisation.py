"""
Tests for wmin.tikhonov_regularisation.
"""

import numpy as np
import jax.numpy as jnp
import pytest

from wmin.tikhonov_regularisation import (
    _second_order_roughening_matrix,
    tikhonov_regularisation,
)


def test_second_order_roughening_matrix_shape():
    """Test the shape of the second-order roughening matrix."""

    xgrid = np.linspace(0.0, 1.0, 10)

    L2 = _second_order_roughening_matrix(xgrid)

    assert L2.shape == (len(xgrid) - 2, len(xgrid))


def test_second_order_roughening_matrix_uniform_grid():
    """Test the roughening matrix for a uniform x-grid."""

    xgrid = np.linspace(0.0, 1.0, 5)

    L2 = _second_order_roughening_matrix(xgrid)

    dx = xgrid[1] - xgrid[0]

    expected = np.zeros((3, 5))

    for i in range(3):
        expected[i, i] = 1.0 / dx**2
        expected[i, i + 1] = -2.0 / dx**2
        expected[i, i + 2] = 1.0 / dx**2

    np.testing.assert_allclose(L2, expected)


def test_second_order_roughening_matrix_nonuniform_grid():
    """Test the roughening matrix for a non-uniform x-grid."""

    xgrid = np.array([0.0, 0.1, 0.3, 0.6, 1.0])

    L2 = _second_order_roughening_matrix(xgrid)

    expected = np.zeros((3, 5))

    for i in range(1, len(xgrid) - 1):
        h_minus = xgrid[i] - xgrid[i - 1]
        h_plus = xgrid[i + 1] - xgrid[i]

        expected[i - 1, i - 1] = 2.0 / (h_minus * (h_minus + h_plus))
        expected[i - 1, i] = -2.0 / (h_minus * h_plus)
        expected[i - 1, i + 1] = 2.0 / (h_plus * (h_minus + h_plus))

    np.testing.assert_allclose(L2, expected)


def test_second_order_roughening_matrix_too_few_points():
    """Test that an error is raised for grids with fewer than 3 points."""

    with pytest.raises(ValueError, match="at least 3 points"):
        _second_order_roughening_matrix([0.1, 0.2])


def test_constant_pdf_zero_penalty():
    """A constant PDF should have zero second-order roughening penalty."""

    xgrid = np.linspace(0.0, 1.0, 10)

    pdf = jnp.ones((3, len(xgrid))) * 5.0

    regularisation = tikhonov_regularisation(
        l2_lambda=1.0,
        FIT_XGRID=xgrid,
    )

    loglikelihood = regularisation.compute_loglikelihood(pdf)

    np.testing.assert_allclose(
        loglikelihood,
        np.zeros(3),
        atol=1e-10,
    )


def test_rough_pdf_negative_loglikelihood():
    """A non-linear PDF should receive a negative regularisation penalty."""

    xgrid = np.linspace(0.0, 1.0, 10)

    pdf = jnp.array(
        [
            xgrid**2,
            jnp.sin(5.0 * xgrid),
        ]
    )

    regularisation = tikhonov_regularisation(
        l2_lambda=1.0,
        FIT_XGRID=xgrid,
    )

    loglikelihood = regularisation.compute_loglikelihood(pdf)

    assert jnp.all(loglikelihood < 0.0)


def test_penalty_scales_with_lambda_squared():
    """The penalty should scale quadratically with l2_lambda."""

    xgrid = np.linspace(0.0, 1.0, 10)
    pdf = jnp.array([xgrid**2])

    reg_1 = tikhonov_regularisation(1.0, xgrid)
    reg_2 = tikhonov_regularisation(2.0, xgrid)

    ll_1 = reg_1.compute_loglikelihood(pdf)
    ll_2 = reg_2.compute_loglikelihood(pdf)

    np.testing.assert_allclose(
        ll_2,
        4.0 * ll_1,
        rtol=1e-6,
        atol=1e-10,
    )
