"""
Module containing regression tests for wmin.
"""

import subprocess as sp

import numpy as np
import pandas as pd
import pytest

from wmin.tests.wmin_conftest import (
    EXE,
    POSTFIT_EXE,
    RUNCARD_TEST_FIT_WMIN_BAYES_DIS,
    RUNCARD_TEST_FIT_WMIN_BAYES_HAD,
    RUNCARD_TEST_FIT_WMIN_MC_DIS,
    RUNCARD_TEST_FIT_WMIN_MC_HAD,
)


@pytest.mark.parametrize(
    "runcard",
    [
        RUNCARD_TEST_FIT_WMIN_BAYES_DIS,
        RUNCARD_TEST_FIT_WMIN_BAYES_HAD,
    ],
)
def test_bayesian_fits(runcard, tmp_path):
    """
    Test Bayesian fits using the regression runcards.
    """
    regression_path = "wmin/tests/regression_runcards"
    tmp_fit_folder = tmp_path / "tmp_bayes_fit"

    # Run Bayesian fit
    sp.run(
        f"{EXE} {runcard} -o {tmp_fit_folder}".split(),
        cwd=regression_path,
        check=True,
    )

    expected_results = (
        f"wmin/tests/regression_results/{runcard.split('.')[0]}/ns_result.csv"
    )
    actual_results = tmp_fit_folder / "ns_result.csv"

    # Load results
    expected = pd.read_csv(expected_results, index_col=0)
    actual = pd.read_csv(actual_results, index_col=0)

    # Check dimensions and parameter names
    assert list(expected.columns) == list(actual.columns)
    assert expected.shape == actual.shape

    # Compare posterior means
    np.testing.assert_allclose(
        actual.mean().to_numpy(),
        expected.mean().to_numpy(),
        rtol=0.5,  # relative tolerance of the difference between the saved results and the results of the test fit
        atol=0.2,
    )

    # Compare posterior standard deviations
    np.testing.assert_allclose(
        actual.std().to_numpy(),
        expected.std().to_numpy(),
        rtol=0.3,
        atol=0.1,
    )


@pytest.mark.parametrize(
    "runcard",
    [RUNCARD_TEST_FIT_WMIN_MC_DIS, RUNCARD_TEST_FIT_WMIN_MC_HAD],
)
def test_monte_carlo_fits(runcard, tmp_path):
    """
    Test the Monte Carlo fits using the regression runcards.
    """
    regression_path = "wmin/tests/regression_runcards"
    TMP_NAME = "tmp_mc_fit"
    tmp_fit_folder = tmp_path / TMP_NAME

    # Run Monte Carlo fit once
    command = f"{EXE} {runcard} -rep 1 -o {tmp_fit_folder}"
    sp.run(command.split(), cwd=regression_path, check=True)

    # run postfit
    sp.run(
        f"{POSTFIT_EXE} {TMP_NAME} -t 1 -c 100",
        shell=True,
        cwd=tmp_path,
        check=True,
    )

    expected_results = (
        f"wmin/tests/regression_results/{runcard.split('.')[0]}/mc_result.csv"
    )
    actual_results = f"{tmp_fit_folder}/mc_result.csv"

    # Load results
    expected = pd.read_csv(expected_results, index_col=0)
    actual = pd.read_csv(actual_results, index_col=0)

    # Check dimensions and parameter names
    assert list(expected.columns) == list(actual.columns)
    assert expected.shape == actual.shape

    # Compare means
    np.testing.assert_allclose(
        actual.mean().to_numpy(),
        expected.mean().to_numpy(),
        rtol=0.1,
        atol=0.05,
    )

    # Compare standard deviations
    np.testing.assert_allclose(
        actual.std().to_numpy(),
        expected.std().to_numpy(),
        rtol=0.1,
        atol=0.05,
    )
