# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Unit tests for the Covariance class"""

from types import SimpleNamespace

import pytest
import numpy as np
from numpy.testing import assert_allclose
from gammapy.modeling import Covariance, Parameter, Parameters
from gammapy.modeling.covariance import CovarianceMixin
from gammapy.modeling.models import LogParabolaSpectralModel
from gammapy.utils.testing import mpl_plot_check


@pytest.fixture
def covariance_diagonal():
    x = Parameter("x", 1, error=0.1)
    y = Parameter("y", 2, error=0.2)
    z = Parameter("z", 3, error=0.3)

    parameters = Parameters([x, y, z])
    return Covariance(parameters=parameters)


@pytest.fixture
def covariance(covariance_diagonal):
    x = covariance_diagonal.parameters["x"]
    y = covariance_diagonal.parameters["y"]
    parameters = Parameters([x, y])
    data = np.ones((2, 2))
    return Covariance(parameters=parameters, data=data)


def test_str(covariance_diagonal):
    assert "0.01" in str(covariance_diagonal)


def test_shape(covariance_diagonal):
    assert_allclose(covariance_diagonal.shape, (3, 3))


def test_set_data(covariance_diagonal):
    data = np.ones((2, 2))
    with pytest.raises(ValueError):
        covariance_diagonal.data = data


def test_set_subcovariance(covariance_diagonal, covariance):
    covariance_diagonal.set_subcovariance(covariance)
    assert_allclose(covariance_diagonal.data[:2, :2], np.ones((2, 2)))


def test_get_subcovariance(covariance_diagonal, covariance):
    covar = covariance_diagonal.get_subcovariance(covariance.parameters)
    assert_allclose(np.diag(covar), [0.1**2, 0.2**2])


def test_scipy_mvn(covariance):
    # Adapt test because scipy 1.9.3 does not work with semi positive matrices of rank one
    mvn = Covariance(covariance.parameters, np.array([[1, 0.5], [0.5, 1]])).scipy_mvn
    value = mvn.pdf(2)
    assert_allclose(value, 0.094354, rtol=1e-3)


def test_plot_correlation(covariance_diagonal):
    with mpl_plot_check():
        covariance_diagonal.plot_correlation()


def test_from_factor_matrix():
    covar = Covariance.from_factor_matrix([], None)
    assert covar.data.shape == (0, 0)

    x = Parameter("x", 1)
    y = Parameter("y", 2)
    parameters = Parameters([x, y])
    covar = Covariance.from_factor_matrix(parameters, np.ones((2, 2)))
    assert covar.data.shape == (2, 2)
    assert_allclose(covar.data, 1)


def test_diagonal_storage_lazy(covariance_diagonal):
    """Parameter-only covariance is stored compactly (no eager dense array)."""
    assert covariance_diagonal._data is None
    assert_allclose(covariance_diagonal._variance, [0.1**2, 0.2**2, 0.3**2])
    assert_allclose(covariance_diagonal.data, np.diag([0.1**2, 0.2**2, 0.3**2]))


def test_diagonal_storage_dense_input(covariance):
    """Covariance from explicit data keeps the dense matrix as-is."""
    assert covariance._data is not None
    assert_allclose(covariance.data, np.ones((2, 2)))


def test_covariance_sampling_with_physical_scales():
    model = LogParabolaSpectralModel(
        amplitude="6e-12 cm-2 s-1 GeV-1", reference="80 GeV", alpha=2.35, beta=0.12
    )
    std = np.array([4e-14, 0, 0.019, 0.011])
    correlation = np.array(
        [
            [1, 0, -0.60, 0.35],
            [0, 0, 0, 0],
            [-0.60, 0, 1, -0.25],
            [0.35, 0, -0.25, 1],
        ]
    )
    model.covariance = correlation * np.outer(std, std)
    samples = model.sample_parameters_from_covariance(
        n_samples=50_000, random_state=42, free_only=False
    )

    assert np.all(samples[:, 1] == 80)
    active = std > 0
    offsets = (samples[:, active] - model.parameters.value[active]) / std[active]
    assert_allclose(offsets.mean(axis=0), 0, atol=0.02)
    assert_allclose(
        np.cov(offsets, rowvar=False), correlation[np.ix_(active, active)], atol=0.03
    )


@pytest.mark.parametrize("variance", [0, -1, 1])
def test_covariance_sampling_warns_on_invalid_covariance(variance):
    # Test the mixin directly. Model setters take the square root of the
    # variance before the sampler can see a negative diagonal entry.
    parameters = Parameters([Parameter("x", 0), Parameter("y", 0)])
    covariance = Covariance(parameters, [[variance, 2], [2, 1]])
    sampler = SimpleNamespace(parameters=parameters, covariance=covariance)
    with pytest.warns(RuntimeWarning, match="positive-semidefinite"):
        CovarianceMixin.sample_parameters_from_covariance(sampler, n_samples=2)
