# Licensed under a 3-clause BSD style license - see LICENSE.rst
import pytest
import numpy as np
from numpy.testing import assert_allclose
import astropy.units as u
from astropy.table import Column, Table
from astropy.time import Time
from gammapy.data import GTI
from gammapy.datasets import Datasets, FluxPointsDataset
from gammapy.estimators import FluxPoints
from gammapy.modeling import Fit
from gammapy.modeling.models import (
    ExpDecayTemporalModel,
    PowerLawSpectralModel,
    SkyModel,
)
from gammapy.utils.scripts import make_path
from gammapy.utils.testing import mpl_plot_check, requires_data, requires_dependency


@pytest.fixture()
def test_meta_table(dataset):
    meta_table = dataset.meta_table
    assert meta_table["TELESCOP"] == "CTA"
    assert meta_table["OBS_ID"] == "0001"
    assert meta_table["INSTRUME"] == "South_Z20_50h"


@pytest.fixture()
def dataset():
    path = "$GAMMAPY_DATA/tests/spectrum/flux_points/diff_flux_points.fits"
    table = Table.read(make_path(path))
    table["e_ref"] = table["e_ref"].quantity.to("TeV")
    gti = GTI.create(
        start=0 * u.s, stop=30 * u.min, reference_time=Time("2000-01-01", scale="utc")
    )
    data = FluxPoints.from_table(table, format="gadf-sed")
    data.gti = gti
    model = SkyModel(
        spectral_model=PowerLawSpectralModel(
            index=2.3, amplitude="2e-13 cm-2 s-1 TeV-1", reference="1 TeV"
        )
    )
    obs_table = Table()
    obs_table["TELESCOP"] = ["CTA"]
    obs_table["OBS_ID"] = ["0001"]
    obs_table["INSTRUME"] = ["South_Z20_50h"]
    dataset = FluxPointsDataset(model, data, meta_table=obs_table)
    return dataset


@pytest.mark.parametrize("baseline", ["null", "ts", "native"])
def test_gadf_likelihood_sed_profile(baseline):
    grid = np.array([0.0, 0.25, 1.0, 2.0, 3.0, 5.0, 12.0])
    # Poisson log-likelihood up to an independent constant in each row.
    mean = 2 + grid
    counts = np.array([5, 1])[:, None]
    loglike = counts * np.log(mean) - mean + np.array([-4.8, -7.0])[:, None]
    best = loglike.max(axis=1)
    null = loglike[:, 0]
    e_min, e_max = [1, 2] * u.GeV, [2, 3] * u.GeV
    e_ref = np.sqrt(e_min * e_max)
    reference = PowerLawSpectralModel(index=0, amplitude="1e-10 cm-2 s-1 GeV-1")
    table = Table(
        {
            "e_min": e_min,
            "e_max": e_max,
            "e_ref": e_ref,
            "ref_dnde": reference(e_ref),
            "ref_flux": reference.integral(e_min, e_max),
            "ref_eflux": reference.energy_flux(e_min, e_max),
            "ref_npred": [1.0, 1.0],
            "norm": [3.0, 0.0],
            "norm_err": [1.0, 1.0],
            "norm_scan": [grid, grid],
            "loglike": best,
            "dloglike_scan": loglike - null[:, None],
            "ts": 2 * (best - null),
        },
        meta={"SED_TYPE": "likelihood"},
    )
    if baseline == "null":
        table["loglike_null"] = null
    if baseline == "native":
        table["stat"] = -2 * best
        table["stat_null"] = -2 * null
        table["stat_scan"] = -2 * loglike

    points = FluxPoints.from_table(table, reference_model=reference)
    model = reference.copy()
    dataset = FluxPointsDataset(
        models=[SkyModel(spectral_model=model)],
        data=points,
        stat_type="profile",
        stat_kwargs={"interp_scale": "lin", "extrapolate": False},
    )
    for index, value in enumerate(grid):
        model.amplitude.quantity = value * reference.amplitude.quantity
        expected = 2 * (best - loglike[:, index])
        assert_allclose(dataset.stat_array().ravel(), expected, rtol=0, atol=1e-12)
    assert_allclose(points.stat.data.ravel(), -2 * best)
    assert_allclose(points.stat_null.data.ravel(), -2 * null)
    assert_allclose(points.stat_scan.data.reshape(loglike.shape), -2 * loglike)


@requires_data()
def test_flux_point_dataset_serialization(tmp_path):
    path = "$GAMMAPY_DATA/tests/spectrum/flux_points/diff_flux_points.fits"
    table = Table.read(make_path(path))
    table["e_ref"] = table["e_ref"].quantity.to("TeV")
    data = FluxPoints.from_table(table, format="gadf-sed")

    spectral_model = PowerLawSpectralModel(
        index=2.3, amplitude="2e-13 cm-2 s-1 TeV-1", reference="1 TeV"
    )
    model = SkyModel(spectral_model=spectral_model, name="test_model")
    dataset = FluxPointsDataset(model, data, name="test_dataset")
    with pytest.raises(ValueError, match="The filename is not defined."):
        dataset.write(None)

    dataset2 = FluxPointsDataset.read(path, name="test_dataset2")
    assert_allclose(dataset.data.dnde.data, dataset2.data.dnde.data)
    assert dataset.mask_safe.data == dataset2.mask_safe.data
    assert dataset2.name == "test_dataset2"

    Datasets([dataset]).write(
        filename=tmp_path / "tmp_datasets.yaml",
        filename_models=tmp_path / "tmp_models.yaml",
    )

    datasets = Datasets.read(
        filename=tmp_path / "tmp_datasets.yaml",
        filename_models=tmp_path / "tmp_models.yaml",
    )

    new_dataset = datasets[0]
    assert_allclose(new_dataset.data.dnde, dataset.data.dnde, 1e-4)
    if dataset.mask_fit is None:
        assert np.all(new_dataset.mask_fit == dataset.mask_safe)
    assert np.all(new_dataset.mask_safe == dataset.mask_safe)
    assert new_dataset.name == "test_dataset"


@requires_data()
def test_flux_point_dataset_str(dataset):
    assert "FluxPointsDataset" in str(dataset)
    # check print if no models present
    dataset.models = None
    assert "FluxPointsDataset" in str(dataset)


@requires_data()
def test_flux_point_dataset_flux_pred(dataset):
    assert_allclose(dataset.flux_pred()[0].value, 0.00022766, rtol=1e-2)
    dataset.models[0].temporal_model = ExpDecayTemporalModel(
        t0=5.0 * u.hr, t_ref=51543.5 * u.d
    )
    assert_allclose(dataset.flux_pred()[0].value, 0.000472, rtol=1e-3)


@requires_data()
def test_flux_point_dataset_stat(dataset):
    dataset.stat_type = "chi2"
    fit = Fit()
    fit.run([dataset])
    assert_allclose(dataset.stat_sum_likelihood(), 25.205933, rtol=1e-3)

    dataset.stat_type = "distrib"
    fit = Fit()
    fit.run([dataset])
    assert_allclose(dataset.stat_sum_likelihood(), 36.153428, rtol=1e-3)


def test_flux_point_dataset_with_time_axis(tmp_path):
    meta = dict(TIMESYS="utc", SED_TYPE="flux")

    table = Table(
        meta=meta,
        data=[
            Column(Time(["2010-01-01", "2010-01-03"]).mjd, "time_min"),
            Column(Time(["2010-01-03", "2010-01-10"]).mjd, "time_max"),
            Column([[1.0, 2.0], [1.0, 2.0]], "e_min", unit="TeV"),
            Column([[2.0, 4.0], [2.0, 4.0]], "e_max", unit="TeV"),
            Column([[1e-11, 1e-12], [3e-11, 3e-12]], "flux", unit="cm-2 s-1"),
            Column([[0.1e-11, 1e-13], [0.3e-11, 3e-13]], "flux_err", unit="cm-2 s-1"),
            Column([[np.nan, np.nan], [3.6e-11, 3.6e-12]], "flux_ul", unit="cm-2 s-1"),
            Column([[False, False], [True, True]], "is_ul"),
        ],
    )
    flux_points = FluxPoints.from_table(table=table)
    flux_points_dataset = FluxPointsDataset(data=flux_points)
    temporal_model = ExpDecayTemporalModel()
    temporal_model.t_ref.value = Time(["2010-01-01"]).mjd[0]
    temporal_model.t0.quantity = 5.0 * u.hr
    model = SkyModel(
        spectral_model=PowerLawSpectralModel(), temporal_model=temporal_model
    )
    flux_points_dataset.models = model
    assert flux_points_dataset.flux_pred().shape == (2, 2, 1, 1)
    assert flux_points_dataset.mask.shape == (2, 2, 1, 1)
    assert_allclose(
        flux_points_dataset.flux_pred()[0].value,
        [[[5.21782717e-14]], [[1.30445679e-14]]],
        rtol=1e-3,
    )
    assert_allclose(flux_points_dataset.stat_sum_likelihood(), 193.8093, rtol=1e-3)
    assert_allclose(
        flux_points_dataset.residuals()[0][0].value, 9.94782173e-12, rtol=1e-5
    )
    Datasets([flux_points_dataset]).write(
        filename=tmp_path / "tmp_datasets.yaml",
        filename_models=tmp_path / "tmp_models.yaml",
    )

    datasets = Datasets.read(
        filename=tmp_path / "tmp_datasets.yaml",
        filename_models=tmp_path / "tmp_models.yaml",
    )

    new_dataset = datasets[0]
    assert_allclose(new_dataset.data.dnde, flux_points_dataset.data.dnde, 1e-4)

    with mpl_plot_check():
        flux_points_dataset.plot_spectrum(axis_name="time")
    with pytest.raises(ValueError):
        flux_points_dataset.plot_fit()
    with pytest.raises(ValueError):
        flux_points_dataset.plot_residuals()

    flux_points_dataset.stat_type = "distrib"
    assert_allclose(flux_points_dataset.stat_sum_likelihood(), 193.8093, rtol=1e-3)


@requires_data()
class TestFluxPointFit:
    def test_fit_pwl_minuit(self, dataset):
        fit = Fit()
        result = fit.run(dataset)
        self.assert_result(result, dataset.models)

    @requires_dependency("sherpa")
    def test_fit_pwl_sherpa(self, dataset):
        fit = Fit(backend="sherpa", optimize_opts={"method": "simplex"})
        result = fit.optimize(datasets=[dataset])
        self.assert_result(result, dataset.models)

    @staticmethod
    def assert_result(result, models):
        assert result.success
        assert_allclose(result.total_stat, 25.2059, rtol=1e-3)

        index = models.parameters["index"]
        assert_allclose(index.value, 2.216, rtol=1e-3)

        amplitude = models.parameters["amplitude"]
        assert_allclose(amplitude.value, 2.1616e-13, rtol=1e-3)

        reference = models.parameters["reference"]
        assert_allclose(reference.value, 1, rtol=1e-8)

    @staticmethod
    def test_stat_profile(dataset):
        fit = Fit()
        result = fit.run(datasets=dataset)

        model = dataset.models[0].spectral_model

        assert_allclose(model.amplitude.error, 1.9e-14, rtol=1e-2)

        model.amplitude.scan_n_values = 3
        model.amplitude.scan_n_sigma = 1
        model.amplitude.interp = "lin"

        profile = fit.stat_profile(
            datasets=dataset,
            parameter="amplitude",
        )

        ts_diff = profile["stat_scan"] - result.total_stat
        assert_allclose(
            model.amplitude.scan_values, [1.97e-13, 2.16e-13, 2.35e-13], rtol=1e-2
        )
        assert_allclose(ts_diff, [110.244116, 0.0, 110.292074], rtol=1e-2, atol=1e-7)

        value = model.parameters["amplitude"].value
        err = model.parameters["amplitude"].error

        model.amplitude.scan_values = np.array([value - err, value, value + err])
        profile = fit.stat_profile(
            datasets=dataset,
            parameter="amplitude",
        )

        ts_diff = profile["stat_scan"] - result.total_stat
        assert_allclose(
            model.amplitude.scan_values, [1.97e-13, 2.16e-13, 2.35e-13], rtol=1e-2
        )
        assert_allclose(ts_diff, [110.244116, 0.0, 110.292074], rtol=1e-2, atol=1e-7)

    @staticmethod
    def test_fp_dataset_plot_fit(dataset):
        with mpl_plot_check():
            dataset.plot_fit(kwargs_residuals=dict(method="diff/model"))
