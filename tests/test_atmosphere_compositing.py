import dataclasses
import functools
import pickle
from collections import Counter
from collections.abc import Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyproj
import pytest
import scipy.interpolate as si
import xarray as xr
from dask import config as dask_config
from dask.callbacks import Callback
from dask.core import get_dependencies

from rojak.atmosphere import compositing
from rojak.atmosphere.compositing import (
    CompositeInterpolation,
    DataFramePointCompositor,
    _project_with_interpolation,
    composite_about_extrema,
    composite_about_rows,
)
from rojak.atmosphere.regions import ExtremaKind, identify_circular_extrema
from rojak.core.longitude import is_periodic_longitude

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

# Centres of the extrema of each time step, as (latitude index, longitude index), keyed by the index of the time step
CentresByStep = Mapping[int, Sequence[tuple[int, int]]]


def _extrema_dataset(
    lats: np.ndarray, lons: np.ndarray, times: np.ndarray, centres_by_step: CentresByStep
) -> xr.Dataset:
    """Hand-built output of ``identify_circular_extrema``: one centre pixel and a 3 x 3 region per extremum.

    ``extrema_filtered`` is ``k + 1`` in the region of the ``k``-th extremum of a step and ``0`` elsewhere, so each
    extremum has its own filtered value, as the extrema filter gives extrema that are apart. Where regions overlap, the
    later extremum's value wins, except at the centres, which keep their own. ``extrema_regions`` is the union of the
    regions, as in ``identify_circular_extrema``.
    """
    shape = (times.size, lats.size, lons.size)
    is_centre = np.zeros(shape, dtype=bool)
    filtered = np.zeros(shape)
    for step, centres in centres_by_step.items():
        for k, (lat_idx, lon_idx) in enumerate(centres):
            is_centre[step, lat_idx, lon_idx] = True
            filtered[step, lat_idx - 1 : lat_idx + 2, lon_idx - 1 : lon_idx + 2] = k + 1
        for k, (lat_idx, lon_idx) in enumerate(centres):
            filtered[step, lat_idx, lon_idx] = k + 1
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "local_extrema": (dims, is_centre),
            "extrema_regions": (dims, filtered > 0),
            "extrema_filtered": (dims, filtered),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )


def _argwhere_extrema(extrema: xr.Dataset) -> np.ndarray:
    """``(n_extrema, 3)`` array of (time index, latitude index, longitude index) of each extremum, in row-major order.

    This is the order of the extrema along ``n_extrema`` in the output of ``composite_about_extrema``.
    """
    is_centre = extrema["local_extrema"].transpose("time", "latitude", "longitude").to_numpy()
    return np.argwhere(is_centre)


def _brute_force_composites(
    target: xr.DataArray,
    extrema: xr.Dataset,
    interpolation: CompositeInterpolation,
    max_km_extent: float,
    grid_km_spacing: float,
    *,
    is_only_extrema_region: bool = False,
) -> np.ndarray:
    """Reference that projects the field about each ``np.argwhere`` centre of the extrema in plain Python.

    The GRIDDATA reference uses the default ``lat_lon_buffer`` of 0.5 degrees, as the default call does. With
    ``is_only_extrema_region``, the field is masked to where ``extrema_filtered`` equals its value at the centre.
    """
    lats = target["latitude"].to_numpy()
    lons = target["longitude"].to_numpy()
    times = extrema["time"].to_numpy()
    filtered = extrema["extrema_filtered"].transpose("time", "latitude", "longitude").to_numpy()
    km_coords = np.arange(-max_km_extent, max_km_extent + 1, grid_km_spacing)
    extrema_indices = _argwhere_extrema(extrema)
    composites = np.full((len(extrema_indices), km_coords.size, km_coords.size), np.nan)
    for i, (step, lat_idx, lon_idx) in enumerate(extrema_indices):
        field = target.sel(time=times[step]).to_numpy()
        if is_only_extrema_region:
            field = np.where(filtered[step] == filtered[step, lat_idx, lon_idx], field, np.nan)
        composites[i] = _project_with_interpolation(
            field,
            km_coords,
            float(lats[lat_idx]),
            float(lons[lon_idx]),
            lats,
            lons,
            interpolation=interpolation,
            is_lon_periodic=is_periodic_longitude(lons),
            lat_lon_buffer=0.5,
        )
    return composites


def _project_about_extremum(
    is_centre: np.ndarray,
    data_values: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    max_km_extent: float,
    grid_km_spacing: float,
) -> np.ndarray:
    """Find the centre of a single bool mask and re-project the field about it, as composite_about_extrema does."""
    km_coords = np.arange(-max_km_extent, max_km_extent + 1, grid_km_spacing)
    (row, column), *_ = np.argwhere(is_centre)
    return _project_with_interpolation(
        data_values,
        km_coords,
        float(lats[row]),
        float(lons[column]),
        lats,
        lons,
        interpolation=CompositeInterpolation.GRIDDATA,
        is_lon_periodic=is_periodic_longitude(lons),
        lat_lon_buffer=0.5,
    )


class TestProjectAboutExtremum:
    target_shape: tuple[int, int] = (161, 441)
    lats: np.ndarray = np.linspace(65.0, 25.0, 161)
    lons: np.ndarray = np.linspace(-100.0, 10.0, 441)

    def test_output_shape_is_n_km_by_n_km(self) -> None:
        mask = np.zeros(self.target_shape, dtype=bool)
        mask[10, 20] = True
        field = np.random.default_rng(42).random(self.target_shape)

        result = _project_about_extremum(mask, field, self.lats, self.lons, 500, 50)

        n_km = len(np.arange(-500, 501, 50))
        assert result.shape == (n_km, n_km)

    def test_centre_of_output_is_not_nan(self, load_mslp_data: xr.DataArray) -> None:
        msl_shape = load_mslp_data.isel(time=0).shape
        mask = np.zeros(msl_shape, dtype=bool)
        mask[80, 200] = True  # centre of the domain

        result = _project_about_extremum(
            mask,
            load_mslp_data.isel(time=0).values,
            load_mslp_data["latitude"].values,
            load_mslp_data["longitude"].values,
            1000,
            25,
        )

        centre_idx = result.shape[0] // 2
        assert not np.isnan(result[centre_idx, centre_idx])

    def test_extrema_near_antimeridian(self) -> None:
        lats = np.arange(-90, 90.1, 0.5)
        lons = np.arange(-180, 180, 0.5)
        mask = np.zeros((lats.size, lons.size), dtype=bool)
        mask[np.argmin(np.abs(lats - 50)), np.argmin(np.abs(lons - 179.5))] = True

        # This used to raise a QhullError as every longitude was selected, including ones not visible in the projection
        result = _project_about_extremum(mask, np.ones(mask.shape), lats, lons, 1000, 50)

        np.testing.assert_allclose(result, 1.0)


class TestCompositeAboutExtrema:
    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    time: np.ndarray = np.array(
        ["2025-12-29T00:00", "2025-12-29T06:00", "2025-12-29T12:00", "2025-12-29T18:00"], dtype="datetime64[h]"
    )
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # Out of row-major order on purpose. Step 1 has no extrema. Step 3 has one.
    centres_by_step: ClassVar[CentresByStep] = {
        0: ((60, 90), (40, 60), (40, 30)),
        2: ((25, 30),),
        3: ((50, 100), (35, 20)),
    }

    @pytest.fixture
    def target_data(self) -> xr.DataArray:
        values = np.random.default_rng(42).normal(size=(self.time.size, self.lats.size, self.lons.size))
        return xr.DataArray(
            values,
            dims=["time", "latitude", "longitude"],
            coords={"time": self.time, "latitude": self.lats, "longitude": self.lons},
        )

    @pytest.fixture
    def extrema(self) -> xr.Dataset:
        return _extrema_dataset(self.lats, self.lons, self.time, self.centres_by_step)

    def _composite(self, target: xr.DataArray, extrema: xr.Dataset, **kwargs: Any) -> xr.DataArray:
        return composite_about_extrema(
            target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing, **kwargs
        )

    def test_time_coordinate_is_repeated_for_each_extremum_of_a_step(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        result = self._composite(target_data, extrema)

        expected_times = self.time[[0, 0, 0, 2, 3, 3]]
        assert result["time"].dims == ("n_extrema",)
        np.testing.assert_array_equal(result["time"].to_numpy(), expected_times)

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_extrema_of_a_step_are_in_row_major_order(
        self, interpolation: CompositeInterpolation, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        """The composite of a native grid point centre has the field there at its middle pixel, so it says which
        extremum it was made about.
        """
        result = self._composite(target_data, extrema, interpolation=interpolation)

        middle = round(self.max_km_extent / self.grid_km_spacing)
        at_middle = result.isel(y_km=middle, x_km=middle).to_numpy()
        extrema_indices = _argwhere_extrema(extrema)
        expected = target_data.to_numpy()[extrema_indices[:, 0], extrema_indices[:, 1], extrema_indices[:, 2]]
        np.testing.assert_allclose(at_middle, expected, atol=1e-6)
        # Row-major: within step 0, the extrema are by increasing latitude index, then longitude index
        np.testing.assert_array_equal(extrema_indices[:3, 1:], [[40, 30], [40, 60], [60, 90]])

    def test_target_may_have_more_time_steps_than_the_extrema(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        subset_extrema = extrema.isel(time=slice(2, 4))

        result = self._composite(target_data, subset_extrema)

        expected = _brute_force_composites(
            target_data, subset_extrema, CompositeInterpolation.GRIDDATA, self.max_km_extent, self.grid_km_spacing
        )
        np.testing.assert_array_equal(result["time"].to_numpy(), self.time[[2, 3, 3]])
        # Same kernel and arithmetic as the reference, so only last-bit differences are expected
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10, equal_nan=True)

    def test_default_arguments_match_brute_force_griddata(self, target_data: xr.DataArray) -> None:
        extrema = _extrema_dataset(self.lats, self.lons, self.time, {0: ((40, 60),)}).isel(time=[0])

        result = composite_about_extrema(target_data, extrema)

        expected = _brute_force_composites(target_data, extrema, CompositeInterpolation.GRIDDATA, 2000.0, 25.0)
        assert result.shape == (1, 161, 161)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10, equal_nan=True)

    @pytest.mark.parametrize(
        "chunks",
        [
            pytest.param({"time": 1}, id="time"),
            pytest.param({"time": 1, "latitude": 20, "longitude": 50}, id="time_lat_lon"),
        ],
    )
    def test_chunked_extrema_and_target_match_numpy(
        self, chunks: dict[str, int], target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        expected = self._composite(target_data, extrema)

        result = self._composite(target_data.chunk(chunks), extrema.chunk(chunks))

        np.testing.assert_array_equal(result["time"].to_numpy(), expected["time"].to_numpy())
        np.testing.assert_allclose(result.compute().to_numpy(), expected.to_numpy(), rtol=1e-10, equal_nan=True)

    def test_extrema_with_only_local_extrema_is_enough_without_the_region_mask(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        expected = self._composite(target_data, extrema)

        result = self._composite(target_data, extrema.drop_vars(["extrema_regions", "extrema_filtered"]))

        np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=1e-10, equal_nan=True)

    def test_custom_dimension_names(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        expected = self._composite(target_data, extrema)
        names = {"time": "t", "latitude": "y", "longitude": "x"}

        result = composite_about_extrema(
            target_data.rename(names),
            extrema.rename(names),
            time_dim_name="t",
            lat_dim_name="y",
            lon_dim_name="x",
            num_extrema_dim="extremum",
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )

        assert result.dims == ("extremum", "y_km", "x_km")
        np.testing.assert_allclose(result.to_numpy(), expected.to_numpy(), rtol=1e-10, equal_nan=True)

    def test_step_time_coordinate_is_named_by_time_dim_name(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        expected = self._composite(target_data, extrema)

        result = composite_about_extrema(
            target_data.rename(time="valid_time"),
            extrema.rename(time="valid_time"),
            time_dim_name="valid_time",
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )

        assert "time" not in result.coords
        assert result["valid_time"].dims == ("n_extrema",)
        np.testing.assert_array_equal(result["valid_time"].to_numpy(), expected["time"].to_numpy())

    def test_on_mslp_data(self, load_mslp_data: xr.DataArray) -> None:
        extrema = identify_circular_extrema(load_mslp_data, ExtremaKind.MINIMA, extrema_threshold_value=100000)
        result = composite_about_extrema(load_mslp_data, extrema)

        # Check basic properties of the result
        assert isinstance(result, xr.DataArray)
        assert "y_km" in result.dims
        assert "x_km" in result.dims
        assert "time" in result.coords
        assert "n_extrema" in result["time"].dims

        # Check km_coords match the defaults for the composite function
        expected = np.arange(-2000, 2001, 25)
        np.testing.assert_array_equal(result["y_km"].values, expected)
        np.testing.assert_array_equal(result["x_km"].values, expected)

        # Obtained from manually inspecting the data
        num_minima_in_mslp: int = 22
        assert result["n_extrema"].size == num_minima_in_mslp
        assert int(extrema["local_extrema"].sum()) == num_minima_in_mslp

        # Taking the mean over `n_extrema` should not result in any NaNs
        msl_composite_mean = result.mean(dim="n_extrema", skipna=True) / 100
        assert not np.isnan(msl_composite_mean).any()

    def test_with_vertical_dimension_matches_brute_force_per_level(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        """Every level is composited about the centre of the extremum, which has no level of its own."""
        pressure = np.array([500.0, 850.0])
        rng = np.random.default_rng(7)
        target_4d = target_data.expand_dims({"pressure_level": pressure}, axis=1) + rng.normal(
            size=(self.time.size, pressure.size, self.lats.size, self.lons.size)
        )

        result = self._composite(target_4d, extrema, vert_dim_name="pressure_level")

        assert result.dims == ("n_extrema", "pressure_level", "y_km", "x_km")
        np.testing.assert_array_equal(result["pressure_level"], pressure)
        for i, level in enumerate(pressure):
            expected = _brute_force_composites(
                target_4d.sel(pressure_level=level),
                extrema,
                CompositeInterpolation.GRIDDATA,
                self.max_km_extent,
                self.grid_km_spacing,
            )
            np.testing.assert_allclose(result.isel(pressure_level=i).to_numpy(), expected, rtol=1e-10, equal_nan=True)

    def test_dataset_target_matches_brute_force_per_variable(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        dataset = xr.Dataset({"a": target_data, "b": target_data * 2.0 + 1.0})

        result = self._composite_dataset(dataset, extrema)

        assert set(result.data_vars) == {"a", "b"}
        for name in ("a", "b"):
            expected = _brute_force_composites(
                dataset[name], extrema, CompositeInterpolation.GRIDDATA, self.max_km_extent, self.grid_km_spacing
            )
            np.testing.assert_allclose(result[name].to_numpy(), expected, rtol=1e-10, equal_nan=True)
            np.testing.assert_array_equal(result[name]["time"].to_numpy(), self.time[[0, 0, 0, 2, 3, 3]])

    def _composite_dataset(self, target: xr.Dataset, extrema: xr.Dataset) -> xr.Dataset:
        return composite_about_extrema(
            target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing
        )


def _message_about(name: str) -> str:
    """Regex for an error message that names ``name``. The output dimension is not an input, so it is not named."""
    return rf"(?s)^(?!.*n_extrema).*{name}"


class TestCompositeAboutExtremaValidation:
    """Bad input raises ``ValueError`` at the call, before anything is computed."""

    lats: np.ndarray = np.arange(40.0, 45.01, 0.5)
    lons: np.ndarray = np.arange(-10.0, -4.99, 0.5)
    time: np.ndarray = np.array(["2025-12-29T00", "2025-12-29T06", "2025-12-29T12"], dtype="datetime64[h]")
    kwargs: ClassVar[dict[str, Any]] = {"max_km_extent": 200.0, "grid_km_spacing": 50.0}

    @pytest.fixture
    def target_data(self) -> xr.DataArray:
        values = np.random.default_rng(42).normal(size=(self.time.size, self.lats.size, self.lons.size))
        return xr.DataArray(
            values,
            dims=["time", "latitude", "longitude"],
            coords={"time": self.time, "latitude": self.lats, "longitude": self.lons},
        )

    @pytest.fixture
    def extrema(self) -> xr.Dataset:
        return _extrema_dataset(self.lats, self.lons, self.time, {0: ((3, 4),), 2: ((6, 8), (3, 9))})

    def test_valid_input_does_not_raise(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        result = composite_about_extrema(target_data, extrema, **self.kwargs)

        assert result.sizes["n_extrema"] == 3  # noqa: PLR2004

    def test_raises_if_local_extrema_is_missing(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        with pytest.raises(ValueError, match=_message_about("local_extrema")):
            composite_about_extrema(target_data, extrema.drop_vars("local_extrema"), **self.kwargs)

    def test_raises_if_filtered_missing_when_only_extrema_region_is_requested(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        with pytest.raises(ValueError, match=_message_about("extrema_filtered")):
            composite_about_extrema(
                target_data, extrema.drop_vars("extrema_filtered"), is_only_extrema_region=True, **self.kwargs
            )

    def test_raises_if_local_extrema_has_an_extra_dimension(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        """Extrema per vertical level are not supported."""
        per_level = extrema.expand_dims({"pressure_level": np.array([500.0, 850.0])})
        target_4d = target_data.expand_dims({"pressure_level": np.array([500.0, 850.0])})

        with pytest.raises(ValueError, match=_message_about("pressure_level")):
            composite_about_extrema(target_4d, per_level, vert_dim_name="pressure_level", **self.kwargs)

    def test_raises_if_local_extrema_lacks_a_dimension(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        with pytest.raises(ValueError, match=_message_about("time")):
            composite_about_extrema(target_data, extrema.isel(time=0, drop=True), **self.kwargs)

    @pytest.mark.parametrize("missing", ["time", "latitude", "longitude"])
    def test_raises_if_target_lacks_a_dimension(
        self, missing: str, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        bad_target = target_data.rename({missing: "wrong"})

        with pytest.raises(ValueError, match=_message_about(missing)):
            composite_about_extrema(bad_target, extrema, **self.kwargs)

    def test_raises_if_vert_dim_not_in_target(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        with pytest.raises(ValueError, match=_message_about("pressure_level")):
            composite_about_extrema(target_data, extrema, vert_dim_name="pressure_level", **self.kwargs)

    def test_raises_if_custom_time_dim_has_no_coordinate_in_extrema(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        with pytest.raises(ValueError, match=_message_about("valid_time")):
            composite_about_extrema(
                target_data.rename(time="valid_time"),
                extrema.rename(time="valid_time").drop_vars("valid_time"),
                time_dim_name="valid_time",
                **self.kwargs,
            )

    def test_raises_if_time_has_no_coordinate_in_extrema(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        with pytest.raises(ValueError, match=_message_about("time")):
            composite_about_extrema(target_data, extrema.drop_vars("time"), **self.kwargs)

    def test_raises_if_an_extrema_time_step_is_missing_from_target(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        # The third step has two extrema, but is not in the target
        with pytest.raises(ValueError, match=_message_about("time")):
            composite_about_extrema(target_data.isel(time=[0, 1]), extrema, **self.kwargs)

    @pytest.mark.parametrize(
        "dim", [pytest.param("latitude", id="latitude"), pytest.param("longitude", id="longitude")]
    )
    def test_raises_if_grid_is_shifted(self, dim: str, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        shifted = extrema.assign_coords({dim: extrema[dim] + 0.25})

        with pytest.raises(ValueError, match=_message_about(dim)):
            composite_about_extrema(target_data, shifted, **self.kwargs)

    @pytest.mark.parametrize("dim", ["latitude", "longitude"])
    def test_raises_if_extrema_are_on_a_subset_of_the_target_grid(
        self, dim: str, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        subset = extrema.isel({dim: slice(0, -1)})

        with pytest.raises(ValueError, match=_message_about(dim)):
            composite_about_extrema(target_data, subset, **self.kwargs)

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_raises_if_target_has_duplicate_times(
        self, is_lazy: bool, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        """Selecting the steps with extrema would repeat a row, so the output would not match the counts."""
        renamed = target_data.rename(time="valid_time")
        duplicated = renamed.isel(valid_time=[0, 0, 1, 2])
        if is_lazy:
            duplicated = duplicated.chunk({"valid_time": 1})

        with pytest.raises(ValueError, match=_message_about("valid_time")):
            composite_about_extrema(
                duplicated, extrema.rename(time="valid_time"), time_dim_name="valid_time", **self.kwargs
            )

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_int8_local_extrema_gives_the_same_composite_as_bool(
        self, is_lazy: bool, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        as_int = extrema.assign(local_extrema=extrema["local_extrema"].astype(np.int8))
        if is_lazy:
            as_int = as_int.chunk({"time": 1})

        result = composite_about_extrema(target_data, as_int, **self.kwargs)
        expected = composite_about_extrema(target_data, extrema, **self.kwargs)

        assert result.sizes["n_extrema"] == 3  # noqa: PLR2004
        np.testing.assert_array_equal(result.compute().to_numpy(), expected.to_numpy())

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_local_extrema_value_above_one_counts_as_one_centre(
        self, is_lazy: bool, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        as_int = extrema.assign(local_extrema=extrema["local_extrema"].astype(np.int8) * 2)
        if is_lazy:
            as_int = as_int.chunk({"time": 1})

        result = composite_about_extrema(target_data, as_int, **self.kwargs)
        expected = composite_about_extrema(target_data, extrema, **self.kwargs)

        assert result.sizes["n_extrema"] == 3  # noqa: PLR2004
        np.testing.assert_array_equal(result.compute().to_numpy(), expected.to_numpy())

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_region_mask_reads_extrema_filtered_not_extrema_regions(
        self, is_lazy: bool, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        without_regions = extrema.drop_vars("extrema_regions")
        if is_lazy:
            without_regions = without_regions.chunk({"time": 1})

        result = composite_about_extrema(target_data, without_regions, is_only_extrema_region=True, **self.kwargs)
        expected = composite_about_extrema(target_data, extrema, is_only_extrema_region=True, **self.kwargs)

        np.testing.assert_array_equal(result.compute().to_numpy(), expected.to_numpy())

    def test_raises_if_filtered_has_an_extra_dimension(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        extra = extrema.assign(
            extrema_filtered=extrema["extrema_filtered"].expand_dims({"pressure_level": np.array([500.0, 850.0])})
        )

        with pytest.raises(ValueError, match=_message_about("extrema_filtered")):
            composite_about_extrema(target_data, extra, is_only_extrema_region=True, **self.kwargs)

    def test_ignores_odd_filtered_if_only_extrema_region_is_not_requested(
        self, target_data: xr.DataArray, extrema: xr.Dataset
    ) -> None:
        extra = extrema.assign(
            extrema_filtered=extrema["extrema_filtered"].expand_dims({"pressure_level": np.array([500.0, 850.0])})
        )

        result = composite_about_extrema(target_data, extra, is_only_extrema_region=False, **self.kwargs)

        assert result.sizes["n_extrema"] == 3  # noqa: PLR2004

    def test_raises_if_no_step_has_an_extremum(self, target_data: xr.DataArray, extrema: xr.Dataset) -> None:
        no_extrema = extrema.assign(local_extrema=xr.zeros_like(extrema["local_extrema"]))

        with pytest.raises(ValueError, match=_message_about("at least one extremum")):
            composite_about_extrema(target_data, no_extrema, **self.kwargs)


class TestCompositeAboutExtremaInterpolation:
    """Interpolation choice, float64 output for integer input and float32 output for float32 input."""

    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    times: np.ndarray = np.array(["2025-12-29T00", "2025-12-29T06", "2025-12-29T12"], dtype="datetime64[h]")
    # (latitude index, longitude index) of the centre of the extremum of each time step on the lats/lons grid above
    centres_by_step: ClassVar[CentresByStep] = {0: ((25, 30),), 1: ((60, 90),), 2: ((40, 60),)}

    def _scenario(self, values: np.ndarray) -> tuple[xr.DataArray, xr.Dataset]:
        """Target with the given values on the class grid, and one extremum per time step at different places."""
        target = xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times, "latitude": self.lats, "longitude": self.lons},
        )
        return target, _extrema_dataset(self.lats, self.lons, self.times, self.centres_by_step)

    @staticmethod
    def _gaussian_extremum(
        lats: np.ndarray, lons: np.ndarray, lat0: float, lon0: float, sigma: float = 5.0
    ) -> np.ndarray:
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        return np.exp(-((lat_grid - lat0) ** 2 + (lon_grid - lon0) ** 2) / (2 * sigma**2))

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_centre_value_equals_field_at_centre(self, interpolation: CompositeInterpolation) -> None:
        lats = np.arange(30.0, 70.01, 0.25)
        lons = np.arange(-40.0, 20.01, 0.25)
        # The centre is a native grid point, so both schemes must return the field value there exactly
        field = self._gaussian_extremum(lats, lons, lat0=50.0, lon0=-10.0)
        target = xr.DataArray(
            field[None],
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times[:1], "latitude": lats, "longitude": lons},
        )
        extrema = _extrema_dataset(lats, lons, self.times[:1], {0: ((80, 120),)})

        result = composite_about_extrema(
            target,
            extrema,
            interpolation=interpolation,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )
        centre_index = round(self.max_km_extent / self.grid_km_spacing)
        centre_value = result.isel(n_extrema=0, y_km=centre_index, x_km=centre_index).compute().item()
        np.testing.assert_allclose(centre_value, field[80, 120], atol=1e-6)

    def test_griddata_and_bilinear_agree_on_smooth_gaussian(self) -> None:
        lats = np.arange(30.0, 70.01, 0.25)
        lons = np.arange(-40.0, 20.01, 0.25)
        field = self._gaussian_extremum(lats, lons, lat0=50.0, lon0=-10.0)
        target = xr.DataArray(
            field[None],
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times[:1], "latitude": lats, "longitude": lons},
        )
        extrema = _extrema_dataset(lats, lons, self.times[:1], {0: ((80, 120),)})

        composites = {
            interpolation: composite_about_extrema(
                target,
                extrema,
                interpolation=interpolation,
                max_km_extent=self.max_km_extent,
                grid_km_spacing=self.grid_km_spacing,
            ).to_numpy()
            for interpolation in CompositeInterpolation
        }
        griddata = composites[CompositeInterpolation.GRIDDATA]
        bilinear = composites[CompositeInterpolation.BILINEAR]
        assert np.isfinite(griddata).all()
        assert np.isfinite(bilinear).all()
        np.testing.assert_allclose(bilinear, griddata, atol=5e-3)

    def test_bilinear_is_nan_outside_native_grid(self) -> None:
        lats = np.arange(40.0, 60.01, 0.25)
        lons = np.arange(-20.0, 0.01, 0.25)
        target = xr.DataArray(
            np.ones((1, lats.size, lons.size)),
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times[:1], "latitude": lats, "longitude": lons},
        )
        extrema = _extrema_dataset(lats, lons, self.times[:1], {0: ((40, 40),)})
        max_km_extent, grid_km_spacing = 2000.0, 50.0

        result = composite_about_extrema(
            target,
            extrema,
            interpolation=CompositeInterpolation.BILINEAR,
            max_km_extent=max_km_extent,
            grid_km_spacing=grid_km_spacing,
        ).to_numpy()[0]

        # Independent check: inverse-project every km point and see whether it lies inside the native domain
        km_coords = np.arange(-max_km_extent, max_km_extent + 1, grid_km_spacing)
        x_km, y_km = np.meshgrid(km_coords, km_coords)
        ortho = pyproj.Proj(proj="ortho", lat_0=50.0, lon_0=-10.0, units="km", ellps="WGS84")
        new_lons, new_lats = ortho(x_km, y_km, inverse=True)
        lon_offsets = (new_lons + 10.0 + 180.0) % 360.0 - 180.0  # relative to the centre longitude
        margin = 0.05
        is_clearly_inside = (
            (new_lats > lats[0] + margin)
            & (new_lats < lats[-1] - margin)
            & (lon_offsets > lons[0] + 10.0 + margin)
            & (lon_offsets < lons[-1] + 10.0 - margin)
        )
        is_clearly_outside = (
            (new_lats < lats[0] - margin)
            | (new_lats > lats[-1] + margin)
            | (lon_offsets < lons[0] + 10.0 - margin)
            | (lon_offsets > lons[-1] + 10.0 + margin)
        )
        assert is_clearly_inside.any()
        assert is_clearly_outside.any()
        assert np.isnan(result[is_clearly_outside]).all()
        assert np.isfinite(result[is_clearly_inside]).all()

    @pytest.mark.parametrize(
        ("input_dtype", "output_dtype", "tolerance"),
        [
            pytest.param(np.int64, np.float64, 1e-7, id="integer_gives_float64"),
            # Same values as the float64 computation, up to float32 precision
            pytest.param(np.float32, np.float32, 1e-5, id="float32_gives_float32"),
        ],
    )
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_output_dtype_and_values(
        self, interpolation: CompositeInterpolation, input_dtype: type, output_dtype: type, tolerance: float
    ) -> None:
        values = np.random.default_rng(42).normal(scale=50.0, size=(self.times.size, self.lats.size, self.lons.size))
        target, extrema = self._scenario(values.astype(input_dtype))
        assert target.dtype == input_dtype

        result = composite_about_extrema(
            target,
            extrema,
            interpolation=interpolation,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )
        expected = _brute_force_composites(
            target.astype(np.float64), extrema, interpolation, self.max_km_extent, self.grid_km_spacing
        )

        assert result.dtype == output_dtype
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=tolerance, atol=tolerance, equal_nan=True)


class TestCompositeAboutRows:
    @pytest.fixture
    def extrema_and_centres(self, load_mslp_data: xr.DataArray) -> tuple[xr.Dataset, pd.DataFrame]:
        extrema = identify_circular_extrema(load_mslp_data, ExtremaKind.MINIMA, extrema_threshold_value=100000)
        # The extrema are in the order of n_extrema in the output of composite_about_extrema
        indices = _argwhere_extrema(extrema)
        centres = pd.DataFrame(
            {
                "time": extrema["time"].to_numpy()[indices[:, 0]],
                "latitude": load_mslp_data["latitude"].to_numpy()[indices[:, 1]],
                "longitude": load_mslp_data["longitude"].to_numpy()[indices[:, 2]],
                "extrema_id": np.arange(len(indices)),
            }
        ).sample(frac=1, random_state=0)
        return extrema, centres

    @pytest.mark.parametrize(
        ("time_chunk", "num_partitions", "max_centres_per_task"), [(8, 1, 500), (3, 3, 500), (3, 2, 4)]
    )
    def test_griddata_equiv_composite_about_extrema(
        self,
        load_mslp_data: xr.DataArray,
        extrema_and_centres: tuple[xr.Dataset, pd.DataFrame],
        time_chunk: int,
        num_partitions: int,
        max_centres_per_task: int,
    ) -> None:
        extrema, centres = extrema_and_centres
        expected = composite_about_extrema(load_mslp_data, extrema).compute()

        result = composite_about_rows(
            load_mslp_data.chunk(time=time_chunk),
            dd.from_pandas(centres, npartitions=num_partitions),
            carry_columns=["extrema_id"],
            interpolation=CompositeInterpolation.GRIDDATA,
            max_centres_per_task=max_centres_per_task,
        ).compute()

        expected = expected.sel(n_extrema=result["extrema_id"].to_numpy())
        np.testing.assert_array_equal(result["time"].to_numpy(), expected["time"].to_numpy())
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())

    def test_bilinear_close_to_griddata(
        self, load_mslp_data: xr.DataArray, extrema_and_centres: tuple[xr.Dataset, pd.DataFrame]
    ) -> None:
        _, centres = extrema_and_centres
        composites = {
            interpolation: composite_about_rows(
                load_mslp_data.chunk(time=3),
                dd.from_pandas(centres, npartitions=3),
                interpolation=interpolation,
            ).compute()
            for interpolation in CompositeInterpolation
        }
        bilinear = composites[CompositeInterpolation.BILINEAR].to_numpy()
        griddata = composites[CompositeInterpolation.GRIDDATA].to_numpy()
        # griddata can return values just outside the domain (within the convex hull of the projected grid)
        assert not (np.isfinite(bilinear) & np.isnan(griddata)).any()
        both_finite = np.isfinite(bilinear) & np.isfinite(griddata)
        np.testing.assert_allclose(bilinear[both_finite], griddata[both_finite], atol=50)  # Pa

    def test_nearest_vertical_level_and_time_tolerance(self) -> None:
        times = pd.date_range("2025-01-01", periods=4, freq="6h").to_numpy()
        levels = np.array([300.0, 250.0, 200.0])
        lats = np.arange(70, 29.9, -0.5)
        lons = np.arange(-60, 0.1, 0.5)
        data = np.broadcast_to(
            (np.arange(4)[:, None, None, None] * 10 + np.arange(3)[None, :, None, None]).astype(float),
            (4, 3, lats.size, lons.size),
        )
        target = xr.DataArray(
            data,
            dims=("time", "pressure_level", "latitude", "longitude"),
            coords={"time": times, "pressure_level": levels, "latitude": lats, "longitude": lons},
        ).chunk(time=2)
        centres = pd.DataFrame(
            {
                "time": pd.to_datetime(
                    ["2025-01-01T05:00", "2025-01-01T13:00", "2025-01-01T19:00", "2025-01-02T03:00"]
                ).tz_localize("UTC"),
                "latitude": [50.0, 45.0, 55.0, 50.0],
                "longitude": [-30.0, -20.0, -40.0, -30.0],
                "level": [290.0, 210.0, 240.0, 300.0],
                "row": [0, 1, 2, 3],
            }
        )
        result = composite_about_rows(
            target,
            dd.from_pandas(centres, npartitions=2),
            vert_dim_name="pressure_level",
            vert_column="level",
            carry_columns=["row"],
            time_tolerance=np.timedelta64(1, "h"),
            max_km_extent=200,
            grid_km_spacing=50,
        ).compute()

        # Last row is 3h away from the nearest time step
        np.testing.assert_array_equal(result["row"].to_numpy(), [0, 1, 2])
        np.testing.assert_array_equal(result["pressure_level"].to_numpy(), [300.0, 200.0, 250.0])
        np.testing.assert_array_equal(result["time"].to_numpy(), times[[1, 2, 3]])
        np.testing.assert_allclose(result.isel(y_km=4, x_km=4).to_numpy(), [10.0, 22.0, 31.0])

    def test_raises_if_vert_column_missing(self, load_mslp_data: xr.DataArray) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="vert_dim_name and vert_column"):
            composite_about_rows(load_mslp_data.expand_dims(level=[1.0]), centres, vert_dim_name="level")

    def test_raises_if_column_missing(self, load_mslp_data: xr.DataArray) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="missing from centres"):
            composite_about_rows(load_mslp_data, centres)

    @staticmethod
    def _time_index_field(times: np.ndarray) -> xr.DataArray:
        # Value of the field is the index of the time step, so the composite reveals which time step was selected
        lats = np.arange(70, 29.9, -0.5)
        lons = np.arange(-60, 0.1, 0.5)
        return xr.DataArray(
            np.broadcast_to(np.arange(times.size, dtype=float)[:, None, None], (times.size, lats.size, lons.size)),
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": lats, "longitude": lons},
        )

    def test_bilinear_matches_xarray_interp_at_off_grid_centres(self, load_mslp_data: xr.DataArray) -> None:
        rng = np.random.default_rng(3)
        num_centres = 25
        model_times = load_mslp_data["time"].to_numpy()
        centres = pd.DataFrame(
            {
                # Times between the time steps, so the nearest time step has to be selected
                "time": model_times[0] + pd.to_timedelta(rng.uniform(0, 42, num_centres), unit="h").to_numpy(),
                "latitude": rng.uniform(35, 65, num_centres),
                "longitude": rng.uniform(-75, 15, num_centres),
                "row": np.arange(num_centres),
            }
        )
        km_coords = np.arange(-500, 501, 50.0)
        result = composite_about_rows(
            load_mslp_data.chunk(time=3),
            dd.from_pandas(centres, npartitions=3),
            carry_columns=["row"],
            max_km_extent=500,
            grid_km_spacing=50,
        ).compute()

        x_km, y_km = np.meshgrid(km_coords, km_coords)
        for row in result["row"].to_numpy():
            centre = centres.iloc[row]
            ortho = pyproj.Proj(
                proj="ortho", lat_0=centre["latitude"], lon_0=centre["longitude"], units="km", ellps="WGS84"
            )
            target_lons, target_lats = ortho(x_km, y_km, inverse=True)
            expected = (
                load_mslp_data.sel(time=centre["time"], method="nearest")
                .interp(
                    latitude=xr.DataArray(target_lats, dims=("y_km", "x_km")),
                    longitude=xr.DataArray(target_lons, dims=("y_km", "x_km")),
                )
                .to_numpy()
            )
            composited = result.isel(n_centres=int(np.flatnonzero(result["row"].to_numpy() == row)[0]))

            assert composited["time"].to_numpy() == load_mslp_data["time"].sel(time=centre["time"], method="nearest")
            np.testing.assert_array_equal(np.isnan(composited.to_numpy()), np.isnan(expected))
            np.testing.assert_allclose(composited.to_numpy(), expected, rtol=1e-6)

    def test_coordinates_align_with_data_when_computed_separately(self) -> None:
        times = pd.date_range("2025-01-01", periods=6, freq="6h").to_numpy()
        lats = np.arange(70, 29.9, -0.5)
        lons = np.arange(-60, 0.1, 0.5)
        # Linear in latitude, so the centre of each composite is exactly the latitude of its centre
        target = xr.DataArray(
            np.broadcast_to(lats[None, :, None], (times.size, lats.size, lons.size)),
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": lats, "longitude": lons},
        ).chunk(time=2)
        rng = np.random.default_rng(4)
        num_centres = 60
        centres = pd.DataFrame(
            {
                # Many centres share each time step and are spread across partitions. Rows with the same time step
                # are the ones that could be reordered between separate computes
                "time": rng.choice(times, num_centres),
                "latitude": rng.uniform(40, 60, num_centres),
                "longitude": rng.uniform(-50, -10, num_centres),
                "row": np.arange(num_centres),
            }
        )
        result = composite_about_rows(
            target,
            dd.from_pandas(centres, npartitions=4),
            carry_columns=["row"],
            max_km_extent=200,
            grid_km_spacing=50,
            max_centres_per_task=7,
        )
        centre_index = result.sizes["y_km"] // 2

        # Each of these is a separate compute, so the shuffle is evaluated separately for each of them
        data_alone = result.data.compute()
        latitude_alone = result["centre_latitude"].data.compute()
        row_alone = result["row"].data.compute()

        np.testing.assert_allclose(data_alone[:, centre_index, centre_index], latitude_alone, atol=1e-9)
        np.testing.assert_array_equal(latitude_alone, centres["latitude"].to_numpy()[row_alone])
        np.testing.assert_array_equal(np.sort(row_alone), np.arange(num_centres))

        # Computing again gives the same result in the same order
        recomputed = result.compute()
        np.testing.assert_array_equal(recomputed.to_numpy(), data_alone)
        np.testing.assert_array_equal(recomputed["row"].to_numpy(), row_alone)

    @pytest.mark.parametrize(
        "centre_times",
        [
            pytest.param(pd.Series(pd.to_datetime(["2025-01-01T06:00"])), id="naive_assumed_utc"),
            pytest.param(pd.Series(pd.to_datetime(["2025-01-01T06:00"]).tz_localize("UTC")), id="utc"),
            pytest.param(pd.Series(pd.to_datetime(["2025-01-01T01:00"]).tz_localize("America/New_York")), id="non_utc"),
            pytest.param(pd.Series(["2025-01-01T07:00+01:00"]), id="string_with_offset"),
            pytest.param(pd.Series(["2025-01-01 06:00"]), id="naive_string"),
        ],
    )
    def test_centre_times_normalised_to_utc(self, centre_times: pd.Series) -> None:
        times = pd.date_range("2025-01-01", periods=4, freq="6h").to_numpy()
        centres = pd.DataFrame({"time": centre_times, "latitude": [50.0], "longitude": [-30.0]})
        result = composite_about_rows(
            self._time_index_field(times).chunk(time=2),
            dd.from_pandas(centres, npartitions=1),
            # Only an exact match with 2025-01-01T06:00 UTC is kept
            time_tolerance=np.timedelta64(0, "s"),
            max_km_extent=100,
            grid_km_spacing=50,
        ).compute()

        np.testing.assert_array_equal(result["time"].to_numpy(), times[[1]])
        np.testing.assert_allclose(result.to_numpy(), 1.0)

    def test_time_chunks_without_centres(self, load_mslp_data: xr.DataArray) -> None:
        rng = np.random.default_rng(5)
        num_centres = 12
        model_times = load_mslp_data["time"].to_numpy()
        centres = pd.DataFrame(
            {
                # Only time steps 2 and 5, so 6 of the 8 time chunks are empty
                "time": rng.choice(model_times[[2, 5]], num_centres),
                "latitude": rng.uniform(40, 60, num_centres),
                "longitude": rng.uniform(-60, 0, num_centres),
                "row": np.arange(num_centres),
            }
        )
        composite = functools.partial(
            composite_about_rows, carry_columns=["row"], max_km_extent=300, grid_km_spacing=50
        )
        result = composite(load_mslp_data.chunk(time=1), dd.from_pandas(centres, npartitions=3))
        # Only the non-empty time chunks produce blocks
        assert len(result.data.chunks[0]) == 2  # noqa: PLR2004

        result = result.compute()
        expected = composite(load_mslp_data.chunk(time=-1), dd.from_pandas(centres, npartitions=1)).compute()
        assert result.sizes["n_centres"] == num_centres
        result = result.isel(n_centres=np.argsort(result["row"].to_numpy()))
        expected = expected.isel(n_centres=np.argsort(expected["row"].to_numpy()))
        np.testing.assert_array_equal(result["time"].to_numpy(), expected["time"].to_numpy())
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())

    def test_raises_if_target_has_unexpected_dims(self, load_mslp_data: xr.DataArray) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="Expected target_data to have dimensions"):
            composite_about_rows(load_mslp_data.expand_dims(level=[1.0]), centres)

    @pytest.mark.parametrize("max_centres_per_task", [0, -1])
    def test_raises_if_max_centres_per_task_not_positive(
        self, load_mslp_data: xr.DataArray, max_centres_per_task: int
    ) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="max_centres_per_task must be positive"):
            composite_about_rows(load_mslp_data, centres, max_centres_per_task=max_centres_per_task)

    def test_raises_if_no_centres_within_time_range(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame({"time": pd.to_datetime(["2000-01-01T00:00"]), "latitude": [50.0], "longitude": [-30.0]})
        with pytest.raises(ValueError, match="no centres within the time range"):
            composite_about_rows(
                load_mslp_data, dd.from_pandas(centres, npartitions=1), time_tolerance=np.timedelta64(1, "h")
            )

    @staticmethod
    def _time_and_level_field() -> xr.DataArray:
        times = pd.date_range("2025-01-01", periods=6, freq="6h").to_numpy()
        levels = np.array([300.0, 250.0, 200.0, 150.0])
        lats = np.arange(70, 29.9, -0.5)
        lons = np.arange(-60, 0.1, 0.5)
        # Depends on every dimension, so selecting the wrong time step or level gives a different value
        data = (
            np.arange(times.size)[:, None, None, None] * 1000.0
            + np.arange(levels.size)[None, :, None, None] * 100.0
            + lats[None, None, :, None]
            + lons[None, None, None, :] / 10
        )
        return xr.DataArray(
            data,
            dims=("time", "pressure_level", "latitude", "longitude"),
            coords={"time": times, "pressure_level": levels, "latitude": lats, "longitude": lons},
        )

    @staticmethod
    def _random_centres_with_level(target: xr.DataArray, num_centres: int, seed: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        times = target["time"].to_numpy()
        return pd.DataFrame(
            {
                "time": rng.choice(times, num_centres),
                "latitude": rng.uniform(40, 60, num_centres),
                "longitude": rng.uniform(-50, -10, num_centres),
                "level": rng.uniform(140, 310, num_centres),
                "row": np.arange(num_centres),
            }
        )

    def test_group_by_vertical_matches_group_by_time(self) -> None:
        target = self._time_and_level_field()
        centres = self._random_centres_with_level(target, num_centres=40, seed=9)
        composite = functools.partial(
            composite_about_rows,
            vert_dim_name="pressure_level",
            vert_column="level",
            carry_columns=["row"],
            max_km_extent=200,
            grid_km_spacing=50,
            max_centres_per_task=7,
        )

        by_vertical = composite(
            target.chunk(pressure_level=1), dd.from_pandas(centres, npartitions=3), group_dim_name="pressure_level"
        ).compute()
        by_time = composite(
            target.chunk(time=2), dd.from_pandas(centres, npartitions=3), group_dim_name="time"
        ).compute()

        assert by_vertical.sizes["n_centres"] == by_time.sizes["n_centres"] == len(centres)
        by_vertical = by_vertical.isel(n_centres=np.argsort(by_vertical["row"].to_numpy()))
        by_time = by_time.isel(n_centres=np.argsort(by_time["row"].to_numpy()))
        for coord in ("time", "pressure_level", "centre_latitude", "centre_longitude"):
            np.testing.assert_array_equal(by_vertical[coord].to_numpy(), by_time[coord].to_numpy())
        np.testing.assert_array_equal(by_vertical.to_numpy(), by_time.to_numpy())

        # The selected time step and level are encoded in the value at the centre of each composite
        centre_index = by_vertical.sizes["y_km"] // 2
        time_index = np.searchsorted(target["time"].to_numpy(), by_vertical["time"].to_numpy())
        level_index = np.argmax(
            target["pressure_level"].to_numpy() == by_vertical["pressure_level"].to_numpy()[:, None], axis=1
        )
        np.testing.assert_allclose(
            by_vertical.isel(y_km=centre_index, x_km=centre_index).to_numpy(),
            time_index * 1000.0
            + level_index * 100.0
            + by_vertical["centre_latitude"].to_numpy()
            + by_vertical["centre_longitude"].to_numpy() / 10,
        )

    def test_group_by_vertical_has_one_block_per_non_empty_vertical_chunk(self) -> None:
        target = self._time_and_level_field()
        centres = self._random_centres_with_level(target, num_centres=30, seed=10)
        # Only levels 250 and 150 are nearest to these centres
        centres["level"] = np.where(np.arange(len(centres)) % 2 == 0, 255.0, 160.0)
        result = composite_about_rows(
            target.chunk(pressure_level=1),
            dd.from_pandas(centres, npartitions=2),
            vert_dim_name="pressure_level",
            vert_column="level",
            group_dim_name="pressure_level",
            max_km_extent=100,
            grid_km_spacing=50,
        )
        assert len(result.data.chunks[0]) == 2  # noqa: PLR2004

    def test_group_dim_defaults_to_time(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame(
            {"time": load_mslp_data["time"].to_numpy()[[1, 5]], "latitude": [50.0, 45.0], "longitude": [-30.0, 0.0]}
        )
        composite = functools.partial(composite_about_rows, max_km_extent=100, grid_km_spacing=50)
        default = composite(load_mslp_data.chunk(time=2), dd.from_pandas(centres, npartitions=1))
        explicit = composite(
            load_mslp_data.chunk(time=2), dd.from_pandas(centres, npartitions=1), group_dim_name="time"
        )
        assert default.data.chunks == explicit.data.chunks
        xr.testing.assert_identical(default.compute(), explicit.compute())

    @pytest.mark.parametrize(
        ("group_dim_name", "add_ensemble_dim", "vert_dim_name", "match"),
        [
            pytest.param("pressure_level", False, None, "to be a dimension of target_data", id="not_a_dimension"),
            pytest.param("latitude", False, None, "Cannot group by the horizontal dimension", id="latitude"),
            pytest.param("longitude", False, None, "Cannot group by the horizontal dimension", id="longitude"),
            pytest.param("ensemble", True, None, "to be either time_dim_name", id="neither_time_nor_vertical"),
            pytest.param(
                "pressure_level", True, None, "to be either time_dim_name", id="vertical_without_vert_dim_name"
            ),
        ],
    )
    def test_raises_if_group_dim_invalid(
        self,
        load_mslp_data: xr.DataArray,
        group_dim_name: str,
        add_ensemble_dim: bool,
        vert_dim_name: str | None,
        match: str,
    ) -> None:
        target = load_mslp_data
        if add_ensemble_dim:
            target = target.expand_dims({"ensemble": [0], "pressure_level": [500.0]})
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match=match):
            composite_about_rows(target, centres, group_dim_name=group_dim_name, vert_dim_name=vert_dim_name)

    def test_class_on_dataset_matches_composite_about_rows(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame(
            {
                "time": load_mslp_data["time"].to_numpy()[[1, 5, 6]],
                "latitude": [50.0, 45.0, 55.0],
                "longitude": [-30.0, 0.0, -10.0],
            }
        )
        dataset = xr.Dataset({"mslp": load_mslp_data, "mslp_doubled": 2 * load_mslp_data}).chunk(time=3)
        kwargs: dict[str, Any] = {"max_km_extent": 100, "grid_km_spacing": 50, "max_centres_per_task": 2}
        composite = DataFramePointCompositor.from_centres(dataset, dd.from_pandas(centres, npartitions=2), **kwargs)

        result = dataset.map(composite).compute()
        for name, field in dataset.data_vars.items():
            expected = composite_about_rows(field, dd.from_pandas(centres, npartitions=2), **kwargs).compute()
            # Dataset.map() copies the attributes of the dataset's coordinates, e.g. those of time
            xr.testing.assert_equal(result[name], expected.rename(name))

        # A field that is not chunked like the template is rechunked to match it
        xr.testing.assert_equal(composite(load_mslp_data).compute(), result["mslp"])

    def test_class_raises_if_coordinates_differ(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame(
            {"time": load_mslp_data["time"].to_numpy()[[1]], "latitude": [50.0], "longitude": [-30.0]}
        )
        composite = DataFramePointCompositor.from_centres(
            load_mslp_data, dd.from_pandas(centres, npartitions=1), max_km_extent=100, grid_km_spacing=50
        )
        with pytest.raises(ValueError, match="Coordinate 'time' of target_data differs"):
            composite(load_mslp_data.isel(time=slice(1, None)))
        with pytest.raises(ValueError, match="Expected target_data to have dimensions"):
            composite(load_mslp_data.expand_dims(level=[1.0]))


class TestCompositeAboutExtremaTrailingDims:
    """Vertical levels and xr.Dataset input, matched against the 2D call per level and per variable."""

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    times: np.ndarray = np.array(["2025-12-29T00", "2025-12-29T06"], dtype="datetime64[h]")
    levels: np.ndarray = np.array([850.0, 500.0, 300.0])
    names: tuple[str, ...] = ("geopotential", "temperature", "u_wind")
    # Two extrema in the first time step, out of row-major order, and one in the second
    centres_by_step: ClassVar[CentresByStep] = {0: ((40, 60), (25, 30)), 1: ((50, 100),)}
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    chunk_cases = (
        pytest.param({"latitude": 20, "longitude": 50}, id="lat_lon"),
        pytest.param({"pressure_level": 1}, id="level"),
        pytest.param({"pressure_level": 2, "latitude": 40, "longitude": 15}, id="level_lat_lon"),
    )

    @classmethod
    def _extrema(cls) -> xr.Dataset:
        return _extrema_dataset(cls.lats, cls.lons, cls.times, cls.centres_by_step)

    @classmethod
    def _dataset(cls, *, with_levels: bool) -> xr.Dataset:
        rng = np.random.default_rng(42)
        dims: tuple[str, ...] = ("time", "latitude", "longitude")
        shape: tuple[int, ...] = (cls.times.size, cls.lats.size, cls.lons.size)
        coords: dict[str, np.ndarray] = {"time": cls.times, "latitude": cls.lats, "longitude": cls.lons}
        if with_levels:
            dims = ("time", "pressure_level", "latitude", "longitude")
            shape = (cls.times.size, cls.levels.size, cls.lats.size, cls.lons.size)
            coords["pressure_level"] = cls.levels
        return xr.Dataset({name: xr.DataArray(rng.normal(size=shape), dims=dims, coords=coords) for name in cls.names})

    def _composite[T: (xr.DataArray, xr.Dataset)](
        self,
        target: T,
        *,
        vert_dim_name: str | None = "pressure_level",
        interpolation: CompositeInterpolation = CompositeInterpolation.GRIDDATA,
    ) -> T:
        return composite_about_extrema(
            target,
            self._extrema(),
            vert_dim_name=vert_dim_name,
            interpolation=interpolation,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )

    def _assert_matches_per_level(
        self,
        result: xr.DataArray,
        target: xr.DataArray,
        interpolation: CompositeInterpolation = CompositeInterpolation.GRIDDATA,
    ) -> None:
        """Compare with each level composited separately by the two dimensional call."""
        expected = np.stack(
            [
                self._composite(
                    target.sel(pressure_level=level, drop=True), vert_dim_name=None, interpolation=interpolation
                ).to_numpy()
                for level in self.levels
            ],
            axis=1,
        )
        actual = result.compute().transpose("n_extrema", "pressure_level", "y_km", "x_km").to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True)

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_each_interpolation_matches_each_level_separately(self, interpolation: CompositeInterpolation) -> None:
        target = self._dataset(with_levels=True)["temperature"]
        result = self._composite(target, interpolation=interpolation)
        np.testing.assert_array_equal(result["pressure_level"].to_numpy(), self.levels)
        self._assert_matches_per_level(result, target, interpolation=interpolation)

    @pytest.mark.parametrize("chunks", chunk_cases)
    def test_chunked_dataarray_matches_single_chunk(self, chunks: dict[str, int]) -> None:
        target = self._dataset(with_levels=True)["temperature"]
        self._assert_matches_per_level(self._composite(target.chunk(chunks)), target)

    @pytest.mark.parametrize("chunks", [pytest.param(None, id="unchunked"), *chunk_cases])
    def test_dataset_matches_each_variable_and_level_separately(self, chunks: dict[str, int] | None) -> None:
        dataset = self._dataset(with_levels=True)
        result = self._composite(dataset if chunks is None else dataset.chunk(chunks))
        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == set(self.names)
        for name in self.names:
            self._assert_matches_per_level(result[name], dataset[name])

    def test_dataset_with_one_variable_chunked_matches_each_variable_separately(self) -> None:
        dataset = self._dataset(with_levels=True)
        mixed = dataset.assign(temperature=dataset["temperature"].chunk({"latitude": 30, "longitude": 45}))
        result = self._composite(mixed)
        assert isinstance(result, xr.Dataset)
        for name in self.names:
            self._assert_matches_per_level(result[name], dataset[name])

    def test_raises_if_variables_have_different_dimensions(self) -> None:
        with_levels = self._dataset(with_levels=True)
        without_levels = self._dataset(with_levels=False)
        dataset = xr.Dataset({"geopotential": with_levels["geopotential"], "u_wind": without_levels["u_wind"]})
        with pytest.raises(ValueError, match="dimensions"):
            self._composite(dataset)


# Time steps of the step-count scenarios. Each scenario maps the index of a time step to the indices of the extrema in
# it, as indices into the centres of the test class. Time steps that are not in a scenario have no extrema.
_STEP_TIMES: np.ndarray = np.array(
    ["2025-12-29T00", "2025-12-29T06", "2025-12-29T12", "2025-12-29T18"], dtype="datetime64[h]"
)
_STEP_SCENARIOS: dict[str, dict[int, tuple[int, ...]]] = {
    "one_per_step": {0: (0,), 1: (1,), 2: (2,)},  # the fourth time step has no extrema
    "several_per_step": {0: (0, 2, 3), 2: (1, 4)},  # time steps 1 and 3 have no extrema
    "one_extremum": {2: (0,)},  # three of the four time steps have no extrema
    "outlier_step": {0: (0,), 1: (1, 2, 3, 4, 5, 6, 7), 2: (8,)},  # time step 1 has seven extrema, the others have one
}


def _step_target(lats: np.ndarray, lons: np.ndarray, seed: int = 42) -> xr.DataArray:
    """Seeded random field on the step-count time steps."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(_STEP_TIMES.size, lats.size, lons.size))
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={"time": _STEP_TIMES, "latitude": lats, "longitude": lons},
    )


def _step_extrema(lats: np.ndarray, lons: np.ndarray, scenario: str, centres: Sequence[tuple[int, int]]) -> xr.Dataset:
    """Extrema with the extrema of a step-count scenario, using ``centres`` for the centre of each extremum."""
    centres_by_step = {step: tuple(centres[i] for i in indices) for step, indices in _STEP_SCENARIOS[scenario].items()}
    return _extrema_dataset(lats, lons, _STEP_TIMES, centres_by_step)


class TestCompositeAboutExtremaStepCounts:
    """Time steps with none, one, several and an outlier number of extrema match the brute-force reference."""

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # (latitude index, longitude index) of each extremum centre, used by index in the scenarios
    centres: tuple[tuple[int, int], ...] = (
        (40, 60),
        (25, 30),
        (60, 90),
        (50, 40),
        (35, 70),
        (45, 50),
        (30, 80),
        (55, 20),
        (42, 44),
    )

    def _scenario(self, scenario: str) -> tuple[xr.DataArray, xr.Dataset]:
        target = _step_target(self.lats, self.lons)
        extrema = _step_extrema(self.lats, self.lons, scenario, self.centres)
        return target, extrema

    @pytest.mark.parametrize("is_only_extrema_region", [False, True])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_matches_brute_force_per_extremum(
        self, scenario: str, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        target, extrema = self._scenario(scenario)
        result = composite_about_extrema(
            target,
            extrema,
            interpolation=interpolation,
            is_only_extrema_region=is_only_extrema_region,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )
        expected = _brute_force_composites(
            target,
            extrema,
            interpolation,
            is_only_extrema_region=is_only_extrema_region,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )

        extrema_indices = _argwhere_extrema(extrema)
        km_coords = np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing)
        assert result.dims == ("n_extrema", "y_km", "x_km")
        np.testing.assert_array_equal(result["n_extrema"].to_numpy(), np.arange(len(extrema_indices)))
        np.testing.assert_array_equal(result["time"].to_numpy(), _STEP_TIMES[extrema_indices[:, 0]])
        np.testing.assert_array_equal(result["y_km"].to_numpy(), km_coords)
        np.testing.assert_array_equal(result["x_km"].to_numpy(), km_coords)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10, equal_nan=True)
        if is_only_extrema_region:
            assert np.isnan(result.to_numpy()).any()  # the mask changes something, so the comparison is not vacuous

    def test_extrema_in_the_same_row_are_ordered_by_longitude(self) -> None:
        """Two extrema in the same row of the grid are ordered by longitude."""
        target = _step_target(self.lats, self.lons)
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {1: ((40, 90), (40, 20))})

        result = composite_about_extrema(
            target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing
        )

        middle = round(self.max_km_extent / self.grid_km_spacing)
        at_middle = result.isel(y_km=middle, x_km=middle).to_numpy()
        np.testing.assert_allclose(at_middle, target.to_numpy()[1, 40, [20, 90]], atol=1e-6)


class TestCompositeAboutExtremaRegionMask:
    """Masking the field to the region of each extremum, with GRIDDATA and BILINEAR.

    The region of an extremum is where ``extrema_filtered`` equals its value at the centre, so the region of a
    neighbouring extremum is masked in the composite about this extremum.
    """

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    kwargs: ClassVar[dict[str, Any]] = {"max_km_extent": max_km_extent, "grid_km_spacing": grid_km_spacing}

    def test_region_masking_bilinear_has_nan_rim(self) -> None:
        """With BILINEAR, a km point is only finite if all four native corners of its stencil are finite, so a point is
        finite only where the whole 3 x 3 region around the centre is. Points just outside the region are NaN, a rim
        that the unmasked composite does not have.
        """
        target = _step_target(self.lats, self.lons)
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60),)})
        kwargs: dict[str, Any] = {"interpolation": CompositeInterpolation.BILINEAR, **self.kwargs}

        masked = composite_about_extrema(target, extrema, is_only_extrema_region=True, **kwargs).to_numpy()[0]
        unmasked = composite_about_extrema(target, extrema, is_only_extrema_region=False, **kwargs).to_numpy()[0]
        expected = _brute_force_composites(
            target,
            extrema,
            CompositeInterpolation.BILINEAR,
            is_only_extrema_region=True,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )[0]
        np.testing.assert_allclose(masked, expected, rtol=1e-10, equal_nan=True)

        # The region spans the centre latitude plus or minus one native cell (0.5 degrees)
        centre_lat = float(self.lats[40])
        km_coords = np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing)
        x_km, y_km = np.meshgrid(km_coords, km_coords)
        ortho = pyproj.Proj(proj="ortho", lat_0=centre_lat, lon_0=float(self.lons[60]), units="km", ellps="WGS84")
        _, new_lats = ortho(x_km, y_km, inverse=True)
        is_finite = np.isfinite(masked)
        assert is_finite.any()
        assert np.abs(new_lats[is_finite] - centre_lat).max() <= 0.5 + 1e-9
        assert (np.isfinite(unmasked) & ~is_finite).any()

    def _project_masked(
        self, field: np.ndarray, mask: np.ndarray, lat_idx: int, lon_idx: int, interpolation: CompositeInterpolation
    ) -> np.ndarray:
        """Independent reference: the field kept inside ``mask``, projected about one centre with the kernels."""
        return _project_with_interpolation(
            np.where(mask, field, np.nan),
            np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing),
            float(self.lats[lat_idx]),
            float(self.lons[lon_idx]),
            self.lats,
            self.lons,
            interpolation=interpolation,
            is_lon_periodic=False,
            lat_lon_buffer=0.5,
        )

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_neighbouring_extremas_region_is_masked(self, interpolation: CompositeInterpolation) -> None:
        """Two extrema of one time step, about 10 grid cells apart: the composite about each one shows only its own
        region, although the other region is within its km grid.
        """
        target = _step_target(self.lats, self.lons)
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60), (40, 70))})
        kwargs: dict[str, Any] = {"interpolation": interpolation, **self.kwargs}

        result = composite_about_extrema(target, extrema, is_only_extrema_region=True, **kwargs).to_numpy()

        # Independent expectation: the 3 x 3 regions, written out by hand
        first_region = np.zeros((self.lats.size, self.lons.size), dtype=bool)
        first_region[39:42, 59:62] = True
        second_region = np.zeros_like(first_region)
        second_region[39:42, 69:72] = True
        field = target.to_numpy()[0]
        for extremum, (lon_idx, own_region) in enumerate(((60, first_region), (70, second_region))):
            expected = self._project_masked(field, own_region, 40, lon_idx, interpolation)
            np.testing.assert_allclose(result[extremum], expected, rtol=1e-10, equal_nan=True)
        # Not vacuous: masking to both regions would show the other region in the composite about the first extremum
        both = self._project_masked(field, first_region | second_region, 40, 60, interpolation)
        assert (np.isfinite(both) & np.isnan(result[0])).any()

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_overlapping_regions_are_split_by_their_filtered_values(
        self, interpolation: CompositeInterpolation
    ) -> None:
        """Two extrema one cell apart: where their 3 x 3 regions overlap, the second one's filtered value wins, except
        at the first one's centre. Each extremum is composited over the pixels with its own filtered value.
        """
        target = _step_target(self.lats, self.lons)
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60), (40, 61))})
        kwargs: dict[str, Any] = {"interpolation": interpolation, **self.kwargs}

        result = composite_about_extrema(target, extrema, is_only_extrema_region=True, **kwargs).to_numpy()

        first_region = np.zeros((self.lats.size, self.lons.size), dtype=bool)
        first_region[39:42, 59] = True
        first_region[40, 60] = True
        second_region = np.zeros_like(first_region)
        second_region[39:42, 60:63] = True
        second_region[40, 60] = False
        field = target.to_numpy()[0]
        for extremum, (lon_idx, own_region) in enumerate(((60, first_region), (61, second_region))):
            expected = self._project_masked(field, own_region, 40, lon_idx, interpolation)
            np.testing.assert_allclose(result[extremum], expected, rtol=1e-10, equal_nan=True)

    def test_extrema_with_equal_filtered_values_share_their_regions(self) -> None:
        """The extrema filter cannot tell extrema with one value apart, so each is composited over both regions."""
        target = _step_target(self.lats, self.lons)
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60), (40, 70))})
        extrema["extrema_filtered"][0, 39:42, 69:72] = 1.0  # The value of the first extremum's region
        kwargs: dict[str, Any] = {"interpolation": CompositeInterpolation.BILINEAR, **self.kwargs}

        result = composite_about_extrema(target, extrema, is_only_extrema_region=True, **kwargs).to_numpy()

        both = np.zeros((self.lats.size, self.lons.size), dtype=bool)
        both[39:42, 59:62] = True
        both[39:42, 69:72] = True
        field = target.to_numpy()[0]
        for extremum, lon_idx in enumerate((60, 70)):
            expected = self._project_masked(field, both, 40, lon_idx, CompositeInterpolation.BILINEAR)
            np.testing.assert_allclose(result[extremum], expected, rtol=1e-10, equal_nan=True)

    def test_other_extrema_do_not_change_the_composite_of_an_extremum(self) -> None:
        """An extremum's composite only depends on its own region, whatever other extrema its step has."""
        target = _step_target(self.lats, self.lons)
        # Same place in steps 0 and 1, plus a second extremum in step 1 only
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60),), 1: ((40, 60), (40, 70))})

        result = composite_about_extrema(target, extrema, is_only_extrema_region=True, **self.kwargs).to_numpy()

        alone = composite_about_extrema(
            target,
            _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((40, 60),), 1: ((40, 60),)}),
            is_only_extrema_region=True,
            **self.kwargs,
        ).to_numpy()
        np.testing.assert_allclose(result[:2], alone, rtol=1e-10, equal_nan=True)


class TestCompositeAboutExtremaBilinearWindow:
    """Bilinear compositing builds its interpolator on a window around each centre, not on the whole globe."""

    lats: np.ndarray = np.arange(-90.0, 90.01, 0.5)
    lons: np.ndarray = np.arange(-180.0, 180.0, 0.5)

    def test_interpolator_grid_is_window_sized(self, mocker: "MockerFixture") -> None:
        target = _step_target(self.lats, self.lons)
        # Centre at 50 degrees north, 30 degrees west, on the first time step
        extrema = _extrema_dataset(self.lats, self.lons, _STEP_TIMES, {0: ((280, 300),)})
        real_interpolator = si.RegularGridInterpolator
        spy = mocker.patch("scipy.interpolate.RegularGridInterpolator", side_effect=real_interpolator)

        composite_about_extrema(
            target,
            extrema,
            interpolation=CompositeInterpolation.BILINEAR,
            max_km_extent=1000.0,
            grid_km_spacing=50.0,
        ).compute()

        assert len(spy.call_args_list) > 0
        for call in spy.call_args_list:
            grid_lats, grid_lons = call.args[0]
            assert len(grid_lats) < self.lats.size / 4
            assert len(grid_lons) < self.lons.size / 4


def _key_name(key: Any) -> str:
    """Dask name of a graph key, e.g. ``"getitem"`` for ``("getitem-<token>", 0, 1)``."""
    head = key[0] if isinstance(key, tuple) else key
    return str(head).split("-")[0]


def _dependent_counts(graph: dict[Any, Any]) -> Counter[Any]:
    """Number of distinct tasks in the graph that read each key."""
    counts: Counter[Any] = Counter()
    for task in graph.values():
        counts.update(get_dependencies(graph, task=task))
    return counts


def _embedded_arrays(obj: Any) -> Iterator[np.ndarray]:
    """Every numpy array inside a task, including those held by a partial's arguments or keywords."""
    if isinstance(obj, np.ndarray):
        yield obj
    elif isinstance(obj, tuple | list):
        for item in obj:
            yield from _embedded_arrays(item)
    elif isinstance(obj, dict):
        for item in obj.values():
            yield from _embedded_arrays(item)
    elif isinstance(obj, functools.partial):
        yield from _embedded_arrays((obj.args, obj.keywords))


class TestCompositeAboutExtremaGraph:
    """Structure of the dask graph built by composite_about_extrema, with one time step per field chunk.

    The extrema are lazy, with one chunk per time step, as ``identify_circular_extrema`` returns for lazy input, unless
    a test says otherwise.
    """

    lats: np.ndarray = np.arange(-50.0, 50.0, 0.5)
    lons: np.ndarray = np.arange(-100.0, 100.0, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # (latitude index, longitude index) of each extremum centre, used by index in the scenarios
    centres: tuple[tuple[int, int], ...] = (
        (100, 200),
        (60, 120),
        (150, 300),
        (120, 80),
        (70, 250),
        (90, 140),
        (40, 60),
        (130, 260),
        (110, 180),
    )

    @classmethod
    def _build(cls, scenario: str, *, lazy_extrema: bool = True) -> tuple[xr.DataArray, xr.DataArray]:
        """Return the chunked target and the lazily composited result for a scenario."""
        target = _step_target(cls.lats, cls.lons).chunk({"time": 1})
        extrema = _step_extrema(cls.lats, cls.lons, scenario, cls.centres)
        if lazy_extrema:
            extrema = extrema.chunk({"time": 1})
        result = composite_about_extrema(
            target, extrema, max_km_extent=cls.max_km_extent, grid_km_spacing=cls.grid_km_spacing
        )
        return target, result

    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_numpy_extrema_build_a_lazy_result_without_computing_the_target(self, scenario: str) -> None:
        """At most one compute (the count of extrema) at build, and none of it touches the target chunks."""
        starts: list[int] = []
        touched_target: list[bool] = []

        target = _step_target(self.lats, self.lons).chunk({"time": 1})
        target_name = target.data.name

        def on_start(dsk: Mapping[Hashable, object]) -> None:
            starts.append(1)
            touched_target.extend(isinstance(key, tuple) and key[0] == target_name for key in dsk)

        extrema = _step_extrema(self.lats, self.lons, scenario, self.centres)
        with Callback(start=on_start):
            result = composite_about_extrema(
                target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing
            )
            assert len(starts) <= 1
            assert isinstance(result.data, da.Array)
            assert not any(touched_target)

        _, reference = self._build(scenario)
        np.testing.assert_allclose(result.compute().to_numpy(), reference.compute().to_numpy(), equal_nan=True)

    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_building_graph_computes_only_the_count_of_extrema(self, scenario: str) -> None:
        starts: list[int] = []

        with Callback(start=lambda _dsk: starts.append(1)):
            _, result = self._build(scenario)
            assert len(starts) == 1  # the count of extrema per time step, which sets the output length

            result.compute()

        assert len(starts) == 2  # noqa: PLR2004 - the count, then the composite

    @pytest.mark.parametrize("lazy_extrema", [False, True])
    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_each_field_chunk_is_read_by_one_task(self, scenario: str, lazy_extrema: bool) -> None:
        """A time step with extrema is read once, however many extrema it has. One without extrema is never read."""
        target, result = self._build(scenario, lazy_extrema=lazy_extrema)
        graph = dict(result.data.__dask_graph__())
        field_keys = [time_block[0][0] for time_block in target.data.__dask_keys__()]
        dependents = _dependent_counts(graph)

        used_steps = set(_STEP_SCENARIOS[scenario])
        expected = [1 if step in used_steps else 0 for step in range(_STEP_TIMES.size)]
        assert [dependents[key] for key in field_keys] == expected

    @pytest.mark.parametrize("expected", [pytest.param(lats, id="latitude"), pytest.param(lons, id="longitude")])
    def test_coordinate_appears_once_in_graph(self, expected: np.ndarray) -> None:
        _, result = self._build("one_per_step")
        graph = dict(result.data.__dask_graph__())
        copies = [
            array
            for task in graph.values()
            for array in _embedded_arrays(task)
            if array.shape == expected.shape and np.array_equal(array, expected)
        ]
        assert len(copies) == 1

    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_no_task_embeds_a_copy_of_a_coordinate(self, scenario: str) -> None:
        """Every non-array task pickles smaller than one copy of the latitude coordinate.

        The coordinate arrays themselves are excluded: each is stored once under its own key, which the previous test
        checks. The check runs on the unoptimized graph: ``dask.optimize`` would fuse the field chunks (640 KB each)
        into the computation tasks regardless of the coordinate structure.
        """
        _, result = self._build(scenario)
        graph = dict(result.data.__dask_graph__())
        largest = max(len(pickle.dumps(task)) for task in graph.values() if not isinstance(task, np.ndarray))
        assert largest < self.lats.nbytes

    @pytest.mark.parametrize("scenario", list(_STEP_SCENARIOS))
    def test_no_array_the_size_of_the_data_is_embedded(self, scenario: str) -> None:
        """Neither the field, nor the masks of the extrema, nor a stack of one mask per extremum is in a task.

        Both the target and the extrema are dask, so no mask is copied into the graph by wrapping a numpy array.
        """
        _, result = self._build(scenario, lazy_extrema=True)
        graph = dict(result.data.__dask_graph__())
        data_chunk_size = self.lats.size * self.lons.size
        too_big = [
            array.shape
            for task in graph.values()
            if not isinstance(task, np.ndarray)
            for array in _embedded_arrays(task)
            if array.size >= data_chunk_size
        ]
        assert too_big == []


class TestCompositeBlockAboutExtrema:
    """One block of time steps, composited about its extrema, given as a ``(k, 3)`` array of (step, row, column)."""

    lats: np.ndarray = np.arange(30.0, 50.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, -9.99, 0.5)
    max_km_extent: float = 500.0
    grid_km_spacing: float = 50.0
    interpolations = pytest.mark.parametrize("interpolation", list(CompositeInterpolation))

    def _field(self, n_steps: int, *trailing: int, seed: int = 42) -> np.ndarray:
        return np.random.default_rng(seed).normal(size=(n_steps, self.lats.size, self.lons.size, *trailing))

    def _centres(self, centres: Sequence[tuple[int, int, int]]) -> np.ndarray:
        """``(k, 3)`` int array of (step, row, column), in row-major order as ``np.argwhere`` gives them."""
        return np.array(sorted(centres), dtype=np.intp).reshape(-1, 3)

    def _composite(
        self,
        field: np.ndarray,
        centres: np.ndarray,
        filtered: np.ndarray | None = None,
        *,
        interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
        out_dtype: type = np.float64,
    ) -> np.ndarray:
        return compositing._composite_block_about_extrema(
            field,
            centres,
            self.lats,
            self.lons,
            filtered,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
            interpolation=interpolation,
            is_lon_periodic=False,
            out_dtype=np.dtype(out_dtype),
            lat_lon_buffer=0.5,
        )

    def _project(
        self, field_of_step: np.ndarray, row: int, column: int, interpolation: CompositeInterpolation
    ) -> np.ndarray:
        """Independent reference: the kernel-level projection about one centre."""
        return _project_with_interpolation(
            field_of_step,
            np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing),
            float(self.lats[row]),
            float(self.lons[column]),
            self.lats,
            self.lons,
            interpolation=interpolation,
            is_lon_periodic=False,
            lat_lon_buffer=0.5,
        )

    @interpolations
    def test_extrema_are_in_row_major_order(self, interpolation: CompositeInterpolation) -> None:
        field = self._field(1)
        # Written out of order on purpose. Row-major visits row 5 first, left to right
        centres = self._centres([(0, 20, 30), (0, 5, 40), (0, 5, 10)])

        result = self._composite(field, centres, interpolation=interpolation)

        assert result.shape[0] == 3  # noqa: PLR2004
        for extremum, (row, column) in enumerate([(5, 10), (5, 40), (20, 30)]):
            np.testing.assert_allclose(
                result[extremum], self._project(field[0], row, column, interpolation), rtol=1e-10
            )

    @interpolations
    def test_block_of_several_steps_uses_each_extremums_own_step(self, interpolation: CompositeInterpolation) -> None:
        field = self._field(3)
        extrema_indices = [(0, 8, 12), (0, 20, 30), (1, 15, 15), (2, 5, 40), (2, 25, 10)]

        result = self._composite(field, self._centres(extrema_indices), interpolation=interpolation)

        assert result.shape[0] == len(extrema_indices)
        for extremum, (step, row, column) in enumerate(extrema_indices):
            np.testing.assert_allclose(
                result[extremum], self._project(field[step], row, column, interpolation), rtol=1e-10, equal_nan=True
            )

    def test_filtered_masks_the_field_to_the_region_of_each_extremum(self) -> None:
        field = self._field(2)
        extrema_indices = [(0, 10, 20), (0, 10, 30), (1, 15, 15)]
        filtered = np.zeros(field.shape)
        own_regions = []
        for k, (step, row, column) in enumerate(extrema_indices):
            filtered[step, row - 1 : row + 2, column - 1 : column + 2] = k + 1
            own_region = np.zeros(field.shape[1:], dtype=bool)
            own_region[row - 1 : row + 2, column - 1 : column + 2] = True
            own_regions.append(own_region)
        original = field.copy()

        result = self._composite(field, self._centres(extrema_indices), filtered)

        for extremum, (step, row, column) in enumerate(extrema_indices):
            masked = np.where(own_regions[extremum], field[step], np.nan)
            np.testing.assert_allclose(
                result[extremum],
                self._project(masked, row, column, CompositeInterpolation.BILINEAR),
                rtol=1e-10,
                equal_nan=True,
            )
        np.testing.assert_array_equal(field, original)

    def test_filtered_masks_every_trailing_slice_alike(self) -> None:
        field = self._field(1, 2)
        filtered = np.zeros(field.shape[:3])
        filtered[0, 9:12, 19:22] = 1.0

        result = self._composite(field, self._centres([(0, 10, 20)]), filtered)

        own_region = filtered[0] == 1.0
        for level in range(2):
            masked = np.where(own_region, field[0, :, :, level], np.nan)
            np.testing.assert_allclose(
                result[0, :, :, level],
                self._project(masked, 10, 20, CompositeInterpolation.BILINEAR),
                rtol=1e-10,
                equal_nan=True,
            )

    @interpolations
    def test_trailing_dimensions_share_the_centre(self, interpolation: CompositeInterpolation) -> None:
        field = self._field(2, 2, 3)
        extrema_indices = [(0, 12, 14), (1, 6, 22), (1, 18, 40)]

        result = self._composite(field, self._centres(extrema_indices), interpolation=interpolation)

        n_km = round(2 * self.max_km_extent / self.grid_km_spacing) + 1
        assert result.shape == (len(extrema_indices), n_km, n_km, 2, 3)
        for extremum, (step, row, column) in enumerate(extrema_indices):
            for level in range(2):
                for variable in range(3):
                    expected = self._project(field[step, :, :, level, variable], row, column, interpolation)
                    np.testing.assert_allclose(
                        result[extremum, :, :, level, variable], expected, rtol=1e-10, equal_nan=True
                    )

    @interpolations
    def test_block_with_a_single_extremum(self, interpolation: CompositeInterpolation) -> None:
        field = self._field(2)

        result = self._composite(
            field,
            self._centres([(1, 14, 33)]),
            interpolation=interpolation,
        )

        assert result.shape[0] == 1
        np.testing.assert_allclose(result[0], self._project(field[1], 14, 33, interpolation), rtol=1e-10)

    def test_output_has_the_given_dtype(self) -> None:
        field = self._field(1).astype(np.float32)

        result = self._composite(
            field,
            self._centres([(0, 10, 10)]),
            out_dtype=np.float32,
        )

        assert result.dtype == np.float32


class TestCompositeAboutExtremaLazy:
    """The result is always lazy, whether the inputs are numpy or dask."""

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    kwargs: ClassVar[dict[str, Any]] = {
        "max_km_extent": 1000.0,
        "grid_km_spacing": 50.0,
        "interpolation": CompositeInterpolation.BILINEAR,
        "is_only_extrema_region": True,
    }

    def _inputs(self, lazy: frozenset[str]) -> tuple[xr.DataArray, xr.Dataset]:
        target = _step_target(self.lats, self.lons)
        extrema = _step_extrema(self.lats, self.lons, "several_per_step", TestCompositeAboutExtremaStepCounts.centres)
        if "target" in lazy:
            target = target.chunk({"time": 1})
        if "extrema" in lazy:
            extrema = extrema.assign(local_extrema=extrema["local_extrema"].chunk({"time": 1}))
        if "region" in lazy:
            extrema = extrema.assign(extrema_filtered=extrema["extrema_filtered"].chunk({"time": 1}))
        return target, extrema

    @pytest.mark.parametrize(
        "lazy",
        [
            pytest.param(frozenset(), id="all_numpy"),
            pytest.param(frozenset({"target"}), id="target"),
            pytest.param(frozenset({"extrema"}), id="extrema"),
            pytest.param(frozenset({"region"}), id="region"),
            pytest.param(frozenset({"target", "extrema", "region"}), id="all_dask"),
        ],
    )
    def test_result_is_lazy_for_any_mix_of_numpy_and_dask_inputs(self, lazy: frozenset[str]) -> None:
        target, extrema = self._inputs(lazy)

        result = composite_about_extrema(target, extrema, **self.kwargs)

        assert isinstance(result.data, da.Array)
        expected = _brute_force_composites(
            target.compute(),
            extrema.compute(),
            CompositeInterpolation.BILINEAR,
            1000.0,
            50.0,
            is_only_extrema_region=True,
        )
        np.testing.assert_allclose(result.compute().to_numpy(), expected, rtol=1e-10, equal_nan=True)

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_dataset_is_lazy_whether_the_target_is_numpy_or_dask(self, is_lazy: bool) -> None:
        target, extrema = self._inputs(frozenset({"target"}) if is_lazy else frozenset())

        result = composite_about_extrema(xr.Dataset({"a": target, "b": target + 1.0}), extrema, **self.kwargs)

        assert all(isinstance(variable.data, da.Array) for variable in result.data_vars.values())


class TestCompositeAboutExtremaChunks:
    """Output chunks along ``n_extrema`` are regular whatever the time chunks of the input, and the extrema of a step
    with many extrema are not lost, duplicated or reordered.
    """

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # A composite is 41 x 41 float64, about 13 kB, so about two extrema fit in a chunk of this size
    chunk_size: str = "30kB"
    chunk_bytes: int = 30_000

    def _composite(
        self, scenario: str, time_chunk: int | None, *, lazy_extrema: bool, reverse_times: bool = False
    ) -> tuple[xr.DataArray, xr.Dataset]:
        target = _step_target(self.lats, self.lons)
        extrema = _step_extrema(self.lats, self.lons, scenario, TestCompositeAboutExtremaStepCounts.centres)
        if reverse_times:
            extrema = extrema.isel(time=slice(None, None, -1))
        if time_chunk is not None:
            target = target.chunk({"time": time_chunk})
        if lazy_extrema:
            extrema = extrema.chunk({"time": time_chunk or 1})
        with dask_config.set({"array.chunk-size": self.chunk_size}):
            result = composite_about_extrema(
                target,
                extrema,
                interpolation=CompositeInterpolation.BILINEAR,
                max_km_extent=self.max_km_extent,
                grid_km_spacing=self.grid_km_spacing,
            )
        return result, extrema

    @pytest.mark.parametrize("lazy_extrema", [False, True])
    @pytest.mark.parametrize("time_chunk", [1, 10], ids=["time_chunk_1", "time_chunk_over_step_count"])
    @pytest.mark.parametrize("scenario", ["one_per_step", "several_per_step", "outlier_step"])
    def test_n_extrema_chunks_are_regular(self, scenario: str, time_chunk: int, lazy_extrema: bool) -> None:
        result, extrema = self._composite(scenario, time_chunk, lazy_extrema=lazy_extrema)

        chunks: tuple[int, ...] = result.data.chunks[0]
        assert len(chunks) > 1
        assert all(chunk == chunks[0] for chunk in chunks[:-1])
        assert chunks[-1] <= chunks[0]
        assert sum(chunks) == len(_argwhere_extrema(extrema))
        assert max(chunk.nbytes for chunk in result.data.blocks) <= self.chunk_bytes

    def test_mask_and_filtered_chunked_differently_from_the_target(self) -> None:
        """Each task gets the mask and filtered blocks of its own steps, whatever their stored chunks are."""
        target = _step_target(self.lats, self.lons)
        extrema = _step_extrema(self.lats, self.lons, "several_per_step", TestCompositeAboutExtremaStepCounts.centres)
        kwargs: dict[str, Any] = {
            "interpolation": CompositeInterpolation.BILINEAR,
            "max_km_extent": self.max_km_extent,
            "grid_km_spacing": self.grid_km_spacing,
            "is_only_extrema_region": True,
        }

        mismatched = composite_about_extrema(
            target.chunk({"time": 2}), extrema.chunk({"time": 3, "latitude": 20}), **kwargs
        )

        np.testing.assert_allclose(
            mismatched.compute().to_numpy(),
            composite_about_extrema(target, extrema, **kwargs).compute().to_numpy(),
            rtol=1e-10,
            equal_nan=True,
        )

    @pytest.mark.parametrize("lazy_extrema", [False, True])
    @pytest.mark.parametrize("time_chunk", [1, 2, None], ids=["time_chunk_1", "time_chunk_2", "numpy"])
    @pytest.mark.parametrize("reverse_times", [False, True], ids=["time_order", "reversed_time_order"])
    def test_lopsided_input_has_one_entry_per_extremum_in_input_order(
        self, reverse_times: bool, time_chunk: int | None, lazy_extrema: bool
    ) -> None:
        """One step with seven extrema and two with one. Extrema are ordered by the time order of the extrema."""
        result, extrema = self._composite(
            "outlier_step",
            time_chunk,
            lazy_extrema=lazy_extrema and time_chunk is not None,
            reverse_times=reverse_times,
        )

        extrema_indices = _argwhere_extrema(extrema)
        expected = _brute_force_composites(
            _step_target(self.lats, self.lons),
            extrema,
            CompositeInterpolation.BILINEAR,
            self.max_km_extent,
            self.grid_km_spacing,
        )
        assert len(extrema_indices) == 9  # noqa: PLR2004
        assert result.sizes["n_extrema"] == len(extrema_indices)
        np.testing.assert_array_equal(result["n_extrema"].to_numpy(), np.arange(len(extrema_indices)))
        np.testing.assert_array_equal(result["time"].to_numpy(), extrema["time"].to_numpy()[extrema_indices[:, 0]])
        np.testing.assert_allclose(result.compute().to_numpy(), expected, rtol=1e-10, equal_nan=True)


class TestDataFramePointCompositorPublicFields:
    def test_only_parameters_are_public_fields(self):
        names = [field.name for field in dataclasses.fields(DataFramePointCompositor)]
        public = {name for name in names if not name.startswith("_")}
        assert public == {"centre_dim_name", "interpolation", "lat_lon_buffer"}


class TestKmGrid:
    valid_cases = ((100.0, 50.0), (100.0, 25.0), (2.0, 0.5), (1500.0, 25.0))
    invalid_values = (0.0, -1.0, np.nan, np.inf, -np.inf)

    @staticmethod
    def _entry_point_inputs() -> tuple[xr.DataArray, xr.Dataset]:
        lats = np.arange(30.0, 70.01, 0.5)
        lons = np.arange(-40.0, 20.01, 0.5)
        times = np.array(["2025-12-29T00", "2025-12-29T06"], dtype="datetime64[h]")
        extrema = _extrema_dataset(lats, lons, times, {0: ((40, 60),)})
        values = np.random.default_rng(42).normal(size=(times.size, lats.size, lons.size))
        target = xr.DataArray(
            values,
            dims=["time", "latitude", "longitude"],
            coords={"time": times, "latitude": lats, "longitude": lons},
        )
        return target, extrema

    @pytest.mark.parametrize(("extent", "spacing"), valid_cases)
    def test_grid_is_symmetric_about_zero(self, extent: float, spacing: float) -> None:
        grid = compositing._km_grid(extent, spacing)
        np.testing.assert_allclose(grid, -grid[::-1], atol=1e-12)
        assert 0.0 in grid

    @pytest.mark.parametrize(("extent", "spacing"), valid_cases)
    def test_grid_ends_exactly_at_extent(self, extent: float, spacing: float) -> None:
        grid = compositing._km_grid(extent, spacing)
        assert grid[0] == -extent
        assert grid[-1] == extent

    @pytest.mark.parametrize(("extent", "spacing"), valid_cases)
    def test_grid_has_whole_number_of_steps_of_spacing(self, extent: float, spacing: float) -> None:
        grid = compositing._km_grid(extent, spacing)
        assert grid.size == 2 * round(extent / spacing) + 1
        np.testing.assert_allclose(np.diff(grid), spacing)

    @pytest.mark.parametrize("bad", invalid_values)
    @pytest.mark.parametrize("which", ["extent", "spacing"])
    def test_raises_for_non_positive_or_non_finite_value(self, which: str, bad: float) -> None:
        extent, spacing = (bad, 50.0) if which == "extent" else (100.0, bad)
        with pytest.raises(ValueError, match=r"finite|positive"):
            compositing._km_grid(extent, spacing)

    @pytest.mark.parametrize(("extent", "spacing"), [(100.0, 30.0), (100.0, 40.0), (10.0, 3.0)])
    def test_raises_if_extent_is_not_whole_multiple_of_spacing(self, extent: float, spacing: float) -> None:
        with pytest.raises(ValueError, match="multiple") as excinfo:
            compositing._km_grid(extent, spacing)
        assert str(extent) in str(excinfo.value)
        assert str(spacing) in str(excinfo.value)

    def test_from_centres_raises_if_extent_is_not_whole_multiple_of_spacing(self) -> None:
        target, _ = self._entry_point_inputs()
        centres = dd.from_pandas(
            pd.DataFrame({"time": target["time"].to_numpy()[[0]], "latitude": [50.0], "longitude": [-30.0]}),
            npartitions=1,
        )
        with pytest.raises(ValueError, match="multiple"):
            DataFramePointCompositor.from_centres(target, centres, max_km_extent=100, grid_km_spacing=30)

    def test_composite_about_extrema_raises_if_extent_is_not_whole_multiple_of_spacing(self) -> None:
        target, extrema = self._entry_point_inputs()
        with pytest.raises(ValueError, match="multiple"):
            composite_about_extrema(target, extrema, max_km_extent=100, grid_km_spacing=30)
