import functools
import pickle
from collections import Counter
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyproj
import pytest
import scipy.interpolate as si
import xarray as xr
from dask import config as dask_config
from dask.core import get_dependencies
from dask.local import get_sync

from rojak.atmosphere._compositing_kernels import (
    bilinear_project_about_centre,
    is_periodic_longitude,
    project_about_centre,
)
from rojak.atmosphere.compositing import (
    CompositeAboutPoints,
    CompositeInterpolation,
    _locate_centre,
    _project_about_centre,
    composite_about_extrema,
    composite_about_points,
)
from rojak.atmosphere.regions import ExtremaKind, identify_and_stack_circular_extrema

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


def _project_about_extremum(
    extrema_mask: np.ndarray,
    data_values: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    max_km_extent: float,
    grid_km_spacing: float,
    int_for_center: int = 2,
) -> np.ndarray:
    """Locate the centre of a single mask and re-project the field about it, as composite_about_extrema does."""
    km_coords = np.arange(-max_km_extent, max_km_extent + 1, grid_km_spacing)
    centre_lat, centre_lon = _locate_centre(extrema_mask, lats, lons, int_for_center=int_for_center)
    return _project_about_centre(
        data_values,
        km_coords,
        centre_lat,
        centre_lon,
        lats,
        lons,
        interpolation=CompositeInterpolation.GRIDDATA,
        is_lon_periodic=is_periodic_longitude(lons),
        lat_lon_buffer=0.5,
    )


class TestLocateCentre:
    target_shape: tuple[int, int] = (161, 441)
    lats: np.ndarray = np.linspace(65.0, 25.0, 161)
    lons: np.ndarray = np.linspace(-100.0, 10.0, 441)

    def test_returns_centre_of_the_marked_pixel(self) -> None:
        mask = np.zeros(self.target_shape, dtype=np.int8)
        mask[8:13, 18:23] = 1
        mask[10, 20] = 2

        assert _locate_centre(mask, self.lats, self.lons, int_for_center=2) == (self.lats[10], self.lons[20])

    def test_returns_nan_when_no_centre(self) -> None:
        centre_lat, centre_lon = _locate_centre(
            np.zeros(self.target_shape, dtype=np.int8), self.lats, self.lons, int_for_center=2
        )

        assert np.isnan(centre_lat)
        assert np.isnan(centre_lon)

    def test_raises_if_multiple_centres(self) -> None:
        mask = np.zeros(self.target_shape, dtype=np.int8)
        mask[10, 20] = 2
        mask[50, 100] = 2  # second centre — invalid

        with pytest.raises(ValueError, match="There should only be one extrema"):
            _locate_centre(mask, self.lats, self.lons, int_for_center=2)

    def test_custom_int_for_center(self) -> None:
        mask = np.zeros(self.target_shape, dtype=np.int8)
        mask[8:13, 18:23] = 1
        mask[10, 20] = 9

        assert _locate_centre(mask, self.lats, self.lons, int_for_center=9) == (self.lats[10], self.lons[20])


class TestProjectAboutExtremum:
    target_shape: tuple[int, int] = (161, 441)
    lats: np.ndarray = np.linspace(65.0, 25.0, 161)
    lons: np.ndarray = np.linspace(-100.0, 10.0, 441)

    def test_output_shape_is_n_km_by_n_km(self) -> None:
        mask = np.zeros(self.target_shape, dtype=np.int8)
        mask[8:13, 18:23] = 1
        mask[10, 20] = 2
        field = np.random.default_rng(42).random(self.target_shape)

        result = _project_about_extremum(mask, field, self.lats, self.lons, 500, 50)

        n_km = len(np.arange(-500, 501, 50))
        assert result.shape == (n_km, n_km)

    def test_centre_of_output_is_not_nan(self, load_mslp_data: xr.DataArray) -> None:
        msl_shape = load_mslp_data.isel(time=0).shape
        mask = np.zeros(msl_shape, dtype=np.int8)
        mask[80, 200] = 2  # centre of the domain
        mask[78:83, 218:223] = 1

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
        mask = np.zeros((lats.size, lons.size), dtype=np.int8)
        mask[np.argmin(np.abs(lats - 50)), np.argmin(np.abs(lons - 179.5))] = 2

        # This used to raise a QhullError as every longitude was selected, including ones not visible in the projection
        result = _project_about_extremum(mask, np.ones(mask.shape), lats, lons, 1000, 50)

        np.testing.assert_allclose(result, 1.0)


class TestCompositeAboutExtrema:
    target_shape: tuple[int, int] = (161, 441)
    lats: np.ndarray = np.linspace(65.0, 25.0, 161)
    lons: np.ndarray = np.linspace(-100.0, 10.0, 441)
    time: np.ndarray = np.array(
        ["2025-12-29T00:00", "2025-12-29T06:00", "2025-12-29T12:00", "2025-12-29T18:00"], dtype="datetime64[h]"
    )

    @pytest.fixture
    def dummy_target_data(self) -> xr.DataArray:
        lat_grid, lon_grid = np.meshgrid(self.lats, self.lons, indexing="ij")
        data = np.stack([lat_grid + lon_grid] * len(self.time), axis=0)
        return xr.DataArray(
            data,
            dims=["time", "latitude", "longitude"],
            coords={
                "time": self.time,
                "latitude": self.lats,
                "longitude": self.lons,
            },
        )

    @pytest.fixture
    def dummy_extrema_data(self) -> xr.DataArray:
        n_extrema = len(self.time)
        data = np.zeros((n_extrema, self.target_shape[0], self.target_shape[1]), dtype=np.int8)

        for i in range(n_extrema):
            data[i, 8:13, 18:23] = 1  # region
            data[i, 10, 20] = 2  # centre

        return xr.DataArray(
            data,
            dims=["n_extrema", "latitude", "longitude"],
            coords={
                "n_extrema": np.arange(n_extrema),
                "time": ("n_extrema", self.time),
                "latitude": self.lats,
                "longitude": self.lons,
            },
        )

    def test_raises_if_lat_lon_missing_from_target(self, dummy_extrema_data: xr.DataArray) -> None:
        bad_target = xr.DataArray(
            np.ones((4, 10)),
            dims=["time", "x"],
            coords={"time": self.time},
        )
        with pytest.raises(ValueError, match="do not contain latitude and longitude"):
            composite_about_extrema(bad_target, dummy_extrema_data)

    def test_raises_if_vert_dim_not_in_target(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray
    ) -> None:
        with pytest.raises(ValueError, match="Expected 'pressure_level' to be present in target_data"):
            composite_about_extrema(dummy_target_data, dummy_extrema_data, vert_dim_name="pressure_level")

    def test_raises_if_n_extrema_not_in_extrema_data(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray
    ) -> None:
        bad_extrema = dummy_extrema_data.rename({"n_extrema": "wrong_dim"})
        with pytest.raises(ValueError, match="Expected 'n_extrema' to be in"):
            composite_about_extrema(dummy_target_data, bad_extrema)

    def test_raises_if_no_extrema(self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray) -> None:
        empty_extrema = dummy_extrema_data.isel(n_extrema=slice(0, 0))
        with pytest.raises(ValueError, match="at least one extrema along 'n_extrema'"):
            composite_about_extrema(dummy_target_data, empty_extrema)

    def test_raises_if_time_not_in_target(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray
    ) -> None:
        bad_target = dummy_target_data.rename({"time": "wrong_time"})
        with pytest.raises(ValueError, match="Expected 'time' to be present in target_data"):
            composite_about_extrema(bad_target, dummy_extrema_data)

    def test_raises_if_time_not_in_extrema_coords(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray
    ) -> None:
        bad_extrema = dummy_extrema_data.drop_vars("time")
        with pytest.raises(ValueError, match="Expected 'time' to be present in extrema_data coords"):
            composite_about_extrema(dummy_target_data, bad_extrema)

    def test_on_mslp_data(self, load_mslp_data: xr.DataArray) -> None:
        extrema_data = identify_and_stack_circular_extrema(
            load_mslp_data, ExtremaKind.MINIMA, extrema_threshold_value=100000
        )
        result = composite_about_extrema(load_mslp_data, extrema_data)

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

        # Taking the mean over `n_extrema` should not result in any NaNs
        msl_composite_mean = result.mean(dim="n_extrema", skipna=True) / 100
        assert not np.isnan(msl_composite_mean).any()

    def test_is_only_extrema_region_applies_where(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray, mocker: "MockerFixture"
    ) -> None:
        mock_where = mocker.patch.object(xr.DataArray, "where", autospec=True, side_effect=xr.DataArray.where)
        composite_about_extrema(dummy_target_data, dummy_extrema_data, is_only_extrema_region=True)

        mock_where.assert_called_once()

    def test_is_only_extrema_region_false_does_not_apply_where(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray, mocker: "MockerFixture"
    ) -> None:
        mock_where = mocker.patch.object(xr.DataArray, "where", wraps=xr.DataArray.where)
        composite_about_extrema(dummy_target_data, dummy_extrema_data, is_only_extrema_region=False)
        mock_where.assert_not_called()

    def test_with_vertical_dimension(
        self, dummy_target_data: xr.DataArray, dummy_extrema_data: xr.DataArray, mocker: "MockerFixture"
    ) -> None:
        pressure = np.array([500.0, 850.0])
        target_4d = dummy_target_data.expand_dims({"pressure_level": pressure})
        result = composite_about_extrema(
            target_4d,
            dummy_extrema_data,
            vert_dim_name="pressure_level",
        )
        assert "pressure_level" in result.coords
        np.testing.assert_array_equal(result["pressure_level"], pressure)


CENTRE_VALUE = 2  # Pixel value that marks an extremum centre in the extrema mask, as int_for_center's default


def _extrema_mask(
    lats: np.ndarray, lons: np.ndarray, times: np.ndarray, centres: tuple[tuple[int, int], ...]
) -> xr.DataArray:
    """Extrema mask with one 3x3 region and centre per extremum, at the ``(latitude, longitude)`` index of each centre.

    ``times[i]`` is the time step that extremum ``i`` selects from the target.
    """
    data = np.zeros((len(centres), lats.size, lons.size), dtype=np.int8)
    for i, (lat_idx, lon_idx) in enumerate(centres):
        data[i, lat_idx - 1 : lat_idx + 2, lon_idx - 1 : lon_idx + 2] = 1  # region
        data[i, lat_idx, lon_idx] = CENTRE_VALUE
    return xr.DataArray(
        data,
        dims=("n_extrema", "latitude", "longitude"),
        coords={
            "n_extrema": np.arange(len(centres)),
            "time": ("n_extrema", times),
            "latitude": lats,
            "longitude": lons,
        },
    )


def _brute_force_composites(
    target: xr.DataArray,
    extrema: xr.DataArray,
    interpolation: CompositeInterpolation,
    max_km_extent: float,
    grid_km_spacing: float,
    *,
    is_only_extrema_region: bool = False,
) -> np.ndarray:
    """Reference that loops over the extrema in plain Python, selecting each extremum's own time step.

    The GRIDDATA reference uses the default ``lat_lon_buffer`` of 0.5 degrees, as the default call does. With
    ``is_only_extrema_region``, the field is masked to the extremum's region before it is projected.
    """
    lats = target["latitude"].to_numpy()
    lons = target["longitude"].to_numpy()
    km_coords = np.arange(-max_km_extent, max_km_extent + 1, grid_km_spacing)
    is_lon_periodic = is_periodic_longitude(lons)
    composites = np.full((extrema.sizes["n_extrema"], km_coords.size, km_coords.size), np.nan)
    for i in range(extrema.sizes["n_extrema"]):
        mask = extrema.isel(n_extrema=i).to_numpy()
        lat_indices, lon_indices = np.nonzero(mask == CENTRE_VALUE)
        assert len(lat_indices) == 1
        centre_lat = float(lats[lat_indices[0]])
        centre_lon = float(lons[lon_indices[0]])
        field = target.sel(time=extrema["time"].to_numpy()[i]).to_numpy()
        if is_only_extrema_region:
            field = np.where(mask > 0, field, np.nan)
        if interpolation is CompositeInterpolation.GRIDDATA:
            composites[i] = project_about_centre(
                field, km_coords, centre_lat, centre_lon, lats, lons, 0.5, km_coords.size
            )
        else:
            composites[i] = bilinear_project_about_centre(
                field, km_coords, centre_lat, centre_lon, lats, lons, is_lon_periodic=is_lon_periodic
            )
    return composites


class TestCompositeAboutExtremaInterpolation:
    """Interpolation choice, float64 output for integer input and float32 output for float32 input."""

    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    times: np.ndarray = np.array(["2025-12-29T00", "2025-12-29T06", "2025-12-29T12"], dtype="datetime64[h]")
    # (latitude index, longitude index) of the centre of each extremum on the lats/lons grid above
    centre_indices: tuple[tuple[int, int], ...] = ((40, 60), (25, 30), (60, 90))

    def _scenario(self, values: np.ndarray) -> tuple[xr.DataArray, xr.DataArray]:
        """Target with the given values on the class grid, and extrema at different times and places."""
        target = xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times, "latitude": self.lats, "longitude": self.lons},
        )
        extrema = _extrema_mask(self.lats, self.lons, self.times[[2, 0, 1]], self.centre_indices)
        return target, extrema

    @staticmethod
    def _gaussian_low(lats: np.ndarray, lons: np.ndarray, lat0: float, lon0: float, sigma: float = 5.0) -> np.ndarray:
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        return np.exp(-((lat_grid - lat0) ** 2 + (lon_grid - lon0) ** 2) / (2 * sigma**2))

    def test_default_call_matches_brute_force_griddata(self) -> None:
        rng = np.random.default_rng(42)
        target, extrema = self._scenario(rng.normal(size=(self.times.size, self.lats.size, self.lons.size)))

        result = composite_about_extrema(
            target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing
        )
        expected = _brute_force_composites(
            target, extrema, CompositeInterpolation.GRIDDATA, self.max_km_extent, self.grid_km_spacing
        )

        km_coords = np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing)
        assert result.dims == ("n_extrema", "y_km", "x_km")
        np.testing.assert_array_equal(result["y_km"].to_numpy(), km_coords)
        np.testing.assert_array_equal(result["x_km"].to_numpy(), km_coords)
        np.testing.assert_array_equal(result["time"].to_numpy(), extrema["time"].to_numpy())
        np.testing.assert_allclose(result.to_numpy(), expected, equal_nan=True)

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_centre_value_equals_field_at_centre(self, interpolation: CompositeInterpolation) -> None:
        lats = np.arange(30.0, 70.01, 0.25)
        lons = np.arange(-40.0, 20.01, 0.25)
        # The centre is a native grid point, so both schemes must return the field value there exactly
        field = self._gaussian_low(lats, lons, lat0=50.0, lon0=-10.0)
        target = xr.DataArray(
            field[None],
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times[:1], "latitude": lats, "longitude": lons},
        )
        extrema = _extrema_mask(lats, lons, self.times[:1], ((80, 120),))

        result = composite_about_extrema(
            target,
            extrema,
            interpolation=interpolation,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )
        centre_index = round(self.max_km_extent / self.grid_km_spacing)
        centre_value = result.isel(n_extrema=0, y_km=centre_index, x_km=centre_index).item()
        np.testing.assert_allclose(centre_value, field[80, 120], atol=1e-6)

    def test_griddata_and_bilinear_agree_on_smooth_gaussian(self) -> None:
        lats = np.arange(30.0, 70.01, 0.25)
        lons = np.arange(-40.0, 20.01, 0.25)
        field = self._gaussian_low(lats, lons, lat0=50.0, lon0=-10.0)
        target = xr.DataArray(
            field[None],
            dims=("time", "latitude", "longitude"),
            coords={"time": self.times[:1], "latitude": lats, "longitude": lons},
        )
        extrema = _extrema_mask(lats, lons, self.times[:1], ((80, 120),))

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
        extrema = _extrema_mask(lats, lons, self.times[:1], ((40, 40),))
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


class TestCompositeAboutPoints:
    @pytest.fixture
    def extrema_and_centres(self, load_mslp_data: xr.DataArray) -> tuple[xr.DataArray, pd.DataFrame]:
        extrema = identify_and_stack_circular_extrema(
            load_mslp_data, ExtremaKind.MINIMA, extrema_threshold_value=100000
        )
        indices = np.argwhere(extrema.transpose("n_extrema", "latitude", "longitude").to_numpy() == 2)  # noqa: PLR2004
        centres = pd.DataFrame(
            {
                "time": extrema["time"].to_numpy()[indices[:, 0]],
                "latitude": load_mslp_data["latitude"].to_numpy()[indices[:, 1]],
                "longitude": load_mslp_data["longitude"].to_numpy()[indices[:, 2]],
                "extrema_id": indices[:, 0],
            }
        ).sample(frac=1, random_state=0)
        return extrema, centres

    @pytest.mark.parametrize(
        ("time_chunk", "num_partitions", "max_centres_per_task"), [(8, 1, 500), (3, 3, 500), (3, 2, 4)]
    )
    def test_griddata_equiv_composite_about_extrema(
        self,
        load_mslp_data: xr.DataArray,
        extrema_and_centres: tuple[xr.DataArray, pd.DataFrame],
        time_chunk: int,
        num_partitions: int,
        max_centres_per_task: int,
    ) -> None:
        extrema, centres = extrema_and_centres
        expected = composite_about_extrema(load_mslp_data, extrema).compute()

        result = composite_about_points(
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
        self, load_mslp_data: xr.DataArray, extrema_and_centres: tuple[xr.DataArray, pd.DataFrame]
    ) -> None:
        _, centres = extrema_and_centres
        composites = {
            interpolation: composite_about_points(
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
        result = composite_about_points(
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
            composite_about_points(load_mslp_data.expand_dims(level=[1.0]), centres, vert_dim_name="level")

    def test_raises_if_column_missing(self, load_mslp_data: xr.DataArray) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="missing from centres"):
            composite_about_points(load_mslp_data, centres)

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
        result = composite_about_points(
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
            composited = result.isel(n_centre=int(np.flatnonzero(result["row"].to_numpy() == row)[0]))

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
        result = composite_about_points(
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
        result = composite_about_points(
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
            composite_about_points, carry_columns=["row"], max_km_extent=300, grid_km_spacing=50
        )
        result = composite(load_mslp_data.chunk(time=1), dd.from_pandas(centres, npartitions=3))
        # Only the non-empty time chunks produce blocks
        assert len(result.data.chunks[0]) == 2  # noqa: PLR2004

        result = result.compute()
        expected = composite(load_mslp_data.chunk(time=-1), dd.from_pandas(centres, npartitions=1)).compute()
        assert result.sizes["n_centre"] == num_centres
        result = result.isel(n_centre=np.argsort(result["row"].to_numpy()))
        expected = expected.isel(n_centre=np.argsort(expected["row"].to_numpy()))
        np.testing.assert_array_equal(result["time"].to_numpy(), expected["time"].to_numpy())
        np.testing.assert_array_equal(result.to_numpy(), expected.to_numpy())

    def test_raises_if_target_has_unexpected_dims(self, load_mslp_data: xr.DataArray) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="Expected target_data to have dimensions"):
            composite_about_points(load_mslp_data.expand_dims(level=[1.0]), centres)

    @pytest.mark.parametrize("max_centres_per_task", [0, -1])
    def test_raises_if_max_centres_per_task_not_positive(
        self, load_mslp_data: xr.DataArray, max_centres_per_task: int
    ) -> None:
        centres = dd.from_pandas(pd.DataFrame({"time": [], "latitude": [], "longitude": []}), npartitions=1)
        with pytest.raises(ValueError, match="max_centres_per_task must be positive"):
            composite_about_points(load_mslp_data, centres, max_centres_per_task=max_centres_per_task)

    def test_raises_if_no_centres_within_time_range(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame({"time": pd.to_datetime(["2000-01-01T00:00"]), "latitude": [50.0], "longitude": [-30.0]})
        with pytest.raises(ValueError, match="no centres within the time range"):
            composite_about_points(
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
            composite_about_points,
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

        assert by_vertical.sizes["n_centre"] == by_time.sizes["n_centre"] == len(centres)
        by_vertical = by_vertical.isel(n_centre=np.argsort(by_vertical["row"].to_numpy()))
        by_time = by_time.isel(n_centre=np.argsort(by_time["row"].to_numpy()))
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
        result = composite_about_points(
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
        composite = functools.partial(composite_about_points, max_km_extent=100, grid_km_spacing=50)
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
            composite_about_points(target, centres, group_dim_name=group_dim_name, vert_dim_name=vert_dim_name)

    def test_class_on_dataset_matches_composite_about_points(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame(
            {
                "time": load_mslp_data["time"].to_numpy()[[1, 5, 6]],
                "latitude": [50.0, 45.0, 55.0],
                "longitude": [-30.0, 0.0, -10.0],
            }
        )
        dataset = xr.Dataset({"mslp": load_mslp_data, "mslp_doubled": 2 * load_mslp_data}).chunk(time=3)
        kwargs: dict[str, Any] = {"max_km_extent": 100, "grid_km_spacing": 50, "max_centres_per_task": 2}
        composite = CompositeAboutPoints.from_centres(dataset, dd.from_pandas(centres, npartitions=2), **kwargs)

        result = dataset.map(composite).compute()
        for name, field in dataset.data_vars.items():
            expected = composite_about_points(field, dd.from_pandas(centres, npartitions=2), **kwargs).compute()
            # Dataset.map() copies the attributes of the dataset's coordinates, e.g. those of time
            xr.testing.assert_equal(result[name], expected.rename(name))

        # A field that is not chunked like the template is rechunked to match it
        xr.testing.assert_equal(composite(load_mslp_data).compute(), result["mslp"])

    def test_class_raises_if_coordinates_differ(self, load_mslp_data: xr.DataArray) -> None:
        centres = pd.DataFrame(
            {"time": load_mslp_data["time"].to_numpy()[[1]], "latitude": [50.0], "longitude": [-30.0]}
        )
        composite = CompositeAboutPoints.from_centres(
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
    # (latitude index, longitude index) of the centre of each extremum on the lats/lons grid above
    centre_indices: tuple[tuple[int, int], ...] = ((40, 60), (25, 30))
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    chunk_cases = (
        pytest.param({"latitude": 20, "longitude": 50}, id="lat_lon"),
        pytest.param({"pressure_level": 1}, id="level"),
        pytest.param({"pressure_level": 2, "latitude": 40, "longitude": 15}, id="level_lat_lon"),
    )

    @classmethod
    def _extrema(cls) -> xr.DataArray:
        # Extrema at different times, so each one selects a different time step
        return _extrema_mask(cls.lats, cls.lons, cls.times[::-1], cls.centre_indices)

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

    def test_dataset_of_two_dimensional_fields_matches_each_variable(self) -> None:
        dataset = self._dataset(with_levels=False)
        result = self._composite(dataset, vert_dim_name=None)
        assert isinstance(result, xr.Dataset)
        for name in self.names:
            expected = self._composite(dataset[name], vert_dim_name=None).to_numpy()
            np.testing.assert_allclose(result[name].to_numpy(), expected, rtol=1e-10, equal_nan=True)

    def test_raises_if_variables_have_different_dimensions(self) -> None:
        with_levels = self._dataset(with_levels=True)
        without_levels = self._dataset(with_levels=False)
        dataset = xr.Dataset({"geopotential": with_levels["geopotential"], "u_wind": without_levels["u_wind"]})
        with pytest.raises(ValueError, match="dimensions"):
            self._composite(dataset)


# Time steps of the padded scenarios. Each scenario maps every extremum to the index of its time step.
_PADDED_TIMES: np.ndarray = np.array(
    ["2025-12-29T00", "2025-12-29T06", "2025-12-29T12", "2025-12-29T18"], dtype="datetime64[h]"
)
_PADDED_SCENARIOS: dict[str, tuple[int, ...]] = {
    "one_per_step": (2, 0, 1),  # the fourth time step has no extrema
    "several_per_step": (0, 2, 0, 0, 2),  # time steps 1 and 3 have no extrema
    "one_extremum": (2,),  # three of the four time steps have no extrema
    "outlier_step": (1, 0, 1, 1, 1, 1, 1, 1, 2),  # time step 1 has seven extrema, the others have one each
}


def _padded_target(lats: np.ndarray, lons: np.ndarray, seed: int = 42) -> xr.DataArray:
    """Seeded random field on the padded time steps."""
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(_PADDED_TIMES.size, lats.size, lons.size))
    return xr.DataArray(
        values,
        dims=("time", "latitude", "longitude"),
        coords={"time": _PADDED_TIMES, "latitude": lats, "longitude": lons},
    )


def _padded_extrema(
    lats: np.ndarray, lons: np.ndarray, time_indices: tuple[int, ...], centres: tuple[tuple[int, int], ...]
) -> xr.DataArray:
    """Extrema mask with one extremum per entry of ``time_indices``, at the padded time steps."""
    return _extrema_mask(lats, lons, _PADDED_TIMES[np.array(time_indices)], centres[: len(time_indices)])


class TestCompositeAboutExtremaPadded:
    """Time steps with none, one, several and an outlier number of extrema match the brute-force reference."""

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # (latitude index, longitude index) of each extremum centre, used in order by the scenarios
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

    def _scenario(self, scenario: str) -> tuple[xr.DataArray, xr.DataArray]:
        target = _padded_target(self.lats, self.lons)
        extrema = _padded_extrema(self.lats, self.lons, _PADDED_SCENARIOS[scenario], self.centres)
        return target, extrema

    @pytest.mark.parametrize("is_only_extrema_region", [False, True])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize("scenario", list(_PADDED_SCENARIOS))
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

        km_coords = np.arange(-self.max_km_extent, self.max_km_extent + 1, self.grid_km_spacing)
        assert result.dims == ("n_extrema", "y_km", "x_km")
        np.testing.assert_array_equal(result["n_extrema"].to_numpy(), np.arange(extrema.sizes["n_extrema"]))
        np.testing.assert_array_equal(result["time"].to_numpy(), extrema["time"].to_numpy())
        np.testing.assert_array_equal(result["y_km"].to_numpy(), km_coords)
        np.testing.assert_array_equal(result["x_km"].to_numpy(), km_coords)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10, equal_nan=True)

    def test_raises_if_slice_has_two_centres(self) -> None:
        target, extrema = self._scenario("one_per_step")
        extrema.data[0, 41, 61] = CENTRE_VALUE  # a second centre inside the first extremum's region
        with pytest.raises(ValueError, match="only be one extrema"):
            composite_about_extrema(
                target, extrema, max_km_extent=self.max_km_extent, grid_km_spacing=self.grid_km_spacing
            ).compute()


class TestCompositeAboutExtremaRegionMask:
    """Masking the field to the extremum region before compositing, with GRIDDATA and BILINEAR."""

    lats: np.ndarray = np.arange(30.0, 70.01, 0.5)
    lons: np.ndarray = np.arange(-40.0, 20.01, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0

    def test_region_masking_equals_brute_force_griddata(self) -> None:
        """The masking must also change something, otherwise the comparison is vacuous."""
        target = _padded_target(self.lats, self.lons)
        extrema = _padded_extrema(
            self.lats,
            self.lons,
            _PADDED_SCENARIOS["several_per_step"],
            ((40, 60), (25, 30), (60, 90), (50, 40), (35, 70)),
        )
        kwargs: dict[str, Any] = {"max_km_extent": self.max_km_extent, "grid_km_spacing": self.grid_km_spacing}

        masked = composite_about_extrema(target, extrema, is_only_extrema_region=True, **kwargs).to_numpy()
        unmasked = composite_about_extrema(target, extrema, is_only_extrema_region=False, **kwargs).to_numpy()
        expected = _brute_force_composites(
            target,
            extrema,
            CompositeInterpolation.GRIDDATA,
            is_only_extrema_region=True,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
        )

        np.testing.assert_allclose(masked, expected, rtol=1e-10, equal_nan=True)
        assert np.isnan(masked).sum() > np.isnan(unmasked).sum()

    def test_region_masking_bilinear_has_nan_rim(self) -> None:
        """With BILINEAR, a km point is only finite if all four native corners of its stencil are finite, so a point is
        finite only where the whole 3 x 3 region around the centre is. Points just outside the region are NaN, a rim
        that the unmasked composite does not have.
        """
        target = _padded_target(self.lats, self.lons)
        extrema = _padded_extrema(self.lats, self.lons, (0,), ((40, 60),))
        kwargs: dict[str, Any] = {
            "interpolation": CompositeInterpolation.BILINEAR,
            "max_km_extent": self.max_km_extent,
            "grid_km_spacing": self.grid_km_spacing,
        }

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


class TestCompositeAboutExtremaBilinearWindow:
    """Bilinear compositing builds its interpolator on a window around each centre, not on the whole globe."""

    lats: np.ndarray = np.arange(-90.0, 90.01, 0.5)
    lons: np.ndarray = np.arange(-180.0, 180.0, 0.5)

    def test_interpolator_grid_is_window_sized(self, mocker: "MockerFixture") -> None:
        target = _padded_target(self.lats, self.lons)
        # Centre at 50 degrees north, 30 degrees west, on the first time step
        extrema = _padded_extrema(self.lats, self.lons, (0,), ((280, 300),))
        real_interpolator = si.RegularGridInterpolator
        spy = mocker.patch("scipy.interpolate.RegularGridInterpolator", side_effect=real_interpolator)

        composite_about_extrema(
            target,
            extrema,
            interpolation=CompositeInterpolation.BILINEAR,
            max_km_extent=1000.0,
            grid_km_spacing=50.0,
        )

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
    """Structure of the dask graph built by composite_about_extrema, with one time step per field chunk."""

    lats: np.ndarray = np.arange(-50.0, 50.0, 0.5)
    lons: np.ndarray = np.arange(-100.0, 100.0, 0.5)
    max_km_extent: float = 1000.0
    grid_km_spacing: float = 50.0
    # (latitude index, longitude index) of each extremum centre, used in order by the scenarios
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
    def _build(cls, scenario: str) -> tuple[xr.DataArray, xr.DataArray]:
        """Return the chunked target and the lazily composited result for a scenario."""
        target = _padded_target(cls.lats, cls.lons).chunk({"time": 1})
        extrema = _padded_extrema(cls.lats, cls.lons, _PADDED_SCENARIOS[scenario], cls.centres)
        result = composite_about_extrema(
            target, extrema, max_km_extent=cls.max_km_extent, grid_km_spacing=cls.grid_km_spacing
        )
        return target, result

    @pytest.mark.parametrize("scenario", list(_PADDED_SCENARIOS))
    def test_building_graph_computes_nothing(self, scenario: str) -> None:
        calls: list[int] = []

        def counting_scheduler(dsk: Any, keys: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return get_sync(dsk, keys, **kwargs)

        with dask_config.set(scheduler=counting_scheduler):
            _, result = self._build(scenario)
            assert calls == []
            result.compute()
        assert len(calls) == 1

    @pytest.mark.parametrize("scenario", list(_PADDED_SCENARIOS))
    def test_each_field_chunk_is_read_by_one_task(self, scenario: str) -> None:
        target, result = self._build(scenario)
        graph = dict(result.data.__dask_graph__())
        field_keys = [time_block[0][0] for time_block in target.data.__dask_keys__()]
        dependents = _dependent_counts(graph)

        used_steps = set(_PADDED_SCENARIOS[scenario])
        expected = [1 if step in used_steps else 0 for step in range(_PADDED_TIMES.size)]
        assert [dependents[key] for key in field_keys] == expected

    @pytest.mark.parametrize("scenario", list(_PADDED_SCENARIOS))
    def test_no_selection_expansion_keys(self, scenario: str) -> None:
        """Selecting each extremum's time step with ``sel`` makes one selection task per extremum. One per time step
        with extrema is the most that is needed.
        """
        _, result = self._build(scenario)
        graph = dict(result.data.__dask_graph__())
        selection_keys = [key for key in graph if _key_name(key) in {"getitem", "take"}]
        assert len(selection_keys) <= len(set(_PADDED_SCENARIOS[scenario]))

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

    @pytest.mark.parametrize("scenario", list(_PADDED_SCENARIOS))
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
