"""Tests for :func:`rojak.atmosphere.compositing.sum_counts_about_extrema`.

The composite-and-sum is checked against a brute force that calls the per-low kernels
:func:`~rojak.atmosphere._compositing_kernels.project_about_centre` and
:func:`~rojak.atmosphere._compositing_kernels.bilinear_project_about_centre` on the counts, then sums.

Everything is synthetic and small. Random data uses ``np.random.default_rng(42)``.
"""

from collections.abc import Mapping
from typing import Any

import dask.array as da
import dask.config
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.local import get_sync

from rojak.atmosphere._compositing_kernels import bilinear_project_about_centre, project_about_centre
from rojak.atmosphere.compositing import CompositeInterpolation, ExtremaCompositor, sum_counts_about_extrema

LATITUDES: np.ndarray = np.arange(40.0, 60.0 + 0.5, 0.5)
LONGITUDES: np.ndarray = np.arange(-20.0, 0.0 + 0.5, 0.5)
TIMES: pd.DatetimeIndex = pd.to_datetime(["2024-01-08T00:00", "2024-01-08T06:00", "2024-01-08T12:00"])
MAX_KM: float = 300.0
KM_SPACING: float = 50.0
GRIDDATA_BUFFER: float = 0.5  # the default lat_lon_buffer of the composite path
# The composites are float32 and are summed in float64, so the float32 rounding of each composite sets the tolerance.
FLOAT32_RTOL: float = 1e-5
FLOAT32_ATOL: float = 1e-6


def _counts(seed: int = 42) -> xr.Dataset:
    """Grid counts shaped like ``grid_observations`` output: ``(time, latitude, longitude)`` plus a scalar."""
    rng = np.random.default_rng(seed)
    shape = (TIMES.size, LATITUDES.size, LONGITUDES.size)
    n_obs = rng.poisson(3, size=shape).astype(np.int32)
    n_mog = rng.binomial(n_obs, 0.3).astype(np.int32)
    return xr.Dataset(
        {
            "n_obs": (("time", "latitude", "longitude"), n_obs),
            "n_mog": (("time", "latitude", "longitude"), n_mog),
            "n_unlocated": xr.DataArray(np.int64(5)),
        },
        coords={"time": TIMES, "latitude": LATITUDES, "longitude": LONGITUDES},
    )


def _extrema(centre_indices: list[tuple[int, int]], times: list[int]) -> xr.Dataset:
    """Extrema shaped like ``identify_circular_extrema`` output: one centre and a 3x3 region per low.

    ``extrema_filtered`` is ``n + 1`` in the region of the ``n``-th low and ``0`` elsewhere, so each low has its own
    filtered value. The regions must not overlap.
    """
    shape = (TIMES.size, LATITUDES.size, LONGITUDES.size)
    local_extrema = np.zeros(shape, dtype=bool)
    extrema_filtered = np.zeros(shape)
    for n, ((i, j), time) in enumerate(zip(centre_indices, times, strict=True)):
        local_extrema[time, i, j] = True
        extrema_filtered[time, i - 1 : i + 2, j - 1 : j + 2] = n + 1
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "local_extrema": (dims, local_extrema),
            "extrema_regions": (dims, extrema_filtered > 0),
            "extrema_filtered": (dims, extrema_filtered),
        },
        coords={"time": TIMES, "latitude": LATITUDES, "longitude": LONGITUDES},
    )


LOWS: list[tuple[int, int]] = [(20, 20), (12, 26), (30, 9), (18, 14)]
LOW_TIMES: list[int] = [0, 0, 1, 2]


def _km_grid() -> np.ndarray:
    return np.arange(-MAX_KM, MAX_KM + KM_SPACING / 2, KM_SPACING)


def _brute_composite(
    counts: xr.Dataset,
    extrema: xr.Dataset,
    *,
    interpolation: CompositeInterpolation,
    is_only_extrema_region: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-low kernel projection of each count, summed over lows; also the finite-composite count of ``n_obs``.

    With ``is_only_extrema_region``, each low's field is masked outside its own region: where ``extrema_filtered``
    differs from its value at the low's centre.
    Written from the kernels' documented signatures, not from ``sum_counts_about_extrema``.
    """
    km = _km_grid()
    lats = counts["latitude"].to_numpy()
    lons = counts["longitude"].to_numpy()
    sums = {name: np.zeros((km.size, km.size)) for name in ("n_obs", "n_mog")}
    n_centres = np.zeros((km.size, km.size))
    local_extrema = extrema["local_extrema"].to_numpy()
    extrema_filtered = extrema["extrema_filtered"].to_numpy()
    for step, i, j in np.argwhere(local_extrema):
        time = extrema["time"].to_numpy()[step]
        for name in sums:
            field = counts[name].sel(time=time).to_numpy().astype(np.float32)
            if is_only_extrema_region:
                field = np.where(extrema_filtered[step] == extrema_filtered[step, i, j], field, np.float32(np.nan))
            if interpolation is CompositeInterpolation.BILINEAR:
                projected = bilinear_project_about_centre(
                    field, km, float(lats[i]), float(lons[j]), lats, lons, is_lon_periodic=False
                )
            else:
                projected = project_about_centre(
                    field, km, float(lats[i]), float(lons[j]), lats, lons, GRIDDATA_BUFFER, km.size
                )
            sums[name] += np.where(np.isfinite(projected), projected, 0.0)
            if name == "n_obs":
                n_centres += np.isfinite(projected)
    return sums, n_centres


def _sum_counts(
    counts: xr.Dataset,
    extrema: xr.Dataset,
    *,
    interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
    is_only_extrema_region: bool = False,
) -> xr.Dataset:
    return sum_counts_about_extrema(
        counts,
        extrema,
        max_km_extent=MAX_KM,
        grid_km_spacing=KM_SPACING,
        interpolation=interpolation,
        is_only_extrema_region=is_only_extrema_region,
    )


class TestSumCountsMatchesBruteForce:
    @pytest.mark.parametrize("interpolation", [CompositeInterpolation.BILINEAR, CompositeInterpolation.GRIDDATA])
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_summed_counts_match_per_low_kernel_projection(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)

        result = _sum_counts(
            counts, extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )
        sums, _ = _brute_composite(
            counts, extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )

        for name in sums:
            np.testing.assert_allclose(result[name].to_numpy(), sums[name], rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL)

    @pytest.mark.parametrize("interpolation", [CompositeInterpolation.BILINEAR, CompositeInterpolation.GRIDDATA])
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_n_centres_counts_lows_whose_composite_is_finite(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)

        result = _sum_counts(
            counts, extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )
        _, n_centres = _brute_composite(
            counts, extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )

        np.testing.assert_array_equal(result["n_centres"].to_numpy(), n_centres)

    def test_lows_close_together_are_each_composited_over_their_own_region(self) -> None:
        # Two lows of one time step, a few cells apart, so each one's km grid reaches the other's region
        counts = _counts()
        close_pair_lows = [(20, 20), (22, 24)]
        close_pair = _extrema(close_pair_lows, [0, 0])

        together = _sum_counts(counts, close_pair, is_only_extrema_region=True)
        apart = [_sum_counts(counts, _extrema([low], [0]), is_only_extrema_region=True) for low in close_pair_lows]

        for name in ("n_obs", "n_mog", "n_centres"):
            np.testing.assert_allclose(together[name].to_numpy(), sum(run[name].to_numpy() for run in apart), rtol=1e-6)

    def test_extrema_region_mode_counts_no_more_lows_than_whole_field(self) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)

        whole = _sum_counts(counts, extrema)
        region = _sum_counts(counts, extrema, is_only_extrema_region=True)

        assert (region["n_centres"].to_numpy() <= whole["n_centres"].to_numpy()).all()
        assert (region["n_centres"].to_numpy() < whole["n_centres"].to_numpy()).any()


class TestSumCountsContract:
    def test_selects_only_grid_variables(self) -> None:
        result = _sum_counts(_counts(), _extrema(LOWS, LOW_TIMES))

        assert set(result.data_vars) == {"n_obs", "n_mog", "n_centres"}

    def test_accepts_full_grid_observations_output_with_scalar_n_unlocated(self) -> None:
        counts = _counts()

        with_scalar = _sum_counts(counts, _extrema(LOWS, LOW_TIMES))
        without_scalar = _sum_counts(counts.drop_vars("n_unlocated"), _extrema(LOWS, LOW_TIMES))

        xr.testing.assert_identical(with_scalar, without_scalar)

    def test_dimensions_are_km_only(self) -> None:
        result = _sum_counts(_counts(), _extrema(LOWS, LOW_TIMES))

        assert set(result["n_obs"].dims) == {"y_km", "x_km"}
        assert "n_extrema" not in result.dims

    def test_sum_over_lows_is_float64(self) -> None:
        result = _sum_counts(_counts(), _extrema(LOWS, LOW_TIMES))

        assert result["n_obs"].dtype == np.float64
        assert result["n_mog"].dtype == np.float64

    def test_records_settings_as_attributes(self) -> None:
        result = _sum_counts(
            _counts(),
            _extrema(LOWS, LOW_TIMES),
            interpolation=CompositeInterpolation.GRIDDATA,
            is_only_extrema_region=True,
        )

        assert result.attrs["max_km_extent"] == MAX_KM
        assert result.attrs["grid_km_spacing"] == KM_SPACING
        assert result.attrs["interpolation"] == CompositeInterpolation.GRIDDATA
        assert result.attrs["is_only_extrema_region"] is True

    def test_default_interpolation_is_bilinear(self) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)

        default = sum_counts_about_extrema(counts, extrema, max_km_extent=MAX_KM, grid_km_spacing=KM_SPACING)
        explicit = _sum_counts(counts, extrema, interpolation=CompositeInterpolation.BILINEAR)

        xr.testing.assert_identical(default, explicit)
        assert default.attrs["interpolation"] == CompositeInterpolation.BILINEAR

    @pytest.mark.parametrize(
        "chunks",
        [{"time": 1, "latitude": 7, "longitude": 9}, {"time": 3, "latitude": 41, "longitude": 4}],
        ids=["lat-lon-chunked", "lon-chunked"],
    )
    def test_chunked_template_is_rechunked_not_rejected(self, chunks: dict[str, int]) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)
        eager = _sum_counts(counts, extrema)

        lazy = _sum_counts(counts.chunk(chunks), extrema).compute()

        xr.testing.assert_allclose(lazy, eager)

    def test_building_the_graph_only_computes_the_number_of_extrema_per_time_step(self) -> None:
        calls: list[object] = []

        def counting_get(dsk: Mapping[Any, Any], keys: Any, **kwargs: Any) -> Any:
            calls.append(keys)
            return get_sync(dsk, keys, **kwargs)

        counts = _counts().chunk({"time": 1, "latitude": 21, "longitude": 21})
        # Lazy and chunked along time, like the output of identify_circular_extrema
        extrema = _extrema(LOWS, LOW_TIMES).chunk({"time": 1})

        with dask.config.set(scheduler=counting_get):
            result = _sum_counts(counts, extrema)
            build_calls = list(calls)
            assert isinstance(result["n_obs"].data, da.Array)
            result.compute()

        # The one eager computation: the number of extrema per time step sets the length of the composite
        assert len(build_calls) == 1
        # Then one more for the result itself
        assert len(calls) == len(build_calls) + 1

    def test_zero_counts_in_domain_are_still_counted_as_centres(self) -> None:
        counts = _counts().assign(n_obs=lambda ds: ds["n_obs"] * 0, n_mog=lambda ds: ds["n_mog"] * 0)
        extrema = _extrema([(20, 20)], [0])

        result = _sum_counts(counts, extrema)

        # The km grid has an odd number of points, so its middle point is the centre itself
        centre_index = (result.sizes["y_km"] // 2, result.sizes["x_km"] // 2)
        assert (result["n_obs"].to_numpy() == 0).all()
        assert result["n_centres"].to_numpy()[centre_index] == 1

    def test_n_centres_drops_near_domain_edges(self) -> None:
        # A low at the southern edge (40.5N) has no data south of the domain, so the km points far to its south are
        # not composited; a low in the middle of the domain covers the whole km grid.
        counts = _counts()
        lows = [(20, 20), (1, 20)]
        extrema = _extrema(lows, [0, 0])

        result = _sum_counts(counts, extrema).compute()

        assert result["n_centres"].max().item() == len(lows)
        assert result["n_centres"].min().item() < len(lows)


LEVELS: list[float] = [250.0, 300.0]
LEVEL_CHUNKS: dict[str, int] = {"time": 1, "level": 1, "latitude": 21, "longitude": 21}


def _counts_with_levels(seed: int = 42) -> xr.Dataset:
    """Grid counts on a ``(time, level, latitude, longitude)`` grid with two levels, plus a scalar."""
    rng = np.random.default_rng(seed)
    shape = (TIMES.size, len(LEVELS), LATITUDES.size, LONGITUDES.size)
    n_obs = rng.poisson(3, size=shape).astype(np.int32)
    n_mog = rng.binomial(n_obs, 0.3).astype(np.int32)
    dims = ("time", "level", "latitude", "longitude")
    return xr.Dataset(
        {"n_obs": (dims, n_obs), "n_mog": (dims, n_mog), "n_unlocated": xr.DataArray(np.int64(5))},
        coords={"time": TIMES, "level": LEVELS, "latitude": LATITUDES, "longitude": LONGITUDES},
    )


class TestSumCountsDimNames:
    def test_renamed_dims_give_the_same_sums(self) -> None:
        renames = {"time": "valid_time", "latitude": "lat", "longitude": "lon"}
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)
        default = _sum_counts(counts, extrema)
        renamed = sum_counts_about_extrema(
            counts.rename(renames),
            extrema.rename(renames),
            time_dim_name="valid_time",
            lat_dim_name="lat",
            lon_dim_name="lon",
            max_km_extent=MAX_KM,
            grid_km_spacing=KM_SPACING,
        )

        xr.testing.assert_identical(renamed, default)


class TestSumCountsWithLevels:
    """``vert_dim_name`` composites every level about the same centres, so each level is as if composited alone."""

    @staticmethod
    def _sum_counts_with_levels(counts: xr.Dataset) -> xr.Dataset:
        return sum_counts_about_extrema(
            counts, _extrema(LOWS, LOW_TIMES), max_km_extent=MAX_KM, grid_km_spacing=KM_SPACING, vert_dim_name="level"
        )

    def test_result_has_level_and_km_dims(self) -> None:
        result = self._sum_counts_with_levels(_counts_with_levels().chunk(LEVEL_CHUNKS))

        for name in ("n_obs", "n_mog", "n_centres"):
            assert set(result[name].dims) == {"level", "y_km", "x_km"}
        assert result["level"].to_numpy().tolist() == LEVELS

    def test_each_level_equals_the_composite_of_that_level_alone(self) -> None:
        counts = _counts_with_levels()

        result = self._sum_counts_with_levels(counts.chunk(LEVEL_CHUNKS)).compute()

        for level in LEVELS:
            alone = _sum_counts(counts.sel(level=level, drop=True), _extrema(LOWS, LOW_TIMES))
            xr.testing.assert_allclose(result.sel(level=level, drop=True), alone)

    def test_sums_over_lows_are_float64(self) -> None:
        result = self._sum_counts_with_levels(_counts_with_levels().chunk(LEVEL_CHUNKS))

        assert result["n_obs"].dtype == np.float64
        assert result["n_mog"].dtype == np.float64

    def test_level_dim_without_vert_dim_name_raises_value_error(self) -> None:
        # Without vert_dim_name the level dim is not one of the grid's dims, so sum_counts_about_extrema refuses
        # it rather than leaving composite_about_extrema to fail on a dim it doesn't expect
        counts = _counts_with_levels().chunk(LEVEL_CHUNKS)

        with pytest.raises(ValueError, match="vert_dim_name"):
            _sum_counts(counts, _extrema(LOWS, LOW_TIMES))


BOTH_INTERPOLATIONS = [CompositeInterpolation.BILINEAR, CompositeInterpolation.GRIDDATA]


def _compositor(
    extrema: xr.Dataset,
    *,
    interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
    is_only_extrema_region: bool = False,
) -> ExtremaCompositor:
    return ExtremaCompositor.from_extrema(
        extrema,
        interpolation=interpolation,
        max_km_extent=MAX_KM,
        grid_km_spacing=KM_SPACING,
        is_only_extrema_region=is_only_extrema_region,
    )


class TestExtremaCompositorSumCounts:
    """``ExtremaCompositor.sum_counts`` is checked against the per-low kernels, never against the wrapper."""

    @pytest.mark.parametrize("interpolation", BOTH_INTERPOLATIONS)
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_sums_match_per_low_kernel_projection(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        counts = _counts()
        extrema = _extrema(LOWS, LOW_TIMES)
        compositor = _compositor(extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region)

        result = compositor.sum_counts(counts)
        sums, n_centres = _brute_composite(
            counts, extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )

        for name in sums:
            np.testing.assert_allclose(result[name].to_numpy(), sums[name], rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL)
        np.testing.assert_array_equal(result["n_centres"].to_numpy(), n_centres)

    @pytest.mark.parametrize("interpolation", BOTH_INTERPOLATIONS)
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_sums_with_levels_match_per_low_kernel_projection_of_each_level(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        counts = _counts_with_levels()
        extrema = _extrema(LOWS, LOW_TIMES)
        compositor = _compositor(extrema, interpolation=interpolation, is_only_extrema_region=is_only_extrema_region)

        result = compositor.sum_counts(counts.chunk(LEVEL_CHUNKS), vert_dim_name="level").compute()

        assert set(result["n_obs"].dims) == {"level", "y_km", "x_km"}
        for level in LEVELS:
            sums, n_centres = _brute_composite(
                counts.sel(level=level, drop=True),
                extrema,
                interpolation=interpolation,
                is_only_extrema_region=is_only_extrema_region,
            )
            for name in sums:
                np.testing.assert_allclose(
                    result[name].sel(level=level).to_numpy(), sums[name], rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL
                )
            np.testing.assert_array_equal(result["n_centres"].sel(level=level).to_numpy(), n_centres)

    @pytest.mark.parametrize("interpolation", BOTH_INTERPOLATIONS)
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_attributes_record_the_settings_of_the_compositor(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        compositor = _compositor(
            _extrema(LOWS, LOW_TIMES), interpolation=interpolation, is_only_extrema_region=is_only_extrema_region
        )

        result = compositor.sum_counts(_counts())

        assert result.attrs["interpolation"] == interpolation
        assert result.attrs["max_km_extent"] == MAX_KM
        assert result.attrs["grid_km_spacing"] == KM_SPACING
        assert result.attrs["is_only_extrema_region"] is is_only_extrema_region

    def test_sums_of_different_counts_share_one_km_grid(self) -> None:
        compositor = _compositor(_extrema(LOWS, LOW_TIMES))

        first = compositor.sum_counts(_counts(seed=1))
        second = compositor.sum_counts(_counts(seed=2))

        xr.testing.assert_equal(first["n_centres"], second["n_centres"])
        xr.align(first, second, join="exact")

    @pytest.mark.parametrize("interpolation", BOTH_INTERPOLATIONS)
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_for_times_sums_equal_sum_counts_about_extrema_on_the_subset(
        self, interpolation: CompositeInterpolation, is_only_extrema_region: bool
    ) -> None:
        counts = _counts().isel(time=[1, 2])
        extrema = _extrema(LOWS, LOW_TIMES)
        options = {"interpolation": interpolation, "is_only_extrema_region": is_only_extrema_region}

        result = _compositor(extrema, **options).for_times(counts.time).sum_counts(counts)
        expected = _sum_counts(counts, extrema.sel(time=counts.time), **options)

        xr.testing.assert_equal(result.compute(), expected.compute())

    def test_sum_counts_without_for_times_raises_if_counts_lack_a_step_with_extrema(self) -> None:
        counts = _counts().isel(time=[1, 2])

        with pytest.raises(ValueError, match="step of extrema to be a"):
            _compositor(_extrema(LOWS, LOW_TIMES)).sum_counts(counts)


class TestSumCountsComputesNothingExtra:
    @staticmethod
    def _counting_scheduler(calls: list[object]) -> Any:
        def counting_get(dsk: Mapping[Any, Any], keys: Any, **kwargs: Any) -> Any:
            calls.append(keys)
            return get_sync(dsk, keys, **kwargs)

        return counting_get

    def test_two_sums_from_one_compositor_compute_nothing_after_it_is_built(self) -> None:
        calls: list[object] = []
        extrema = _extrema(LOWS, LOW_TIMES).chunk({"time": 1})
        first = _counts(seed=1).chunk({"time": 1, "latitude": 21, "longitude": 21})
        second = _counts(seed=2).chunk({"time": 1, "latitude": 21, "longitude": 21})

        with dask.config.set(scheduler=self._counting_scheduler(calls)):
            compositor = _compositor(extrema)
            built = len(calls)
            result_a = compositor.sum_counts(first)
            result_b = compositor.sum_counts(second)

            assert built == 1
            assert len(calls) == built
            assert isinstance(result_a["n_obs"].data, da.Array)
            assert isinstance(result_b["n_obs"].data, da.Array)

        expected_a, _ = _brute_composite(
            first.compute(),
            extrema.compute(),
            interpolation=CompositeInterpolation.BILINEAR,
            is_only_extrema_region=False,
        )
        np.testing.assert_allclose(
            result_a["n_obs"].compute().to_numpy(), expected_a["n_obs"], rtol=FLOAT32_RTOL, atol=FLOAT32_ATOL
        )

    def test_counts_without_grid_variables_raise_before_the_extrema_are_counted(self) -> None:
        calls: list[object] = []
        extrema = _extrema(LOWS, LOW_TIMES).chunk({"time": 1})
        no_grid_variables = xr.Dataset({"n_unlocated": xr.DataArray(np.int64(5))})

        with dask.config.set(scheduler=self._counting_scheduler(calls)):
            with pytest.raises(ValueError, match="at least one variable"):
                sum_counts_about_extrema(no_grid_variables, extrema, max_km_extent=MAX_KM, grid_km_spacing=KM_SPACING)

            assert calls == []

    def test_counts_with_an_extra_dim_raise_before_the_extrema_are_counted(self) -> None:
        calls: list[object] = []
        extrema = _extrema(LOWS, LOW_TIMES).chunk({"time": 1})

        with dask.config.set(scheduler=self._counting_scheduler(calls)):
            with pytest.raises(ValueError, match="vert_dim_name"):
                sum_counts_about_extrema(
                    _counts_with_levels(), extrema, max_km_extent=MAX_KM, grid_km_spacing=KM_SPACING
                )

            assert calls == []
