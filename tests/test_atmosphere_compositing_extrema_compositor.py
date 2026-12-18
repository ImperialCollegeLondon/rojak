"""Tests for :class:`rojak.atmosphere.compositing.ExtremaCompositor`.

Every composite is checked against ``_brute_force_composites``, which projects the field about each ``np.argwhere``
centre in plain Python. Nothing is checked against ``composite_about_extrema``, except the order in which errors are
reported, which only that function can show.

Everything is synthetic and small. Random data uses ``np.random.default_rng(42)``.
"""

import dataclasses
import pickle
from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from typing import Any, ClassVar

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.base import compute as dask_compute
from dask.callbacks import Callback

from rojak.atmosphere.compositing import CompositeInterpolation, ExtremaCompositor, composite_about_extrema
from tests.test_atmosphere_compositing import (
    CentresByStep,
    _argwhere_extrema,
    _brute_force_composites,
    _extrema_dataset,
    _message_about,
)

LATS: np.ndarray = np.arange(30.0, 50.01, 0.5)
LONS: np.ndarray = np.arange(-20.0, 0.01, 0.5)
TIMES: np.ndarray = np.array(
    ["2025-12-29T00", "2025-12-29T06", "2025-12-29T12", "2025-12-29T18"], dtype="datetime64[h]"
)
LEVELS: np.ndarray = np.array([850.0, 500.0])
MAX_KM: float = 500.0
KM_SPACING: float = 50.0
KM_COORDS: np.ndarray = np.arange(-MAX_KM, MAX_KM + 1, KM_SPACING)
# Out of row-major order on purpose. Step 1 has no extrema.
CENTRES_BY_STEP: CentresByStep = {
    0: ((20, 20), (12, 30), (25, 12)),
    2: ((30, 25),),
    3: ((15, 10), (20, 35)),
}
EXTREMA_STEPS: list[int] = [0, 0, 0, 2, 3, 3]
KWARGS: dict[str, Any] = {"max_km_extent": MAX_KM, "grid_km_spacing": KM_SPACING}


def _extrema(centres_by_step: CentresByStep = CENTRES_BY_STEP) -> xr.Dataset:
    return _extrema_dataset(LATS, LONS, TIMES, centres_by_step)


def _lazy(extrema: xr.Dataset) -> xr.Dataset:
    """Dask-backed extrema with one chunk per time step, as ``identify_circular_extrema`` gives for lazy input."""
    return extrema.chunk({"time": 1})


def _field(seed: int, *, with_levels: bool = False) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    dims: tuple[str, ...] = ("time", "latitude", "longitude")
    shape: tuple[int, ...] = (TIMES.size, LATS.size, LONS.size)
    coords: dict[str, np.ndarray] = {"time": TIMES, "latitude": LATS, "longitude": LONS}
    if with_levels:
        dims = ("time", "level", "latitude", "longitude")
        shape = (TIMES.size, LEVELS.size, LATS.size, LONS.size)
        coords["level"] = LEVELS
    return xr.DataArray(rng.normal(size=shape), dims=dims, coords=coords)


def _compositor(extrema: xr.Dataset, **kwargs: Any) -> ExtremaCompositor:
    options: dict[str, Any] = {"interpolation": CompositeInterpolation.GRIDDATA, **KWARGS, **kwargs}
    return ExtremaCompositor.from_extrema(extrema, **options)


def _expected(
    target: xr.DataArray,
    extrema: xr.Dataset,
    interpolation: CompositeInterpolation,
    *,
    is_only_extrema_region: bool = False,
) -> np.ndarray:
    """Brute-force composites, with a level axis after ``n_extrema`` if the target has one."""

    def project(field: xr.DataArray) -> np.ndarray:
        return _brute_force_composites(
            field, extrema, interpolation, MAX_KM, KM_SPACING, is_only_extrema_region=is_only_extrema_region
        )

    if "level" not in target.dims:
        return project(target)
    return np.stack([project(target.sel(level=level)) for level in target["level"].to_numpy()], axis=1)


def _assert_matches_brute_force(
    result: xr.DataArray,
    target: xr.DataArray,
    extrema: xr.Dataset,
    interpolation: CompositeInterpolation,
    *,
    is_only_extrema_region: bool = False,
) -> None:
    expected = _expected(target, extrema, interpolation, is_only_extrema_region=is_only_extrema_region)
    expected_dims = ("n_extrema", "level", "y_km", "x_km") if "level" in target.dims else ("n_extrema", "y_km", "x_km")
    steps = _argwhere_extrema(extrema)[:, 0]
    assert result.dims == expected_dims
    np.testing.assert_array_equal(result["time"].to_numpy(), extrema["time"].to_numpy()[steps])
    np.testing.assert_array_equal(result["y_km"].to_numpy(), KM_COORDS)
    np.testing.assert_array_equal(result["x_km"].to_numpy(), KM_COORDS)
    if "level" in target.dims:
        np.testing.assert_array_equal(result["level"].to_numpy(), target["level"].to_numpy())
    np.testing.assert_allclose(result.compute().to_numpy(), expected, rtol=1e-10, equal_nan=True)


def _as_int8(extrema: xr.Dataset) -> xr.Dataset:
    return extrema.assign(local_extrema=extrema["local_extrema"].astype(np.int8))


class TestExtremaCompositor:
    @pytest.mark.parametrize("mask_dtype", ["bool", "int8"])
    @pytest.mark.parametrize("is_only_extrema_region", [False, True])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize("with_vert_dim_name", [False, True], ids=["no_vert_dim_name", "vert_dim_name"])
    def test_dataarray_matches_brute_force(
        self,
        with_vert_dim_name: bool,
        interpolation: CompositeInterpolation,
        is_only_extrema_region: bool,
        mask_dtype: str,
    ) -> None:
        extrema = _extrema()
        target = _field(42, with_levels=with_vert_dim_name)
        compositor = _compositor(
            _as_int8(extrema) if mask_dtype == "int8" else extrema,
            interpolation=interpolation,
            is_only_extrema_region=is_only_extrema_region,
        )

        result = compositor(target, vert_dim_name="level" if with_vert_dim_name else None)

        _assert_matches_brute_force(
            result, target, extrema, interpolation, is_only_extrema_region=is_only_extrema_region
        )

    @pytest.mark.parametrize("mask_dtype", ["bool", "int8"])
    @pytest.mark.parametrize("is_only_extrema_region", [False, True])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize("with_vert_dim_name", [False, True], ids=["no_vert_dim_name", "vert_dim_name"])
    def test_dataset_matches_brute_force_per_variable(
        self,
        with_vert_dim_name: bool,
        interpolation: CompositeInterpolation,
        is_only_extrema_region: bool,
        mask_dtype: str,
    ) -> None:
        extrema = _extrema()
        first = _field(42, with_levels=with_vert_dim_name)
        dataset = xr.Dataset({"a": first, "b": first * 2.0 + 1.0})
        compositor = _compositor(
            _as_int8(extrema) if mask_dtype == "int8" else extrema,
            interpolation=interpolation,
            is_only_extrema_region=is_only_extrema_region,
        )

        result = compositor(dataset, vert_dim_name="level" if with_vert_dim_name else None)

        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == {"a", "b"}
        for name in ("a", "b"):
            _assert_matches_brute_force(
                result[name], dataset[name], extrema, interpolation, is_only_extrema_region=is_only_extrema_region
            )

    # "variable" is xarray's default name for a stacking dim, so a data variable may well be called that
    @pytest.mark.parametrize("names", [("a", "b"), ("variable", "b")], ids=["plain_names", "variable_named_variable"])
    @pytest.mark.parametrize("with_vert_dim_name", [False, True], ids=["no_vert_dim_name", "vert_dim_name"])
    def test_dataset_stacking_dim_does_not_leak_and_target_is_unchanged(
        self, with_vert_dim_name: bool, names: tuple[str, str]
    ) -> None:
        extrema = _extrema()
        first = _field(42, with_levels=with_vert_dim_name)
        dataset = xr.Dataset({names[0]: first, names[1]: first * 2.0 + 1.0})
        original = dataset.copy(deep=True)

        result = _compositor(extrema)(dataset, vert_dim_name="level" if with_vert_dim_name else None)

        assert isinstance(result, xr.Dataset)
        assert ExtremaCompositor._STACK_TMP_DIM not in result.dims
        assert ExtremaCompositor._STACK_TMP_DIM not in result.coords
        assert set(result.data_vars) == set(names)
        xr.testing.assert_identical(dataset, original)
        for name in names:
            _assert_matches_brute_force(result[name], dataset[name], extrema, CompositeInterpolation.GRIDDATA)

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_dask_backed_extrema_and_target_match_brute_force(self, is_lazy: bool) -> None:
        extrema = _extrema()
        target = _field(42)
        compositor = _compositor(_lazy(extrema) if is_lazy else extrema, is_only_extrema_region=True)

        result = compositor(target.chunk({"time": 2}) if is_lazy else target)

        assert isinstance(result.data, da.Array)
        _assert_matches_brute_force(
            result, target, extrema, CompositeInterpolation.GRIDDATA, is_only_extrema_region=True
        )

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_reused_compositor_gives_the_same_result_as_a_fresh_one(
        self, interpolation: CompositeInterpolation
    ) -> None:
        """State leaking from the first call into the second would show as a difference from a fresh compositor."""
        extrema = _extrema()
        first, second = _field(1), _field(2)
        reused = _compositor(extrema, interpolation=interpolation)

        reused(first)
        after_first = reused(second)

        fresh = _compositor(extrema, interpolation=interpolation)(second)
        np.testing.assert_array_equal(after_first.to_numpy(), fresh.to_numpy())
        _assert_matches_brute_force(after_first, second, extrema, interpolation)

    def test_one_compositor_composites_a_2d_field_and_a_3d_field(self) -> None:
        extrema = _extrema()
        flat, levelled = _field(1), _field(2, with_levels=True)
        compositor = _compositor(extrema)

        flat_result = compositor(flat)
        levelled_result = compositor(levelled, vert_dim_name="level")
        flat_again = compositor(flat)

        _assert_matches_brute_force(flat_result, flat, extrema, CompositeInterpolation.GRIDDATA)
        _assert_matches_brute_force(levelled_result, levelled, extrema, CompositeInterpolation.GRIDDATA)
        np.testing.assert_array_equal(flat_again.to_numpy(), flat_result.to_numpy())

    def test_target_may_lack_time_steps_that_have_no_extrema(self) -> None:
        """Only the steps with extrema have to be in the target."""
        extrema = _extrema()
        target = _field(42)

        result = _compositor(extrema)(target.isel(time=[0, 2, 3]))

        _assert_matches_brute_force(result, target, extrema, CompositeInterpolation.GRIDDATA)

    def test_custom_dimension_and_output_names(self) -> None:
        extrema = _extrema()
        target = _field(42)
        names = {"time": "t", "latitude": "y", "longitude": "x"}
        compositor = _compositor(extrema.rename(names), time_dim_name="t", lat_dim_name="y", lon_dim_name="x")

        result = compositor(target.rename(names), num_extrema_dim="extremum")

        assert result.dims == ("extremum", "y_km", "x_km")
        np.testing.assert_array_equal(result["t"].to_numpy(), TIMES[EXTREMA_STEPS])
        expected = _expected(target, extrema, CompositeInterpolation.GRIDDATA)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10, equal_nan=True)

    def test_interpolation_has_no_default(self) -> None:
        """Guards the decision not to default ``interpolation``.

        ``composite_about_extrema`` defaults to GRIDDATA and ``sum_counts_about_extrema`` to BILINEAR, so a default on
        the compositor would silently give one of them different values.
        """
        with pytest.raises(TypeError):
            ExtremaCompositor.from_extrema(_extrema(), **KWARGS)  # pyright: ignore[reportCallIssue]

    def test_settings_are_recorded_and_default_to_the_module_values(self) -> None:
        compositor = ExtremaCompositor.from_extrema(_extrema(), interpolation=CompositeInterpolation.BILINEAR)

        assert compositor.interpolation is CompositeInterpolation.BILINEAR
        assert compositor.max_km_extent == 2000  # noqa: PLR2004
        assert compositor.grid_km_spacing == 25  # noqa: PLR2004
        assert compositor.is_only_extrema_region is False
        assert (compositor.time_dim_name, compositor.lat_dim_name, compositor.lon_dim_name) == (
            "time",
            "latitude",
            "longitude",
        )


class TestExtremaCompositorFacts:
    scenarios: ClassVar[dict[str, CentresByStep]] = {
        "mixed": CENTRES_BY_STEP,
        "one_per_step": {0: ((20, 20),), 1: ((12, 30),), 2: ((25, 12),), 3: ((15, 10),)},
        "one_extremum": {2: ((30, 25),)},
        "outlier_step": {0: ((20, 20),), 1: ((12, 30), (25, 12), (30, 25), (15, 10), (10, 10)), 3: ((20, 35),)},
    }

    @pytest.mark.parametrize("is_lazy", [False, True])
    @pytest.mark.parametrize("scenario", list(scenarios))
    def test_facts_match_a_count_of_the_extrema(self, scenario: str, is_lazy: bool) -> None:
        extrema = _extrema(self.scenarios[scenario])
        centres = _argwhere_extrema(extrema)
        per_step = np.bincount(centres[:, 0], minlength=TIMES.size)

        compositor = _compositor(_lazy(extrema) if is_lazy else extrema)

        np.testing.assert_array_equal(compositor.extrema_per_step, per_step[per_step > 0])
        np.testing.assert_array_equal(compositor.step_times, TIMES[per_step > 0])
        assert compositor.n_extrema == len(centres)
        assert int(compositor.extrema_per_step.sum()) == compositor.n_extrema

    def test_steps_without_extrema_are_dropped(self) -> None:
        compositor = _compositor(_extrema())

        np.testing.assert_array_equal(compositor.step_times, TIMES[[0, 2, 3]])
        np.testing.assert_array_equal(compositor.extrema_per_step, [3, 1, 2])

    def test_n_extrema_is_the_length_of_the_output(self) -> None:
        compositor = _compositor(_extrema())

        assert compositor(_field(42)).sizes["n_extrema"] == compositor.n_extrema

    @pytest.mark.parametrize("name", ["extrema_per_step", "step_times"])
    def test_facts_are_read_only(self, name: str) -> None:
        """Changing one in place would make the length of the output disagree with the composites."""
        compositor = _compositor(_extrema())

        with pytest.raises(ValueError, match="read-only"):
            getattr(compositor, name)[0] = getattr(compositor, name)[-1]


class TestExtremaCompositorPublicSurface:
    def test_only_settings_and_facts_are_public_fields(self) -> None:
        names = {field.name for field in dataclasses.fields(ExtremaCompositor) if not field.name.startswith("_")}

        assert names == {
            "interpolation",
            "max_km_extent",
            "grid_km_spacing",
            "is_only_extrema_region",
            "time_dim_name",
            "lat_dim_name",
            "lon_dim_name",
            "extrema_per_step",
            "step_times",
        }

    def test_is_frozen(self) -> None:
        compositor = _compositor(_extrema())

        with pytest.raises(dataclasses.FrozenInstanceError):
            compositor.max_km_extent = 1.0  # pyright: ignore[reportAttributeAccessIssue]


class TestExtremaCompositorPickle:
    @pytest.mark.parametrize("is_lazy", [False, True])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    def test_round_trip_composites_identically(self, interpolation: CompositeInterpolation, is_lazy: bool) -> None:
        extrema = _extrema()
        target = _field(42)
        original = _compositor(
            _lazy(extrema) if is_lazy else extrema, interpolation=interpolation, is_only_extrema_region=True
        )

        restored = pickle.loads(pickle.dumps(original))

        assert isinstance(restored, ExtremaCompositor)
        np.testing.assert_array_equal(restored.extrema_per_step, original.extrema_per_step)
        np.testing.assert_array_equal(restored.step_times, original.step_times)
        np.testing.assert_array_equal(
            restored(target).compute().to_numpy(), original(target).compute().to_numpy(), strict=True
        )


def _times(indices: list[int]) -> xr.DataArray:
    return xr.DataArray(TIMES[indices], dims="time")


class TestExtremaCompositorForTimes:
    """``for_times`` is checked against a compositor built from ``extrema.sel(time=times)``."""

    @pytest.mark.parametrize("is_lazy", [False, True], ids=["numpy_extrema", "dask_extrema"])
    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize(
        "subset",
        [
            pytest.param([0, 3], id="drops_a_middle_step_with_extrema"),
            pytest.param([1, 2], id="includes_a_step_without_extrema"),
            pytest.param([3], id="single_step"),
            pytest.param([0, 1, 2, 3], id="all_steps"),
        ],
    )
    def test_equals_a_compositor_built_from_the_subset(
        self, subset: list[int], interpolation: CompositeInterpolation, is_only_extrema_region: bool, is_lazy: bool
    ) -> None:
        extrema = _extrema()
        given = _lazy(extrema) if is_lazy else extrema
        options: dict[str, Any] = {"interpolation": interpolation, "is_only_extrema_region": is_only_extrema_region}
        times = _times(subset)
        field = _field(42).sel(time=times.to_numpy())

        narrowed = _compositor(given, **options).for_times(times)
        direct = _compositor(given.sel(time=times.to_numpy()), **options)

        assert isinstance(narrowed, ExtremaCompositor)
        np.testing.assert_array_equal(narrowed.step_times, direct.step_times)
        np.testing.assert_array_equal(narrowed.extrema_per_step, direct.extrema_per_step)
        np.testing.assert_array_equal(narrowed._centres, direct._centres)
        assert narrowed.n_extrema == direct.n_extrema
        xr.testing.assert_equal(narrowed(field).compute(), direct(field).compute())

    def test_keeps_the_settings_of_the_parent(self) -> None:
        parent = _compositor(_extrema(), interpolation=CompositeInterpolation.BILINEAR, is_only_extrema_region=True)

        narrowed = parent.for_times(_times([0, 3]))

        for field in dataclasses.fields(parent):
            if field.name in {"extrema_per_step", "step_times", "_centres", "_filtered"}:
                continue
            assert getattr(narrowed, field.name) is getattr(parent, field.name), field.name

    def test_ignores_times_the_compositor_does_not_have(self) -> None:
        compositor = _compositor(_extrema())
        unknown = np.datetime64("2030-01-01T00", "h")
        times = xr.DataArray(np.array([TIMES[3], unknown]), dims="time")

        narrowed = compositor.for_times(times)

        np.testing.assert_array_equal(narrowed.step_times, TIMES[[3]])
        np.testing.assert_array_equal(narrowed.extrema_per_step, [2])

    def test_order_follows_the_compositor_not_times(self) -> None:
        compositor = _compositor(_extrema(), is_only_extrema_region=True)
        field = _field(42).sel(time=TIMES[[0, 2, 3]])

        in_order = compositor.for_times(_times([0, 2, 3]))
        reversed_ = compositor.for_times(_times([3, 2, 0]))

        np.testing.assert_array_equal(reversed_.step_times, TIMES[[0, 2, 3]])
        np.testing.assert_array_equal(reversed_._centres, in_order._centres)
        xr.testing.assert_equal(reversed_(field).compute(), in_order(field).compute())

    @pytest.mark.parametrize("unit", ["ns", "s", "m"])
    @pytest.mark.parametrize("subset", [[0, 2, 3], [0, 3]], ids=["all_extrema_steps", "drops_a_step"])
    def test_times_of_another_precision_keep_the_same_steps(self, unit: str, subset: list[int]) -> None:
        extrema = _extrema()
        times = _times(subset).astype(f"datetime64[{unit}]")
        field = _field(42).sel(time=TIMES[subset])

        narrowed = _compositor(extrema).for_times(times)
        direct = _compositor(extrema.sel(time=TIMES[subset]))

        np.testing.assert_array_equal(narrowed.step_times, direct.step_times)
        np.testing.assert_array_equal(narrowed._centres, direct._centres)
        xr.testing.assert_equal(narrowed(field).compute(), direct(field).compute())

    def test_chaining_restricts_to_the_times_in_both(self) -> None:
        compositor = _compositor(_extrema(), is_only_extrema_region=True)
        field = _field(42).sel(time=TIMES[[3]])

        chained = compositor.for_times(_times([0, 2, 3])).for_times(_times([3]))
        once = compositor.for_times(_times([3]))

        np.testing.assert_array_equal(chained._centres, once._centres)
        xr.testing.assert_equal(chained(field).compute(), once(field).compute())

    def test_chaining_with_disjoint_times_raises(self) -> None:
        compositor = _compositor(_extrema())

        with pytest.raises(ValueError, match="at least one time step with extrema"):
            compositor.for_times(_times([0, 2])).for_times(_times([3]))

    @pytest.mark.parametrize("is_lazy", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_parent_is_unchanged(self, is_lazy: bool) -> None:
        extrema = _extrema()
        parent = _compositor(_lazy(extrema) if is_lazy else extrema, is_only_extrema_region=True)
        field = _field(42)
        centres, step_times = parent._centres.copy(), parent.step_times.copy()
        per_step, n_extrema = parent.extrema_per_step.copy(), parent.n_extrema
        before = parent(field).compute()

        parent.for_times(_times([2, 3]))

        np.testing.assert_array_equal(parent._centres, centres)
        np.testing.assert_array_equal(parent.step_times, step_times)
        np.testing.assert_array_equal(parent.extrema_per_step, per_step)
        assert parent.n_extrema == n_extrema
        xr.testing.assert_equal(parent(field).compute(), before)

    @pytest.mark.parametrize("name", ["extrema_per_step", "step_times", "_centres"])
    def test_arrays_are_read_only(self, name: str) -> None:
        narrowed = _compositor(_extrema()).for_times(_times([0, 3]))

        with pytest.raises(ValueError, match="read-only"):
            getattr(narrowed, name)[0] = getattr(narrowed, name)[-1]

    @pytest.mark.parametrize(
        "times",
        [
            pytest.param(xr.DataArray(np.array(["a", "b"]), dims="time"), id="strings"),
            pytest.param(xr.DataArray(np.array([0, 1, 2]), dims="time"), id="integers"),
        ],
    )
    def test_times_of_another_kind_raise(self, times: xr.DataArray) -> None:
        with pytest.raises(ValueError, match="same kind"):
            _compositor(_extrema()).for_times(times)

    def test_times_without_a_step_with_extrema_raise(self) -> None:
        with pytest.raises(ValueError, match="at least one time step with extrema"):
            _compositor(_extrema()).for_times(_times([1]))

    @pytest.mark.parametrize("is_lazy", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_a_narrowed_compositor_survives_pickle(self, is_lazy: bool) -> None:
        extrema = _extrema()
        narrowed = _compositor(_lazy(extrema) if is_lazy else extrema, is_only_extrema_region=True).for_times(
            _times([0, 3])
        )
        field = _field(42).sel(time=TIMES[[0, 3]])

        restored = pickle.loads(pickle.dumps(narrowed))

        assert isinstance(restored, ExtremaCompositor)
        np.testing.assert_array_equal(restored.step_times, narrowed.step_times)
        np.testing.assert_array_equal(restored._centres, narrowed._centres)
        xr.testing.assert_equal(restored(field).compute(), narrowed(field).compute())


class TestExtremaCompositorValidation:
    """Errors in ``extrema`` come from ``from_extrema`` alone. Errors in the target come from the call."""

    extrema_errors: tuple[Any, ...] = (
        pytest.param(
            lambda e: e.drop_vars("local_extrema"), {}, _message_about("local_extrema"), id="missing_local_extrema"
        ),
        pytest.param(
            lambda e: e.drop_vars("extrema_filtered"),
            {"is_only_extrema_region": True},
            _message_about("extrema_filtered"),
            id="missing_filtered_with_region_mask",
        ),
        pytest.param(
            lambda e: e.expand_dims({"pressure_level": np.array([500.0, 850.0])}),
            {},
            _message_about("pressure_level"),
            id="extra_dimension",
        ),
        pytest.param(
            lambda e: e.assign(
                extrema_filtered=e["extrema_filtered"].expand_dims({"pressure_level": np.array([500.0, 850.0])})
            ),
            {"is_only_extrema_region": True},
            _message_about("extrema_filtered"),
            id="filtered_with_extra_dimension",
        ),
        pytest.param(
            lambda e: e.isel(time=0, drop=True), {}, _message_about("time"), id="local_extrema_lacks_a_dimension"
        ),
        pytest.param(lambda e: e.drop_vars("time"), {}, _message_about("time"), id="no_time_coordinate"),
        pytest.param(
            lambda e: e.assign(local_extrema=xr.zeros_like(e["local_extrema"])),
            {},
            _message_about("at least one extremum"),
            id="no_extremum",
        ),
    )

    @pytest.mark.parametrize(("break_extrema", "kwargs", "message"), extrema_errors)
    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_from_extrema_raises_for_bad_extrema_without_a_target(
        self, break_extrema: Callable[[xr.Dataset], xr.Dataset], kwargs: dict[str, Any], message: str, is_lazy: bool
    ) -> None:
        extrema = break_extrema(_extrema())
        if is_lazy:
            extrema = extrema.chunk({"time": 1}) if "time" in extrema.dims else extrema

        with pytest.raises(ValueError, match=message):
            _compositor(extrema, **kwargs)

    def test_ignores_odd_filtered_if_only_extrema_region_is_not_requested(self) -> None:
        extrema = _extrema()
        odd = extrema.assign(
            extrema_filtered=extrema["extrema_filtered"].expand_dims({"pressure_level": np.array([500.0, 850.0])})
        )

        assert _compositor(odd, is_only_extrema_region=False).n_extrema == 6  # noqa: PLR2004

    def test_valid_extrema_do_not_raise(self) -> None:
        assert _compositor(_extrema()).n_extrema == 6  # noqa: PLR2004

    @pytest.mark.parametrize("missing", ["time", "latitude", "longitude"])
    def test_call_raises_if_target_lacks_a_dimension(self, missing: str) -> None:
        compositor = _compositor(_extrema())

        with pytest.raises(ValueError, match=_message_about(missing)):
            compositor(_field(42).rename({missing: "wrong"}))

    def test_call_raises_if_vert_dim_is_not_in_target(self) -> None:
        compositor = _compositor(_extrema())

        with pytest.raises(ValueError, match=_message_about("level")):
            compositor(_field(42), vert_dim_name="level")

    def test_call_raises_if_a_step_with_extrema_is_missing_from_target(self) -> None:
        compositor = _compositor(_extrema())

        # The third step has an extremum, but is not in the target
        with pytest.raises(ValueError, match=_message_about("time")):
            compositor(_field(42).isel(time=[0, 1]))

    @pytest.mark.parametrize("is_lazy", [False, True])
    def test_call_raises_if_target_has_duplicate_times(self, is_lazy: bool) -> None:
        duplicated = _field(42).isel(time=[0, 0, 1, 2, 3])
        if is_lazy:
            duplicated = duplicated.chunk({"time": 1})

        with pytest.raises(ValueError, match=_message_about("time")):
            _compositor(_extrema())(duplicated)

    @pytest.mark.parametrize("dim", ["latitude", "longitude"])
    def test_call_raises_if_grid_is_shifted(self, dim: str) -> None:
        target = _field(42)
        shifted = target.assign_coords({dim: target[dim] + 0.25})

        with pytest.raises(ValueError, match=_message_about(dim)):
            _compositor(_extrema())(shifted)

    @pytest.mark.parametrize("dim", ["latitude", "longitude"])
    def test_call_raises_if_extrema_are_on_a_subset_of_the_target_grid(self, dim: str) -> None:
        subset = _extrema().isel({dim: slice(0, -1)})

        with pytest.raises(ValueError, match=_message_about(dim)):
            _compositor(subset)(_field(42))

    def test_call_raises_if_dataset_variables_have_different_dimensions(self) -> None:
        dataset = xr.Dataset({"a": _field(1, with_levels=True), "b": _field(2)})

        with pytest.raises(ValueError, match="dimensions"):
            _compositor(_extrema())(dataset, vert_dim_name="level")

    def test_a_failed_call_leaves_the_compositor_usable(self) -> None:
        extrema = _extrema()
        compositor = _compositor(extrema)
        with pytest.raises(ValueError, match=_message_about("time")):
            compositor(_field(42).isel(time=[0, 1]))

        target = _field(42)
        _assert_matches_brute_force(compositor(target), target, extrema, CompositeInterpolation.GRIDDATA)

    @pytest.mark.parametrize(
        ("break_extrema", "message"),
        [
            pytest.param(lambda e: e.drop_vars("local_extrema"), _message_about("local_extrema"), id="missing_mask"),
            pytest.param(
                lambda e: e.assign(local_extrema=xr.zeros_like(e["local_extrema"])),
                _message_about("at least one extremum"),
                id="no_extremum",
            ),
        ],
    )
    def test_extrema_error_is_reported_before_target_error(
        self, break_extrema: Callable[[xr.Dataset], xr.Dataset], message: str
    ) -> None:
        """With both inputs wrong, the error about the extrema wins, not the one about the target."""
        bad_extrema = break_extrema(_extrema())
        bad_target = _field(42).rename(latitude="wrong")

        with pytest.raises(ValueError, match=message):
            composite_about_extrema(bad_target, bad_extrema, **KWARGS)


class TestExtremaCompositorCounting:
    """The count of extrema per step is the only compute. Compositing never repeats it."""

    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_count_is_computed_once_and_composites_compute_nothing(self, lazy_extrema: bool) -> None:
        extrema = _extrema()
        starts: list[int] = []
        touched_target: list[bool] = []
        first = _field(1).chunk({"time": 1})
        second = _field(2, with_levels=True).chunk({"time": 1})
        target_names = {first.data.name, second.data.name}

        def on_start(dsk: Mapping[Hashable, object]) -> None:
            starts.append(1)
            touched_target.extend(isinstance(key, tuple) and key[0] in target_names for key in dsk)

        with Callback(start=on_start):
            compositor = _compositor(_lazy(extrema) if lazy_extrema else extrema)
            computes_to_build = len(starts)
            result_a = compositor(first)
            result_b = compositor(second, vert_dim_name="level")

            assert computes_to_build <= 1
            if lazy_extrema:
                assert computes_to_build == 1
            assert len(starts) == computes_to_build
            assert isinstance(result_a.data, da.Array)
            assert isinstance(result_b.data, da.Array)
            assert not any(touched_target)

        _assert_matches_brute_force(result_a, first.compute(), extrema, CompositeInterpolation.GRIDDATA)
        _assert_matches_brute_force(result_b, second.compute(), extrema, CompositeInterpolation.GRIDDATA)

    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_each_composite_computes_once_without_repeating_the_count(self, lazy_extrema: bool) -> None:
        extrema = _extrema()
        starts: list[int] = []

        with Callback(start=lambda _dsk: starts.append(1)):
            compositor = _compositor(_lazy(extrema) if lazy_extrema else extrema)
            built = len(starts)
            compositor(_field(1).chunk({"time": 1})).compute()
            compositor(_field(2).chunk({"time": 1})).compute()

        assert len(starts) == built + 2

    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_narrowing_computes_nothing(self, is_only_extrema_region: bool) -> None:
        extrema = _lazy(_extrema())
        starts: list[int] = []
        field = _field(1).chunk({"time": 1})

        with Callback(start=lambda _dsk: starts.append(1)):
            parent = _compositor(extrema, is_only_extrema_region=is_only_extrema_region)
            computes_to_build = len(starts)
            results = []
            for window in ([0, 3], [2, 3], [3]):
                narrowed = parent.for_times(_times(window))
                results.append(narrowed(field.sel(time=TIMES[window])))

            assert computes_to_build == 1
            assert len(starts) == computes_to_build
            assert all(isinstance(result.data, da.Array) for result in results)

    @staticmethod
    def _counts() -> xr.Dataset:
        """Dask-backed grid counts for every step of ``TIMES``, one chunk per step."""
        rng = np.random.default_rng(42)
        dims = ("time", "latitude", "longitude")
        shape = (TIMES.size, LATS.size, LONS.size)
        n_obs = rng.poisson(3, size=shape).astype(np.int32)
        n_mog = rng.binomial(n_obs, 0.3).astype(np.int32)
        counts = xr.Dataset(
            {"n_obs": (dims, n_obs), "n_mog": (dims, n_mog)},
            coords={"time": TIMES, "latitude": LATS, "longitude": LONS},
        )
        return counts.chunk({"time": 1})

    @pytest.mark.parametrize("is_only_extrema_region", [False, True], ids=["whole-field", "extrema-region"])
    def test_narrowed_sum_counts_computes_nothing(self, is_only_extrema_region: bool) -> None:
        extrema = _lazy(_extrema())
        starts: list[int] = []
        counts = self._counts()

        with Callback(start=lambda _dsk: starts.append(1)):
            parent = _compositor(extrema, is_only_extrema_region=is_only_extrema_region)
            computes_to_build = len(starts)
            sums = []
            for window in ([0, 3], [2, 3], [3]):
                narrowed = parent.for_times(_times(window))
                sums.append(narrowed.sum_counts(counts))

            assert computes_to_build == 1
            assert len(starts) == computes_to_build
            assert all(isinstance(array.data, da.Array) for summed in sums for array in summed.data_vars.values())


class TestExtremaCompositorCentres:
    """The compositor keeps where each extremum is, not the mask, so a composite's tasks never read ``extrema``."""

    # Seven steps, several extrema in some, none in steps 1, 4 and 5. Out of row-major order on purpose.
    LONG_TIMES: ClassVar[np.ndarray] = np.array(
        [f"2025-12-29T{hour:02d}" for hour in range(0, 21, 3)], dtype="datetime64[h]"
    )
    LONG_CENTRES: ClassVar[CentresByStep] = {
        0: ((20, 20), (12, 30), (25, 12)),
        2: ((30, 25), (8, 8)),
        3: ((15, 10),),
        6: ((20, 35), (10, 10), (33, 30)),
    }

    @staticmethod
    def _layer_names(array: da.Array) -> set[str]:
        return set(array.__dask_graph__().layers)  # pyright: ignore[reportAttributeAccessIssue]

    @staticmethod
    def _key_names(array: da.Array) -> set[Any]:
        return {key[0] if isinstance(key, tuple) else key for key in array.__dask_graph__()}

    @staticmethod
    def _lazy_with_tasks(extrema: xr.Dataset) -> xr.Dataset:
        """Dask-backed extrema whose mask is the output of real tasks, as it is when it comes from a computation.

        Chunks of an array made from numpy data are stored as data, not tasks, so would never be seen to run.
        """
        lazy = _lazy(extrema)
        return lazy.assign(local_extrema=~~lazy["local_extrema"])

    def _long_extrema(self) -> xr.Dataset:
        return _extrema_dataset(LATS, LONS, self.LONG_TIMES, self.LONG_CENTRES)

    def _long_field(self, seed: int) -> xr.DataArray:
        rng = np.random.default_rng(seed)
        coords = {"time": self.LONG_TIMES, "latitude": LATS, "longitude": LONS}
        return xr.DataArray(
            rng.normal(size=(self.LONG_TIMES.size, LATS.size, LONS.size)),
            dims=("time", "latitude", "longitude"),
            coords=coords,
        )

    def test_no_task_of_extrema_is_in_a_composite_graph_without_region_masking(self) -> None:
        extrema = self._lazy_with_tasks(_extrema())
        extrema_layers = self._layer_names(extrema["local_extrema"].data)
        compositor = _compositor(extrema)

        composite = compositor(_field(1).chunk({"time": 1}))

        assert extrema_layers
        assert not extrema_layers & self._layer_names(composite.data)
        assert not extrema_layers & self._key_names(composite.data)

    def test_computing_one_composite_runs_no_task_of_extrema(self) -> None:
        extrema = self._lazy_with_tasks(_extrema())
        extrema_layers = self._layer_names(extrema["local_extrema"].data)
        compositor = _compositor(extrema)
        composite = compositor(_field(1).chunk({"time": 1}))
        ran: list[Any] = []

        def record(key: Any, _dsk: Any, _state: Any) -> None:
            if isinstance(key, tuple) and key[0] in extrema_layers:
                ran.append(key)

        with Callback(pretask=record):
            dask_compute(composite.data, scheduler="sync", optimize_graph=False)

        assert ran == []

    @pytest.mark.parametrize("interpolation", list(CompositeInterpolation))
    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_region_masking_matches_brute_force(
        self, lazy_extrema: bool, interpolation: CompositeInterpolation
    ) -> None:
        extrema = _extrema()
        target = _field(1).chunk({"time": 2})
        compositor = _compositor(
            _lazy(extrema) if lazy_extrema else extrema, interpolation=interpolation, is_only_extrema_region=True
        )

        _assert_matches_brute_force(
            compositor(target), target.compute(), extrema, interpolation, is_only_extrema_region=True
        )

    @pytest.mark.parametrize(
        "second_time_chunk",
        [pytest.param(1, id="same_time_chunks"), pytest.param(2, id="different_time_chunks")],
    )
    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_each_extrema_filtered_chunk_task_runs_once_for_two_composites(
        self, lazy_extrema: bool, second_time_chunk: int
    ) -> None:
        extrema = _extrema()
        compositor = _compositor(_lazy(extrema) if lazy_extrema else extrema, is_only_extrema_region=True)
        filtered = compositor._filtered
        assert isinstance(filtered, da.Array)
        first = compositor(_field(1).chunk({"time": 1}))
        second = compositor(_field(2).chunk({"time": second_time_chunk}))
        runs: Counter[Any] = Counter()

        def count(key: Any, _dsk: Any, _state: Any) -> None:
            if isinstance(key, tuple) and key[0] == filtered.name:
                runs[key] += 1

        with Callback(pretask=count):
            dask_compute(first.data, second.data, scheduler="sync", optimize_graph=False)

        assert len(runs) > 0
        assert set(runs.values()) == {1}

    def test_no_task_of_extrema_is_in_a_narrowed_composite_graph_without_region_masking(self) -> None:
        extrema = self._lazy_with_tasks(_extrema())
        extrema_layers = self._layer_names(extrema["local_extrema"].data)
        narrowed = _compositor(extrema).for_times(_times([2, 3]))

        composite = narrowed(_field(1).sel(time=TIMES[[2, 3]]).chunk({"time": 1}))

        assert extrema_layers
        assert not extrema_layers & self._layer_names(composite.data)
        assert not extrema_layers & self._key_names(composite.data)

    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_each_extrema_filtered_chunk_task_runs_once_for_two_narrowed_composites(self, lazy_extrema: bool) -> None:
        extrema = _extrema()
        parent = _compositor(_lazy(extrema) if lazy_extrema else extrema, is_only_extrema_region=True)
        filtered = parent._filtered
        assert isinstance(filtered, da.Array)
        # Step 2 is in both windows, so its chunk task is shared
        first = parent.for_times(_times([0, 2]))(_field(1).sel(time=TIMES[[0, 2]]).chunk({"time": 1}))
        second = parent.for_times(_times([2, 3]))(_field(2).sel(time=TIMES[[2, 3]]).chunk({"time": 1}))
        runs: Counter[Any] = Counter()

        def count(key: Any, _dsk: Any, _state: Any) -> None:
            if isinstance(key, tuple) and key[0] == filtered.name:
                runs[key] += 1

        with Callback(pretask=count):
            dask_compute(first.data, second.data, scheduler="sync", optimize_graph=False)

        assert len(runs) > 0
        assert set(runs.values()) == {1}

    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    @pytest.mark.parametrize(
        "time_chunks",
        [
            pytest.param(1, id="chunks_of_1"),
            pytest.param(2, id="chunks_of_2"),
            pytest.param(3, id="chunks_of_3"),
            pytest.param((3, 1, 3), id="uneven"),
            pytest.param((1, 5, 1), id="uneven_across_empty_steps"),
        ],
    )
    def test_centres_split_correctly_across_target_time_chunks(
        self, time_chunks: int | tuple[int, ...], lazy_extrema: bool
    ) -> None:
        extrema = self._long_extrema()
        target = self._long_field(3)
        compositor = _compositor(
            extrema.chunk({"time": 2}) if lazy_extrema else extrema, interpolation=CompositeInterpolation.BILINEAR
        )

        result = compositor(target.chunk({"time": time_chunks}))

        _assert_matches_brute_force(result, target, extrema, CompositeInterpolation.BILINEAR)

    @pytest.mark.parametrize("is_int8", [False, True], ids=["bool_mask", "int8_mask"])
    @pytest.mark.parametrize("lazy_extrema", [False, True], ids=["numpy_extrema", "dask_extrema"])
    def test_centres_are_argwhere_of_the_kept_steps_renumbered(self, lazy_extrema: bool, is_int8: bool) -> None:
        extrema = self._long_extrema()
        mask: np.ndarray = extrema["local_extrema"].transpose("time", "latitude", "longitude").to_numpy()
        found = np.argwhere(mask)
        kept_steps = np.unique(found[:, 0])
        expected = np.column_stack([np.searchsorted(kept_steps, found[:, 0]), found[:, 1:]])
        given = _as_int8(extrema) if is_int8 else extrema

        compositor = _compositor(given.chunk({"time": 2}) if lazy_extrema else given)

        assert kept_steps.tolist() == [0, 2, 3, 6]
        assert compositor._centres.shape == (compositor.n_extrema, 3)
        assert np.issubdtype(compositor._centres.dtype, np.integer)
        np.testing.assert_array_equal(compositor._centres, expected)

    def test_centres_are_read_only(self) -> None:
        compositor = _compositor(_extrema())

        assert not compositor._centres.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            compositor._centres[0, 0] = 1

    def test_centres_do_not_change_if_the_input_mask_does(self) -> None:
        extrema = _extrema()
        compositor = _compositor(extrema)
        before = compositor._centres.copy()

        extrema["local_extrema"].to_numpy()[...] = False

        np.testing.assert_array_equal(compositor._centres, before)

    def test_mask_is_no_longer_stored(self) -> None:
        compositor = _compositor(_extrema())

        assert not hasattr(compositor, "_centre_mask")
