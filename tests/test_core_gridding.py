# Expected longitudes, levels and counts are literal values in these tests, so the magic-value rule does not apply.
# ruff: noqa: PLR2004
import ast
import pickle
import subprocess
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import dask
import dask.array as da
import dask.config
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback
from numpy.typing import ArrayLike

from rojak.core.gridding import grid_observations

REPO_ROOT = Path(__file__).resolve().parents[1]
GRIDDING_SOURCE = REPO_ROOT / "src" / "rojak" / "core" / "gridding.py"
COVERAGE_SOURCE = REPO_ROOT / "src" / "rojak" / "core" / "_coverage.py"

T0 = np.datetime64("2020-01-01T00")
TIME = T0 + np.arange(4) * np.timedelta64(3, "h")  # 00, 03, 06, 09 UTC
LAT = np.array([-1.0, 0.0, 1.0, 2.0])
LON = np.array([0.0, 1.0, 2.0, 3.0])
LEVEL = np.array([850.0, 925.0, 1000.0])

DIMS_2D = [("time", "latitude", "longitude"), ("longitude", "latitude", "time"), ("latitude", "time", "longitude")]
DIMS_3D = [
    ("time", "level", "latitude", "longitude"),
    ("level", "longitude", "time", "latitude"),
    ("longitude", "latitude", "level", "time"),
    ("latitude", "time", "longitude", "level"),
]


@dataclass(frozen=True)
class Event:
    """Structural match for the EventCondition protocol."""

    column: str
    threshold: float


def make_template(
    dims: tuple[str, ...],
    *,
    lat: np.ndarray = LAT,
    lon: np.ndarray = LON,
    time: np.ndarray = TIME,
    level: np.ndarray | None = None,
    chunks: tuple[int, ...] | None = None,
) -> xr.DataArray:
    """Template grid with the given dims. Values are never read, so they are zeros (lazy if chunks are given)."""
    coords: dict[str, np.ndarray] = {"time": time, "latitude": lat, "longitude": lon}
    if level is not None:
        coords["level"] = level
    shape = tuple(len(coords[dim]) for dim in dims)
    data = np.zeros(shape) if chunks is None else da.zeros(shape, chunks=chunks)
    return xr.DataArray(data, dims=dims, coords={dim: coords[dim] for dim in dims})


def make_obs(
    lat: ArrayLike,
    lon: ArrayLike,
    time: ArrayLike,
    *,
    level: ArrayLike | None = None,
    speed: ArrayLike | None = None,
) -> pd.DataFrame:
    lat_arr = np.asarray(lat, dtype=float)
    time_arr = np.asarray(time)
    n = len(lat_arr)
    data: dict[str, object] = {
        "datetime": pd.to_datetime(time_arr),
        "latitude": lat_arr,
        "longitude": np.asarray(lon, dtype=float),
        "speed": np.zeros(n) if speed is None else np.asarray(speed, dtype=float),
    }
    if level is not None:
        data["level"] = np.asarray(level, dtype=float)
    return pd.DataFrame(data)


def one_row(lat: float, lon: float, *, level: float | None = None, time: np.datetime64 = TIME[0]) -> pd.DataFrame:
    levels = None if level is None else [level]
    return make_obs([lat], [lon], [time], level=levels)


def grid(
    obs: pd.DataFrame,
    template: xr.DataArray,
    *,
    events: tuple[Event, ...] = (),
    time_tolerance: np.timedelta64 | None = None,
    npartitions: int = 1,
) -> xr.Dataset:
    level_column = "level" if "level" in template.dims else None
    observations = dd.from_pandas(obs, npartitions=npartitions)
    return grid_observations(
        observations,
        template,
        events=events,
        time_tolerance=time_tolerance,
        level_column=level_column,
        level_dim=level_column,
    )


def random_observations(n: int = 400) -> pd.DataFrame:
    """Random rows, some of them off the grid, with no missing values and no exact ties."""
    rng = np.random.default_rng(42)
    lat = rng.uniform(-1.8, 2.8, n)
    lon = rng.uniform(-0.8, 3.8, n)
    time = T0 + rng.integers(-90, 630, n).astype("timedelta64[m]")
    level = rng.uniform(800.0, 1050.0, n)
    speed = rng.uniform(0.0, 40.0, n)
    return make_obs(lat, lon, time, level=level, speed=speed)


# Brute-force reference. Deliberately independent of rojak: explicit loops over coordinates, no nearest_index.


def _naive_utc_seconds(value: object) -> float:
    stamp = pd.Timestamp(value)  # type: ignore[call-overload]
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return float((stamp.to_datetime64() - TIME[0]) / np.timedelta64(1, "s"))


def _brute_time(value: object, times: np.ndarray, tolerance_seconds: float) -> int | None:
    if pd.isna(value):  # type: ignore[arg-type]
        return None
    instant = _naive_utc_seconds(value)
    best, best_distance = 0, np.inf
    for index, candidate in enumerate(times):
        distance = abs(instant - _naive_utc_seconds(candidate))
        if distance < best_distance or (distance == best_distance and candidate > times[best]):
            best, best_distance = index, distance
    return best if best_distance <= tolerance_seconds else None


def _brute_axis(value: float, coordinate: np.ndarray) -> int | None:
    """Nearest index on a regular, non-periodic axis; ties go to the larger value; dropped beyond half a cell."""
    if np.isnan(value):
        return None
    ordered = np.sort(coordinate)
    half_cell = (ordered[1] - ordered[0]) / 2
    if value < ordered[0] - half_cell or value > ordered[-1] + half_cell:
        return None
    best, best_distance = 0, np.inf
    for index, candidate in enumerate(coordinate):
        distance = abs(value - candidate)
        if distance < best_distance or (distance == best_distance and candidate > coordinate[best]):
            best, best_distance = index, distance
    return best


def _brute_periodic_lon(value: float, coordinate: np.ndarray) -> int | None:
    """Nearest index on a global longitude axis, measuring distance round the seam; ties go to the larger value."""
    if np.isnan(value):
        return None
    low = coordinate.min()
    value = (value - low) % 360.0 + low  # express the observation in the template's convention
    best, best_distance = 0, np.inf
    for index, candidate in enumerate(coordinate):
        distance = abs((value - candidate + 180.0) % 360.0 - 180.0)
        if distance < best_distance or (distance == best_distance and candidate > coordinate[best]):
            best, best_distance = index, distance
    return best


def canonical_dims(template: xr.DataArray) -> tuple[str, ...]:
    return ("time", "level", "latitude", "longitude") if "level" in template.dims else ("time", "latitude", "longitude")


def brute_counts(
    obs: pd.DataFrame,
    template: xr.DataArray,
    *,
    events: tuple[Event, ...] = (),
    time_tolerance: np.timedelta64 | None = None,
    periodic_lon: bool = False,
) -> tuple[dict[str, np.ndarray], int]:
    """Counts in canonical (time, [level], lat, lon) order, plus the number of unlocated rows."""
    dims = canonical_dims(template)
    coords = {dim: template[dim].to_numpy() for dim in dims}
    shape = tuple(len(coords[dim]) for dim in dims)
    if time_tolerance is None:
        tolerance_seconds = float(np.median(np.diff(coords["time"])) / np.timedelta64(1, "s")) / 2
    else:
        tolerance_seconds = float(time_tolerance / np.timedelta64(1, "s"))

    counts: dict[str, np.ndarray] = {"n_obs": np.zeros(shape, dtype=np.int64)}
    for event in events:
        counts[f"n_{event.column}_gt_{event.threshold:g}"] = np.zeros(shape, dtype=np.int64)

    n_unlocated = 0
    for record in obs.to_dict("records"):
        index: list[int | None] = [_brute_time(record["datetime"], coords["time"], tolerance_seconds)]
        if "level" in dims:
            index.append(_brute_axis(record["level"], coords["level"]))
        index.append(_brute_axis(record["latitude"], coords["latitude"]))
        if periodic_lon:
            index.append(_brute_periodic_lon(record["longitude"], coords["longitude"]))
        else:
            index.append(_brute_axis(record["longitude"], coords["longitude"]))
        if any(part is None for part in index):
            n_unlocated += 1
            continue
        cell = tuple(int(part) for part in index if part is not None)
        np.add.at(counts["n_obs"], cell, 1)
        for event in events:
            if record[event.column] > event.threshold:
                np.add.at(counts[f"n_{event.column}_gt_{event.threshold:g}"], cell, 1)
    return counts, n_unlocated


def assert_matches_brute(
    result: xr.Dataset,
    obs: pd.DataFrame,
    template: xr.DataArray,
    *,
    events: tuple[Event, ...] = (),
    time_tolerance: np.timedelta64 | None = None,
    periodic_lon: bool = False,
) -> None:
    counts, n_unlocated = brute_counts(
        obs, template, events=events, time_tolerance=time_tolerance, periodic_lon=periodic_lon
    )
    for name, expected in counts.items():
        expected_in_template_order = xr.DataArray(expected, dims=canonical_dims(template)).transpose(*template.dims)
        assert result[name].dims == template.dims
        assert np.array_equal(result[name].to_numpy(), expected_in_template_order.to_numpy()), name
    assert int(result["n_unlocated"].to_numpy()) == n_unlocated


def single_cell(result: xr.Dataset) -> xr.DataArray:
    """The one cell of n_obs that holds a count, as a scalar DataArray whose coords give its location."""
    hits = np.argwhere(result["n_obs"].to_numpy() > 0)
    assert len(hits) == 1, f"expected exactly one occupied cell, found {len(hits)}"
    return result["n_obs"].isel(dict(zip(result["n_obs"].dims, hits[0].tolist(), strict=True)))


class TestOutputStructure:
    @pytest.mark.parametrize("dims", DIMS_2D + DIMS_3D, ids="-".join)
    def test_output_has_template_dims_and_coords(self, dims: tuple[str, ...]) -> None:
        template = make_template(dims, level=LEVEL if "level" in dims else None)
        result = grid(random_observations(), template, events=(Event("speed", 20.0),))

        for name in ("n_obs", "n_speed_gt_20"):
            assert result[name].dims == dims
            for dim in dims:
                assert np.array_equal(result[dim].to_numpy(), template[dim].to_numpy())

    def test_variable_dtypes_and_scalar_unlocated(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        result = grid(random_observations(), template, events=(Event("speed", 20.0),))

        assert result["n_obs"].dtype == np.int32
        assert result["n_speed_gt_20"].dtype == np.int32
        assert result["n_unlocated"].dtype == np.int64
        assert result["n_unlocated"].dims == ()

    def test_event_variable_names_follow_column_and_threshold(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        events = (Event("speed", 20.0), Event("speed", 2.5))
        result = grid(random_observations(), template, events=events)

        assert set(result.data_vars) == {"n_obs", "n_speed_gt_20", "n_speed_gt_2.5", "n_unlocated"}


class TestCountsMatchBruteForce:
    @pytest.mark.parametrize("dims", DIMS_2D, ids="-".join)
    def test_2d_template_in_any_dim_order(self, dims: tuple[str, ...]) -> None:
        template = make_template(dims)
        obs = random_observations()
        result = grid(obs, template, events=(Event("speed", 20.0),))
        assert_matches_brute(result, obs, template, events=(Event("speed", 20.0),))

    @pytest.mark.parametrize("dims", DIMS_3D, ids="-".join)
    def test_3d_template_in_any_dim_order(self, dims: tuple[str, ...]) -> None:
        template = make_template(dims, level=LEVEL)
        obs = random_observations()
        events = (Event("speed", 20.0), Event("speed", 2.5))
        result = grid(obs, template, events=events)
        assert_matches_brute(result, obs, template, events=events)

    def test_total_located_plus_unlocated_equals_rows(self) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        obs = random_observations()
        result = grid(obs, template)

        assert int(result["n_obs"].sum()) + int(result["n_unlocated"]) == len(obs)


class TestNearestAndTies:
    @pytest.mark.parametrize(
        ("lat", "expected_lat"),
        [
            pytest.param(0.4, 0.0, id="below_midpoint_goes_to_lower"),
            pytest.param(0.6, 1.0, id="above_midpoint_goes_to_upper"),
            pytest.param(0.5, 1.0, id="exact_tie_goes_to_larger_value"),
        ],
    )
    def test_latitude_nearest_with_tie_to_larger(self, lat: float, expected_lat: float) -> None:
        template = make_template(("time", "latitude", "longitude"))
        cell = single_cell(grid(one_row(lat, 1.0), template))
        assert float(cell["latitude"]) == expected_lat

    @pytest.mark.parametrize(
        ("lon", "expected_lon"),
        [
            pytest.param(1.5, 2.0, id="exact_tie_goes_to_larger_value"),
            pytest.param(2.4, 2.0, id="nearest_upper_neighbour"),
        ],
    )
    def test_longitude_nearest_with_tie_to_larger(self, lon: float, expected_lon: float) -> None:
        template = make_template(("time", "latitude", "longitude"))
        cell = single_cell(grid(one_row(0.0, lon), template))
        assert float(cell["longitude"]) == expected_lon

    def test_descending_latitude_tie_goes_to_larger_value_not_lower_index(self) -> None:
        template = make_template(("time", "latitude", "longitude"), lat=LAT[::-1])
        cell = single_cell(grid(one_row(0.5, 1.0), template))
        assert float(cell["latitude"]) == 1.0

    @pytest.mark.parametrize(
        ("level", "expected_level"),
        [
            pytest.param(962.5, 1000.0, id="exact_tie_goes_to_larger_value"),
            pytest.param(940.0, 925.0, id="nearest_middle_level"),
        ],
    )
    def test_level_nearest_with_tie_to_larger(self, level: float, expected_level: float) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        cell = single_cell(grid(one_row(0.0, 1.0, level=level), template))
        assert float(cell["level"]) == expected_level

    def test_time_tie_goes_to_later_step(self) -> None:
        # 07:30 is exactly half a step between 06 and 09 UTC
        template = make_template(("time", "latitude", "longitude"))
        obs = one_row(0.0, 1.0, time=T0 + np.timedelta64(450, "m"))
        cell = single_cell(grid(obs, template, time_tolerance=np.timedelta64(2, "h")))
        assert cell["time"].to_numpy() == TIME[3]


class TestMissingCoordinatesAreUnlocated:
    @pytest.mark.parametrize(
        ("column", "value"),
        [
            pytest.param("latitude", np.nan, id="nan_latitude"),
            pytest.param("longitude", np.nan, id="nan_longitude"),
            pytest.param("datetime", pd.NaT, id="nat_time"),
        ],
    )
    def test_missing_value_is_dropped_and_counted(self, column: str, value: object) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([0.0, 1.0, 1.0], [1.0, 2.0, 2.0], [TIME[0], TIME[1], TIME[1]])
        obs.loc[0, column] = value  # type: ignore[call-overload]
        result = grid(obs, template)

        assert int(result["n_unlocated"]) == 1
        assert int(result["n_obs"].sum()) == 2

    def test_nan_level_is_dropped_and_counted(self) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        obs = make_obs([0.0, 0.0], [1.0, 1.0], [TIME[0], TIME[0]], level=[np.nan, 925.0])
        result = grid(obs, template)

        assert int(result["n_unlocated"]) == 1
        assert int(result["n_obs"].sum()) == 1


class TestOffGridDropped:
    @pytest.mark.parametrize(
        ("lat", "kept"),
        [
            pytest.param(2.4, True, id="within_half_cell_above"),
            pytest.param(2.6, False, id="beyond_half_cell_above"),
            pytest.param(-1.4, True, id="within_half_cell_below"),
            pytest.param(-1.6, False, id="beyond_half_cell_below"),
        ],
    )
    def test_latitude_beyond_outermost_by_more_than_half_a_cell_is_dropped(self, lat: float, kept: bool) -> None:
        template = make_template(("time", "latitude", "longitude"))
        result = grid(one_row(lat, 1.0), template)
        assert int(result["n_unlocated"]) == (0 if kept else 1)
        assert int(result["n_obs"].sum()) == (1 if kept else 0)

    @pytest.mark.parametrize(
        ("lon", "kept"),
        [
            pytest.param(3.4, True, id="within_half_cell"),
            pytest.param(3.6, False, id="beyond_half_cell"),
            pytest.param(359.5, False, id="wrapped_value_on_regional_grid"),
        ],
    )
    def test_regional_longitude_has_no_wrap_round_the_seam(self, lon: float, kept: bool) -> None:
        template = make_template(("time", "latitude", "longitude"))
        result = grid(one_row(0.0, lon), template)
        assert int(result["n_unlocated"]) == (0 if kept else 1)

    @pytest.mark.parametrize(
        ("level", "kept"),
        [
            pytest.param(1030.0, True, id="within_half_end_spacing"),
            pytest.param(1040.0, False, id="beyond_half_end_spacing"),
            pytest.param(820.0, True, id="within_half_end_spacing_below"),
            pytest.param(800.0, False, id="beyond_half_end_spacing_below"),
        ],
    )
    def test_level_beyond_outermost_by_more_than_half_end_spacing_is_dropped(self, level: float, kept: bool) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        result = grid(one_row(0.0, 1.0, level=level), template)
        assert int(result["n_unlocated"]) == (0 if kept else 1)

    def test_irregular_level_uses_asymmetric_end_spacings(self) -> None:
        # Levels [100, 200, 500] have lower spacing 100 (100-200) and upper spacing 300 (200-500).
        # Boundary below 100: half of lower spacing = 50, so drop below 50.
        # Boundary above 500: half of upper spacing = 150, so drop above 650.
        irreg = np.array([100.0, 200.0, 500.0])
        template = make_template(("time", "level", "latitude", "longitude"), level=irreg)
        assert int(grid(one_row(0.0, 1.0, level=55.0), template)["n_unlocated"]) == 0  # within 50 of 100
        assert int(grid(one_row(0.0, 1.0, level=45.0), template)["n_unlocated"]) == 1  # beyond 50 below 100
        assert int(grid(one_row(0.0, 1.0, level=640.0), template)["n_unlocated"]) == 0  # within 150 of 500
        assert int(grid(one_row(0.0, 1.0, level=660.0), template)["n_unlocated"]) == 1  # beyond 150 above 500

    def test_off_grid_observation_is_not_clamped_into_edge_cell(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        result = grid(one_row(10.0, 1.0), template)
        assert int(result["n_obs"].sum()) == 0


class TestTimeTolerance:
    def test_default_tolerance_is_the_median_step(self) -> None:
        # Hourly steps, so the default tolerance is 1 hour: the whole hour after the last step is kept
        hourly = T0 + np.arange(4) * np.timedelta64(1, "h")
        template = make_template(("time", "latitude", "longitude"), time=hourly)
        obs = one_row(0.0, 1.0, time=T0 + np.timedelta64(239, "m"))
        assert int(grid(obs, template).n_obs.sum()) == 1

        # A row inside the window keeps the observations overlapping the field, so only the late row is dropped
        both = make_obs([0.0, 0.0], [1.0, 1.0], [T0, T0 + np.timedelta64(250, "m")])
        with pytest.warns(UserWarning, match="outside the usable window"):
            assert int(grid(both, template).n_obs.sum()) == 1

    def test_observation_beyond_explicit_tolerance_is_unlocated(self) -> None:
        # 07:30 is 1.5 h from both 06 and 09; a 1 h tolerance cannot reach either
        template = make_template(("time", "latitude", "longitude"))
        obs = one_row(0.0, 1.0, time=T0 + np.timedelta64(450, "m"))
        result = grid(obs, template, time_tolerance=np.timedelta64(1, "h"))
        assert int(result["n_unlocated"]) == 1

    def test_observation_within_explicit_tolerance_is_located(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = one_row(0.0, 1.0, time=T0 + np.timedelta64(10, "h"))
        result = grid(obs, template, time_tolerance=np.timedelta64(2, "h"))
        assert int(result["n_unlocated"]) == 0
        assert int(result["n_obs"].sum()) == 1

    def test_single_time_step_without_tolerance_raises(self) -> None:
        template = make_template(("time", "latitude", "longitude"), time=TIME[:1])
        with pytest.raises(ValueError, match="time_tolerance"):
            grid(one_row(0.0, 1.0), template)

    def test_single_time_step_with_explicit_tolerance_is_accepted(self) -> None:
        template = make_template(("time", "latitude", "longitude"), time=TIME[:1])
        result = grid(one_row(0.0, 1.0), template, time_tolerance=np.timedelta64(1, "h"))
        assert int(result["n_obs"].sum()) == 1


class TestPeriodicLongitude:
    GLOBAL_LON = np.arange(-180.0, 180.0, 0.25)  # 1440 points on [-180, 180)

    def test_seam_observation_goes_to_minus_180_cell(self) -> None:
        template = make_template(("time", "latitude", "longitude"), lon=self.GLOBAL_LON)
        cell = single_cell(grid(one_row(0.0, 179.9), template))
        assert float(cell["longitude"]) == -180.0

    def test_seam_observation_below_minus_180_goes_to_minus_180_cell(self) -> None:
        template = make_template(("time", "latitude", "longitude"), lon=self.GLOBAL_LON)
        cell = single_cell(grid(one_row(0.0, -180.1), template))
        assert float(cell["longitude"]) == -180.0

    @pytest.mark.parametrize("lon", [270.0, -90.0], ids=["0_360_convention", "minus180_180_convention"])
    def test_both_longitude_conventions_locate_the_same_cell(self, lon: float) -> None:
        template = make_template(("time", "latitude", "longitude"), lon=self.GLOBAL_LON)
        cell = single_cell(grid(one_row(0.0, lon), template))
        assert float(cell["longitude"]) == -90.0

    def test_observation_in_0_360_convention_on_0_360_grid_wraps_past_zero(self) -> None:
        lon_0_360 = np.arange(0.0, 360.0, 0.25)
        template = make_template(("time", "latitude", "longitude"), lon=lon_0_360)
        cell = single_cell(grid(one_row(0.0, -0.2), template))
        assert float(cell["longitude"]) == 359.75

    def test_descending_global_longitude_gives_the_same_cell(self) -> None:
        template = make_template(("time", "latitude", "longitude"), lon=self.GLOBAL_LON[::-1])
        cell = single_cell(grid(one_row(0.0, 179.9), template))
        assert float(cell["longitude"]) == -180.0

    def test_random_mixed_convention_rows_match_brute_force(self) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), lon=self.GLOBAL_LON, level=LEVEL)
        rng = np.random.default_rng(42)
        n = 300
        obs = make_obs(
            rng.uniform(-1.4, 1.4, n),
            rng.uniform(-180.0, 360.0, n),
            T0 + rng.integers(0, 540, n).astype("timedelta64[m]"),
            level=rng.uniform(850.0, 1000.0, n),
        )
        result = grid(obs, template)
        assert_matches_brute(result, obs, template, periodic_lon=True)


class TestCountInvariants:
    @pytest.mark.parametrize("dims", DIMS_3D[:2], ids="-".join)
    def test_event_counts_never_exceed_n_obs(self, dims: tuple[str, ...]) -> None:
        template = make_template(dims, level=LEVEL)
        events = (Event("speed", 0.0), Event("speed", 20.0), Event("speed", 39.0))
        result = grid(random_observations(), template, events=events)

        for event in events:
            name = f"n_{event.column}_gt_{event.threshold:g}"
            assert np.all(result[name].to_numpy() <= result["n_obs"].to_numpy())

    def test_event_not_counted_for_unlocated_row(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([10.0], [1.0], [TIME[0]], speed=[50.0])
        result = grid(obs, template, events=(Event("speed", 20.0),))

        assert int(result["n_unlocated"]) == 1
        assert int(result["n_speed_gt_20"].sum()) == 0

    def test_event_is_strictly_greater_than_threshold(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([0.0, 0.0], [1.0, 1.0], [TIME[0], TIME[0]], speed=[20.0, 20.5])
        result = grid(obs, template, events=(Event("speed", 20.0),))
        assert int(result["n_speed_gt_20"].sum()) == 1

    def test_events_with_nan_value_are_not_counted(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([0.0], [1.0], [TIME[0]], speed=[np.nan])
        result = grid(obs, template, events=(Event("speed", 20.0),))
        assert int(result["n_obs"].sum()) == 1
        assert int(result["n_speed_gt_20"].sum()) == 0


class TestCoverageTrimming:
    def test_rows_outside_usable_window_are_trimmed_with_warning(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        # Coverage is 00 to 09 UTC, so with the default 1.5 h tolerance the usable window is -1.5 h to 10.5 h
        obs = make_obs([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [TIME[0], TIME[1], T0 + np.timedelta64(15, "h")])
        with pytest.warns(UserWarning, match="filters="):
            kept = int(grid(obs, template)["n_obs"].sum()) + int(grid(obs, template)["n_unlocated"])
        assert kept == 2

    def test_no_warning_when_nothing_is_trimmed(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([0.0], [1.0], [TIME[1]])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = grid(obs, template)
            assert int(result["n_obs"].sum()) == 1

    def test_observations_entirely_outside_template_time_raise(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        obs = make_obs([0.0], [1.0], [T0 + np.timedelta64(400, "D")])
        with pytest.raises(ValueError, match="overlap"):
            grid(obs, template).n_obs.compute()

    def test_timezone_aware_times_are_converted_to_utc(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        # 01:00 at UTC+01:00 is 00:00 UTC, the first template step
        local = pd.to_datetime(["2020-01-01 01:00"]).tz_localize("Etc/GMT-1")
        obs = make_obs([0.0], [1.0], [TIME[0]])
        obs["datetime"] = local
        cell = single_cell(grid(obs, template))
        assert cell["time"].to_numpy() == TIME[0]


class TestPartitionInvariance:
    @pytest.mark.parametrize("npartitions", [1, 4, 7])
    def test_result_independent_of_partition_count(self, npartitions: int) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        obs = random_observations()
        events = (Event("speed", 20.0),)
        reference = grid(obs, template, events=events, npartitions=1)
        result = grid(obs, template, events=events, npartitions=npartitions)
        assert result.identical(reference)

    def test_result_independent_of_row_order(self) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        obs = random_observations()
        shuffled = obs.sample(frac=1.0, random_state=42).reset_index(drop=True)
        events = (Event("speed", 20.0),)
        assert grid(shuffled, template, events=events, npartitions=4).identical(
            grid(obs, template, events=events, npartitions=1)
        )


class TestValidation:
    def test_missing_column_raises_value_error(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        observations = dd.from_pandas(make_obs([0.0], [1.0], [TIME[0]]).drop(columns=["latitude"]), npartitions=1)
        with pytest.raises(ValueError, match="latitude"):
            grid_observations(observations, template)

    def test_level_column_required_for_3d_template(self) -> None:
        template = make_template(("time", "level", "latitude", "longitude"), level=LEVEL)
        observations = dd.from_pandas(make_obs([0.0], [1.0], [TIME[0]], level=[925.0]), npartitions=1)
        with pytest.raises(ValueError, match="level"):
            grid_observations(observations, template)

    def test_level_column_refused_for_2d_template(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        observations = dd.from_pandas(make_obs([0.0], [1.0], [TIME[0]], level=[925.0]), npartitions=1)
        with pytest.raises(ValueError, match="level"):
            grid_observations(observations, template, level_column="level")

    @pytest.mark.parametrize(
        "bad_event",
        [pytest.param("speed > 20", id="string"), pytest.param((("speed", 20.0)), id="tuple")],
    )
    def test_event_without_protocol_attributes_raises_type_error(self, bad_event: object) -> None:
        template = make_template(("time", "latitude", "longitude"))
        observations = dd.from_pandas(make_obs([0.0], [1.0], [TIME[0]]), npartitions=1)
        with pytest.raises(TypeError):
            grid_observations(observations, template, events=(bad_event,))  # type: ignore[arg-type]


class TestGraph:
    @staticmethod
    def _refuse_to_compute(*args: object, **kwargs: object) -> None:
        raise AssertionError("building the graph must not compute anything")

    @staticmethod
    def _global_template(n_time: int, n_lat: int, n_lon: int, chunks: tuple[int, ...]) -> xr.DataArray:
        time = T0 + np.arange(n_time) * np.timedelta64(1, "h")
        return make_template(
            ("time", "latitude", "longitude"),
            time=time,
            lat=np.linspace(-90.0, 90.0, n_lat),
            lon=np.linspace(0.0, 360.0, n_lon, endpoint=False),
            chunks=chunks,
        )

    def test_building_graph_computes_nothing(self) -> None:
        template = self._global_template(4, 5, 8, chunks=(1, 5, 8))
        observations = dd.from_pandas(random_observations(), npartitions=4)
        with dask.config.set(scheduler=self._refuse_to_compute):
            grid_observations(
                observations,
                template,
                events=(Event("speed", 20.0),),
                level_column=None,
            )

    def test_computing_outputs_together_runs_each_task_once_and_is_cheaper(self) -> None:
        template = make_template(("time", "latitude", "longitude"))
        result = grid(
            random_observations().drop(columns=["level"]), template, events=(Event("speed", 20.0),), npartitions=4
        )

        with _TaskCounter() as together:
            dask.compute(result["n_obs"], result["n_speed_gt_20"], result["n_unlocated"])  # type: ignore[attr-defined]

        with _TaskCounter() as separately:
            for name in ("n_obs", "n_speed_gt_20", "n_unlocated"):
                result[name].compute()

        assert len(together.keys) == len(set(together.keys))
        assert len(together.keys) < len(separately.keys)

    def test_per_task_pickled_size_is_bounded_independently_of_grid_size(self) -> None:
        obs = random_observations().drop(columns=["level"])
        small = grid(obs, self._global_template(4, 5, 8, chunks=(2, 5, 8)), npartitions=4)
        large = grid(obs, self._global_template(24, 181, 360, chunks=(1, 181, 360)), npartitions=4)

        def largest_task(result: xr.Dataset) -> int:
            sizes = [
                len(pickle.dumps(value))
                for value in dict(result.__dask_graph__()).values()  # type: ignore[arg-type]
                if not isinstance(value, np.ndarray)  # coordinate inputs are excluded, see the test below
            ]
            return max(sizes)

        assert largest_task(large) <= largest_task(small) + 1024

    def test_coordinate_inputs_appear_once_in_graph(self) -> None:
        template = self._global_template(4, 5, 8, chunks=(2, 5, 8))
        result = grid(random_observations().drop(columns=["level"]), template, npartitions=4)
        arrays = [value for value in dict(result.__dask_graph__()).values() if isinstance(value, np.ndarray)]  # type: ignore[arg-type]
        assert len({id(array) for array in arrays}) == len(arrays)


class _TaskCounter(Callback):
    """Records the key of every task that a compute executes."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: list[object] = []

    def _pretask(self, key: object, dask_graph: object, state: object) -> None:
        self.keys.append(key)


class TestStructure:
    FORBIDDEN_PREFIXES = (
        "rojak.core.data",
        "rojak.atmosphere",
        "rojak.turbulence",
        "rojak.orchestrator",
        "rojak.cli",
        "rojak.plot",
        "rojak.datalib",
    )

    @staticmethod
    def _imported_modules(path: Path) -> list[str]:
        modules: list[str] = []
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
                modules.append(node.module)
        return modules

    @pytest.mark.parametrize("source", [GRIDDING_SOURCE, COVERAGE_SOURCE], ids=["gridding", "_coverage"])
    def test_module_imports_no_higher_layer(self, source: Path) -> None:
        for module in self._imported_modules(source):
            for forbidden in self.FORBIDDEN_PREFIXES:
                assert module != forbidden, f"{source.name} imports {module}"
                assert not module.startswith(forbidden + "."), f"{source.name} imports {module}"

    def test_importing_gridding_does_not_load_orchestrator(self) -> None:
        code = "import sys; import rojak.core.gridding; print('rojak.orchestrator' in sys.modules)"
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == "False"
