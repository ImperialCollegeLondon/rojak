"""Gridded verification counts, checked against a brute-force loop over the observations.

``AmdarDataHarmoniser.has_observation`` and ``grid_has_positive_turbulence_observation`` become thin wrappers over
``rojak.core.gridding.grid_observations`` (phase 2 of the gridded observation composites plan). The expected values
here come from a Python loop that locates each observation by brute force and counts with ``np.add.at``, so they do
not depend on the implementation under test.

Behaviour changes from the locating these methods used before, each pinned by a class below:

- "any" semantics: a cell is positive when any observation in it meets the condition. Before, whichever observation was
  written last into the cell decided.
- Ties go to the larger coordinate value, for time, latitude, longitude and level. Before, time, latitude and longitude
  were rounded half to even, and levels broke ties towards the lower value.
- Observations off the grid are dropped. Before, out-of-range latitude, longitude and time raised an error, and
  out-of-range levels were clamped into the end level.
"""

from typing import TYPE_CHECKING

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from dask.callbacks import Callback

from rojak.core.data import AmdarTurbulenceData
from rojak.orchestrator.configuration import DiagnosticValidationCondition
from rojak.turbulence.verification import AmdarDataHarmoniser
from rojak.utilities.types import Limits

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from pytest_mock import MockerFixture


DIMS = ("latitude", "longitude", "time", "pressure_level")
LATITUDES = np.linspace(-60.0, 60.0, 5)
LONGITUDES = np.arange(-180.0, 180.0, 36.0)
TIMES = np.arange("2018-08-01T00", "2018-08-02T00", 6, dtype="datetime64[h]").astype("datetime64[ns]")
LEVELS = np.array([200.0, 250.0, 300.0])
SHAPE = (LATITUDES.size, LONGITUDES.size, TIMES.size, LEVELS.size)
HOUR_NS = 3_600_000_000_000
# Half the 6 hour spacing of the time steps
TIME_TOLERANCE_NS = 3 * HOUR_NS
TIME_WINDOW = Limits(np.datetime64("2018-08-01T00"), np.datetime64("2018-08-01T18"))
CONDITIONS = [
    DiagnosticValidationCondition(observed_turbulence_column_name="maxEDR", value_greater_than=0.05),
    DiagnosticValidationCondition(observed_turbulence_column_name="medEDR", value_greater_than=0.2),
]


def _grid_prototype() -> xr.DataArray:
    coords = {"latitude": LATITUDES, "longitude": LONGITUDES, "time": TIMES, "pressure_level": LEVELS}
    return xr.DataArray(da.zeros(SHAPE, chunks=(2, 5, 2, 3)), dims=DIMS, coords=coords)


def _random_frame(n_rows: int) -> pd.DataFrame:
    """Observations across the grid and beyond it, so that many cells collect several observations."""
    rng = np.random.default_rng(42)
    offsets = rng.integers(-5 * HOUR_NS, 23 * HOUR_NS, size=n_rows)
    return pd.DataFrame(
        {
            "datetime": np.datetime64("2018-08-01T00:00:00", "ns") + offsets.astype("timedelta64[ns]"),
            "latitude": rng.uniform(-80.0, 80.0, size=n_rows),
            "longitude": rng.uniform(-180.0, 180.0, size=n_rows),
            "level": rng.uniform(160.0, 340.0, size=n_rows),
            "maxEDR": rng.lognormal(-3.0, 1.0, size=n_rows),
            "medEDR": rng.lognormal(-3.0, 1.0, size=n_rows),
        }
    )


def _rows(
    datetimes: list[str],
    latitudes: list[float],
    longitudes: list[float],
    levels: list[float],
    max_edr: list[float],
) -> pd.DataFrame:
    """Hand-written observations. medEDR is zero throughout, so only maxEDR decides the events."""
    return pd.DataFrame(
        {
            "datetime": pd.to_datetime(datetimes),
            "latitude": latitudes,
            "longitude": longitudes,
            "level": levels,
            "maxEDR": max_edr,
            "medEDR": [0.0] * len(datetimes),
        }
    )


def _harmoniser(mocker: "MockerFixture", frame: pd.DataFrame, npartitions: int = 1) -> AmdarDataHarmoniser:
    amdar_data = mocker.Mock(spec=AmdarTurbulenceData)
    amdar_data.clip_to_time_window.return_value = dd.from_pandas(frame, npartitions=npartitions)
    return AmdarDataHarmoniser(amdar_data, _grid_prototype(), TIME_WINDOW)


def _nearest_index(coordinate: "NDArray", value: float, period: float | None = None) -> int:
    """Index of the coordinate nearest to the value, with a tie going to the larger coordinate value.

    With a period, distances wrap round it, so a longitude across the seam is as close as one a step away.
    """
    difference = np.abs(coordinate - value)
    if period is not None:
        difference = np.abs((coordinate - value + period / 2) % period - period / 2)
    best = difference.min()
    tied = [index for index in range(coordinate.size) if difference[index] == best]
    return max(tied, key=lambda index: coordinate[index])


def _within_half_cell_of_ends(coordinate: "NDArray", value: float) -> bool:
    lower = coordinate[0] - (coordinate[1] - coordinate[0]) / 2
    upper = coordinate[-1] + (coordinate[-1] - coordinate[-2]) / 2
    return bool(lower <= value <= upper)


def _reference(
    frame: pd.DataFrame, conditions: list[DiagnosticValidationCondition]
) -> tuple["NDArray", dict[str, "NDArray"]]:
    """Observation count per cell, and event count per cell for each condition, from a loop over the rows.

    Cells are in the grid prototype's dimension order (latitude, longitude, time, pressure level).
    """
    datetimes = frame["datetime"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    times_ns = TIMES.astype(np.int64)
    latitudes = frame["latitude"].to_numpy(dtype=float)
    longitudes = frame["longitude"].to_numpy(dtype=float)
    levels = frame["level"].to_numpy(dtype=float)

    located: list[int] = []
    cells: list[tuple[int, int, int, int]] = []
    for row in range(len(frame)):
        time_index = _nearest_index(times_ns, int(datetimes[row]))
        if abs(int(times_ns[time_index]) - int(datetimes[row])) > TIME_TOLERANCE_NS:
            continue
        if not _within_half_cell_of_ends(LATITUDES, latitudes[row]):
            continue
        if not _within_half_cell_of_ends(LEVELS, levels[row]):
            continue
        located.append(row)
        cells.append(
            (
                _nearest_index(LATITUDES, latitudes[row]),
                _nearest_index(LONGITUDES, longitudes[row], period=360.0),
                time_index,
                _nearest_index(LEVELS, levels[row]),
            )
        )

    rows = np.asarray(located, dtype=np.intp)
    index = tuple(np.asarray(cells, dtype=np.intp).reshape(-1, 4).T)
    counts = np.zeros(SHAPE, dtype=np.int64)
    np.add.at(counts, index, 1)

    events: dict[str, NDArray] = {}
    for condition in conditions:
        column = condition.observed_turbulence_column_name
        flags = (frame[column].to_numpy(dtype=float)[rows] > condition.value_greater_than).astype(np.int64)
        events[column] = np.zeros(SHAPE, dtype=np.int64)
        np.add.at(events[column], index, flags)
    return counts, events


class TestReferenceExercisesAnySemantics:
    def test_random_data_has_cells_where_only_some_observations_are_events(self) -> None:
        # Guard on the test data itself: the brute-force comparisons below only tell "any" from "last written"
        # if some multi-observation cell has both event and non-event observations.
        counts, events = _reference(_random_frame(1000), CONDITIONS)
        for column, event_count in events.items():
            mixed = (event_count > 0) & (event_count < counts)
            assert mixed.any(), f"No cell mixes events and non-events for {column}"


@pytest.mark.parametrize("npartitions", [1, 10, 40])
class TestGriddedCountsMatchBruteForce:
    def test_has_observation_is_true_where_any_observation_is_in_cell(
        self, mocker: "MockerFixture", npartitions: int
    ) -> None:
        frame = _random_frame(1000)
        counts, _ = _reference(frame, CONDITIONS)
        harmoniser = _harmoniser(mocker, frame, npartitions)

        np.testing.assert_array_equal(np.asarray(harmoniser.has_observation()), counts > 0)

    def test_positive_turbulence_is_true_where_any_observation_meets_condition(
        self, mocker: "MockerFixture", npartitions: int
    ) -> None:
        frame = _random_frame(1000)
        _, events = _reference(frame, CONDITIONS)
        harmoniser = _harmoniser(mocker, frame, npartitions)

        computed = harmoniser.grid_has_positive_turbulence_observation(CONDITIONS)
        for column, event_count in events.items():
            np.testing.assert_array_equal(np.asarray(computed[column]), event_count > 0)


class TestAnySemantics:
    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param([False, False], id="none-events"),
            pytest.param([True, False], id="event-then-non-event"),
            pytest.param([False, True], id="non-event-then-event"),
            pytest.param([True, True, False], id="two-events-then-non-event"),
            pytest.param([True, False, True, False], id="alternating-ending-non-event"),
        ],
    )
    def test_cell_is_positive_when_any_observation_in_it_is_an_event(
        self, mocker: "MockerFixture", flags: list[bool]
    ) -> None:
        # Every observation is at the same grid point: latitude 0 (index 2), longitude 0 (index 5), 06:00 (index 1),
        # level 250 (index 1)
        count = len(flags)
        frame = _rows(
            ["2018-08-01T06:00"] * count,
            [0.0] * count,
            [0.0] * count,
            [250.0] * count,
            [0.5 if flag else 0.01 for flag in flags],
        )
        harmoniser = _harmoniser(mocker, frame)

        expected_positive = np.zeros(SHAPE, dtype=bool)
        expected_positive[2, 5, 1, 1] = any(flags)
        computed = harmoniser.grid_has_positive_turbulence_observation(CONDITIONS)
        np.testing.assert_array_equal(np.asarray(computed["maxEDR"]), expected_positive)

        expected_observed = np.zeros(SHAPE, dtype=bool)
        expected_observed[2, 5, 1, 1] = True
        np.testing.assert_array_equal(np.asarray(harmoniser.has_observation()), expected_observed)


class TestOrderAndPartitioningDoNotChangeResults:
    @pytest.mark.parametrize("npartitions", [1, 10, 40])
    def test_shuffled_rows_give_identical_results(self, mocker: "MockerFixture", npartitions: int) -> None:
        frame = _random_frame(1000)
        order = np.random.default_rng(42).permutation(len(frame))
        shuffled = frame.iloc[order].reset_index(drop=True)
        counts, events = _reference(frame, CONDITIONS)

        in_order = _harmoniser(mocker, frame, npartitions)
        out_of_order = _harmoniser(mocker, shuffled, npartitions)

        shuffled_observed = np.asarray(out_of_order.has_observation())
        np.testing.assert_array_equal(shuffled_observed, np.asarray(in_order.has_observation()))
        np.testing.assert_array_equal(shuffled_observed, counts > 0)
        computed_in_order = in_order.grid_has_positive_turbulence_observation(CONDITIONS)
        computed_shuffled = out_of_order.grid_has_positive_turbulence_observation(CONDITIONS)
        for column, event_count in events.items():
            shuffled_positive = np.asarray(computed_shuffled[column])
            np.testing.assert_array_equal(shuffled_positive, np.asarray(computed_in_order[column]))
            np.testing.assert_array_equal(shuffled_positive, event_count > 0)


class TestTiesGoToTheLargerCoordinate:
    # Each case is one observation, placed exactly halfway between two coordinate values in one dimension, with the
    # others on grid points. The expected index is hand-computed. Before, these rounded half to even (time, latitude,
    # longitude) or broke ties towards the lower level, so each case lands one cell away from the new answer.
    @pytest.mark.parametrize(
        ("datetime", "latitude", "longitude", "level", "expected_index"),
        [
            pytest.param("2018-08-01T03:00", 0.0, 0.0, 250.0, (2, 5, 1, 1), id="time-between-00-and-06"),
            pytest.param("2018-08-01T06:00", 15.0, 0.0, 250.0, (3, 5, 1, 1), id="latitude-between-00-and-30"),
            pytest.param(
                "2018-08-01T06:00", 0.0, -162.0, 250.0, (2, 1, 1, 1), id="longitude-between-neg180-and-neg144"
            ),
            pytest.param("2018-08-01T06:00", 0.0, 0.0, 225.0, (2, 5, 1, 1), id="level-between-200-and-250"),
        ],
    )
    def test_halfway_observation_goes_to_larger_coordinate(
        self,
        mocker: "MockerFixture",
        datetime: str,
        latitude: float,
        longitude: float,
        level: float,
        expected_index: tuple[int, int, int, int],
    ) -> None:
        frame = _rows([datetime], [latitude], [longitude], [level], [0.5])
        observed = np.asarray(_harmoniser(mocker, frame).has_observation())

        assert np.argwhere(observed).tolist() == [list(expected_index)]


class TestOffGridObservationsAreDropped:
    # Each case is one observation off the grid, alongside one on-grid observation at (lat 2, lon 5, time 1, level 1).
    # The off-grid observation is an event, so it must not be counted as one either.
    @pytest.mark.parametrize(
        ("datetime", "latitude", "longitude", "level"),
        [
            pytest.param("2018-08-01T06:00", 80.0, 0.0, 250.0, id="latitude-beyond-north-edge"),
            pytest.param("2018-08-01T06:00", -85.0, 0.0, 250.0, id="latitude-beyond-south-edge"),
            pytest.param("2018-08-01T06:00", 0.0, 0.0, 100.0, id="level-below-lowest"),
            pytest.param("2018-08-01T06:00", 0.0, 0.0, 400.0, id="level-above-highest"),
            pytest.param("2018-08-02T00:00", 0.0, 0.0, 250.0, id="time-after-last-step"),
            pytest.param("2018-07-31T19:00", 0.0, 0.0, 250.0, id="time-before-first-step"),
        ],
    )
    def test_off_grid_observation_is_not_counted_and_does_not_raise(
        self,
        mocker: "MockerFixture",
        datetime: str,
        latitude: float,
        longitude: float,
        level: float,
    ) -> None:
        frame = _rows(
            ["2018-08-01T06:00", datetime],
            [0.0, latitude],
            [0.0, longitude],
            [250.0, level],
            [0.01, 0.5],
        )
        harmoniser = _harmoniser(mocker, frame)

        observed = np.asarray(harmoniser.has_observation())
        assert np.argwhere(observed).tolist() == [[2, 5, 1, 1]]
        assert observed.sum() == 1

        computed = harmoniser.grid_has_positive_turbulence_observation(CONDITIONS)
        assert not np.asarray(computed["maxEDR"]).any()


class TestResultsOnTheGridPrototype:
    def test_has_observation_is_named_boolean_array_on_prototype_coords(self, mocker: "MockerFixture") -> None:
        harmoniser = _harmoniser(mocker, _random_frame(200))

        result = harmoniser.has_observation()

        assert isinstance(result, xr.DataArray)
        assert result.name == "number_of_observations"
        assert result.dims == DIMS
        assert result.dtype == bool
        prototype = _grid_prototype()
        for dim in DIMS:
            np.testing.assert_array_equal(np.asarray(result[dim]), np.asarray(prototype[dim]))

    def test_grid_has_positive_has_one_boolean_variable_per_condition_on_prototype_dims(
        self, mocker: "MockerFixture"
    ) -> None:
        harmoniser = _harmoniser(mocker, _random_frame(200))

        result = harmoniser.grid_has_positive_turbulence_observation(CONDITIONS)

        assert isinstance(result, xr.Dataset)
        assert set(result.data_vars) == {"maxEDR", "medEDR"}
        for column in result.data_vars:
            assert result[column].dims == DIMS
            assert result[column].dtype == bool


class TestBuildingTheResultComputesNothing:
    def test_has_observation_triggers_no_compute(self, mocker: "MockerFixture") -> None:
        harmoniser = _harmoniser(mocker, _random_frame(200))
        started: list[int] = []

        def record_start(dsk: dict) -> None:
            started.append(len(dsk))

        with Callback(start=record_start):
            harmoniser.has_observation()

        assert started == []

    def test_grid_has_positive_triggers_no_compute(self, mocker: "MockerFixture") -> None:
        harmoniser = _harmoniser(mocker, _random_frame(200))
        started: list[int] = []

        def record_start(dsk: dict) -> None:
            started.append(len(dsk))

        with Callback(start=record_start):
            harmoniser.grid_has_positive_turbulence_observation(CONDITIONS)

        assert started == []
