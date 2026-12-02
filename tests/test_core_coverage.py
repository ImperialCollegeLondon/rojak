# Expected times, bounds and counts are literal values in these tests, so the magic-value rule does not apply.
# ruff: noqa: PLR2004
import warnings

import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest

from rojak.core._coverage import (
    _median_time_step,
    as_naive_utc_datetime64,
    check_analysis_period,
    check_observation_period,
    refuse_if_no_time_tolerance,
    trim_observations,
    usable_window,
)
from rojak.utilities.types import Limits

T0 = np.datetime64("2020-01-01T00")
HOUR = np.timedelta64(1, "h")
# Field coverage 00 to 09 UTC in three-hourly steps
COVERAGE = T0 + np.arange(4) * np.timedelta64(3, "h")


def hours(n: float) -> np.timedelta64:
    return np.timedelta64(round(n * 60), "m")


class TestMedianTimeStep:
    @pytest.mark.parametrize(
        ("offsets_in_hours", "expected_hours"),
        [
            pytest.param([0, 3, 6, 9], 3.0, id="regular_three_hourly"),
            pytest.param([0, 1, 2, 7], 1.0, id="odd_number_of_steps_takes_middle"),
            pytest.param([0, 1, 4, 9, 18], 4.0, id="even_number_of_steps_averages_middle_two"),
            pytest.param([0, 1, 2, 3, 103], 1.0, id="one_long_gap_does_not_set_the_step"),
            pytest.param([18, 0, 9, 1, 4], 4.0, id="unsorted_input"),
        ],
    )
    def test_median_of_steps(self, offsets_in_hours: list[int], expected_hours: float) -> None:
        times = T0 + np.array(offsets_in_hours) * HOUR
        assert _median_time_step(times) == hours(expected_hours)

    @pytest.mark.parametrize("times", [pytest.param(COVERAGE[:1], id="single_step")])
    def test_none_for_fewer_than_two_times(self, times: np.ndarray) -> None:
        assert _median_time_step(times) is None


class TestAsNaiveUtcDatetime64:
    def test_naive_times_are_taken_as_utc(self) -> None:
        series = pd.Series(pd.to_datetime(["2020-01-01 06:00"]))
        result = as_naive_utc_datetime64(series)
        assert result.dtype == np.dtype("datetime64[ns]")
        assert result[0] == np.datetime64("2020-01-01T06:00")

    def test_timezone_aware_times_are_converted_to_utc(self) -> None:
        # 01:00 in British Summer Time (UTC+1) is 00:00 UTC
        series = pd.Series(pd.to_datetime(["2020-07-01 01:00"]).tz_localize("Europe/London"))
        result = as_naive_utc_datetime64(series)
        assert result[0] == np.datetime64("2020-07-01T00:00")

    def test_missing_times_stay_missing(self) -> None:
        series = pd.Series(pd.to_datetime(["2020-01-01 06:00", "NaT"]).tz_localize("UTC"))
        result = as_naive_utc_datetime64(series)
        assert np.isnat(result[1])


class TestUsableWindow:
    @pytest.mark.parametrize(
        ("analysis_period", "expected_lower_hours", "expected_upper_hours"),
        [
            pytest.param(None, -1.5, 10.5, id="whole_coverage_widened_by_tolerance"),
            pytest.param(Limits(T0 + 3 * HOUR, T0 + 6 * HOUR), 1.5, 7.5, id="period_inside_coverage"),
            pytest.param(Limits(T0 - 10 * HOUR, T0 + 20 * HOUR), -1.5, 10.5, id="period_clipped_to_coverage"),
        ],
    )
    def test_window_is_coverage_restricted_then_widened(
        self,
        analysis_period: Limits[np.datetime64] | None,
        expected_lower_hours: float,
        expected_upper_hours: float,
    ) -> None:
        window = usable_window(COVERAGE, analysis_period=analysis_period, time_tolerance=hours(1.5))
        assert window.lower == T0 + hours(expected_lower_hours)
        assert window.upper == T0 + hours(expected_upper_hours)


class TestCheckAnalysisPeriod:
    @pytest.mark.parametrize(
        ("lower_hours", "upper_hours"),
        [
            pytest.param(-3.0, 12.0, id="one_step_beyond_both_ends"),
            pytest.param(0.0, 9.0, id="exactly_coverage"),
        ],
    )
    def test_accepts_period_within_one_step_of_coverage(self, lower_hours: float, upper_hours: float) -> None:
        check_analysis_period(
            analysis_period=Limits(T0 + hours(lower_hours), T0 + hours(upper_hours)),
            time_coord=COVERAGE,
            time_step=np.timedelta64(3, "h"),
        )

    @pytest.mark.parametrize(
        ("lower_hours", "upper_hours"),
        [
            pytest.param(-4.0, 9.0, id="starts_more_than_one_step_before"),
            pytest.param(0.0, 13.0, id="ends_more_than_one_step_after"),
        ],
    )
    def test_refuses_period_more_than_one_step_beyond_coverage(self, lower_hours: float, upper_hours: float) -> None:
        with pytest.raises(ValueError, match="time step"):
            check_analysis_period(
                analysis_period=Limits(T0 + hours(lower_hours), T0 + hours(upper_hours)),
                time_coord=COVERAGE,
                time_step=np.timedelta64(3, "h"),
            )

    def test_skipped_for_single_time_step(self) -> None:
        check_analysis_period(
            analysis_period=Limits(T0 - 100 * HOUR, T0 + 100 * HOUR),
            time_coord=COVERAGE[:1],
            time_step=None,
        )


class TestCheckObservationPeriod:
    @pytest.mark.parametrize(
        ("lower_hours", "upper_hours"),
        [
            pytest.param(-5.0, -1.0, id="ends_before_coverage_starts"),
            pytest.param(10.0, 20.0, id="starts_after_coverage_ends"),
        ],
    )
    def test_refuses_observations_with_no_overlap(self, lower_hours: float, upper_hours: float) -> None:
        with pytest.raises(ValueError, match="overlap"):
            check_observation_period(
                observation_period=Limits(T0 + hours(lower_hours), T0 + hours(upper_hours)),
                time_coord=COVERAGE,
            )

    @pytest.mark.parametrize(
        ("lower_hours", "upper_hours"),
        [
            pytest.param(-5.0, 0.0, id="touches_coverage_start"),
            pytest.param(4.0, 20.0, id="overlaps_coverage_end"),
        ],
    )
    def test_accepts_observations_that_overlap(self, lower_hours: float, upper_hours: float) -> None:
        check_observation_period(
            observation_period=Limits(T0 + hours(lower_hours), T0 + hours(upper_hours)),
            time_coord=COVERAGE,
        )


class TestRefuseIfNoTimeTolerance:
    def test_single_step_without_tolerance_is_refused(self) -> None:
        with pytest.raises(ValueError, match="time_tolerance"):
            refuse_if_no_time_tolerance(time_coord=COVERAGE[:1], time_tolerance=None)

    def test_single_step_with_tolerance_is_accepted(self) -> None:
        refuse_if_no_time_tolerance(time_coord=COVERAGE[:1], time_tolerance=HOUR)

    def test_several_steps_without_tolerance_is_accepted(self) -> None:
        refuse_if_no_time_tolerance(time_coord=COVERAGE, time_tolerance=None)


class TestTrimObservations:
    WINDOW = Limits(T0 - hours(1.0), T0 + hours(10.0))

    @staticmethod
    def _observations(offsets_in_hours: list[float]) -> pd.DataFrame:
        times = T0 + np.array([hours(h) for h in offsets_in_hours])
        return pd.DataFrame({"datetime": pd.to_datetime(times), "value": np.arange(len(times))})

    def test_drops_rows_outside_window_and_keeps_bounds_inclusive(self) -> None:
        obs = self._observations([-2.0, -1.0, 0.0, 10.0, 12.0])
        trimmed = trim_observations(
            observations=dd.from_pandas(obs, npartitions=2),
            usable=self.WINDOW,
            time_column="datetime",
        )
        with pytest.warns(UserWarning, match="filters="):
            kept = trimmed.compute()
        assert list(kept["value"]) == [1, 2, 3]

    def test_rows_with_missing_time_are_kept(self) -> None:
        obs = self._observations([0.0])
        obs.loc[1] = [pd.NaT, 7]
        trimmed = trim_observations(
            observations=dd.from_pandas(obs, npartitions=1),
            usable=self.WINDOW,
            time_column="datetime",
        )
        assert sorted(trimmed.compute()["value"]) == [0, 7]

    def test_no_warning_when_nothing_is_dropped(self) -> None:
        obs = self._observations([0.0, 3.0])
        trimmed = trim_observations(
            observations=dd.from_pandas(obs, npartitions=1),
            usable=self.WINDOW,
            time_column="datetime",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(trimmed.compute()) == 2

    def test_building_does_not_read_or_warn(self) -> None:
        obs = self._observations([-2.0, 0.0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trimmed = trim_observations(
                observations=dd.from_pandas(obs, npartitions=2),
                usable=self.WINDOW,
                time_column="datetime",
            )
        assert isinstance(trimmed, dd.DataFrame)
        assert not [w for w in caught if issubclass(w.category, UserWarning)]

    def test_timezone_aware_times_are_compared_in_utc(self) -> None:
        # 11:30 at UTC+01:00 is 10:30 UTC, outside the window that ends at 10:00 UTC
        obs = pd.DataFrame({"datetime": pd.to_datetime(["2020-01-01 11:30"]).tz_localize("Etc/GMT-1"), "value": [0]})
        trimmed = trim_observations(
            observations=dd.from_pandas(obs, npartitions=1),
            usable=self.WINDOW,
            time_column="datetime",
        )
        with pytest.warns(UserWarning, match="filters="):
            assert len(trimmed.compute()) == 0
