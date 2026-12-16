#  Copyright (c) 2025-present Hui Ling Wong
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
"""Checks of how the time span of observations and of an analysis period relate to a field's time coverage.

A field's time coverage is the span of its time coordinate. The usable window widens it by a time tolerance either
side, and optionally narrows it to an analysis period. Observations outside the usable window cannot be matched to any
time step, so they are trimmed (with a warning) rather than counted as unlocated.

Only :func:`trim_observations` touches a dask collection, and it does so lazily: the rows it drops, and the warning
about them, are only known once the observations are computed.
"""

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from rojak.utilities.types import Limits

if TYPE_CHECKING:
    import dask.dataframe as dd


def _median_time_step(time_coord: np.ndarray) -> np.timedelta64 | None:
    """Median spacing of a time coordinate, or ``None`` if it has fewer than two steps.

    The median rather than the mean, so that one long gap in an otherwise regular coordinate does not set the step.
    """
    if time_coord.size < 2:  # noqa: PLR2004
        return None
    # The middle step, or the mean of the two middle steps, worked out on the timedeltas so that the unit is kept
    steps = np.sort(np.diff(np.sort(time_coord)))
    middle = steps.size // 2
    if steps.size % 2:
        return steps[middle]
    return steps[middle - 1] + (steps[middle] - steps[middle - 1]) / 2


def as_naive_utc_datetime64(times: pd.Series) -> np.ndarray:
    """Times as naive ``datetime64[ns]`` in UTC, whether or not the series is time zone aware.

    Naive times are taken to already be in UTC, as the time coordinates of fields are.

    Args:
        times: Series of datetimes, which may be time zone aware and may contain missing values

    Returns:
        Array of ``datetime64[ns]``, with missing values as ``NaT``
    """
    if isinstance(times.dtype, pd.DatetimeTZDtype):
        times = times.dt.tz_convert("UTC").dt.tz_localize(None)
    return times.to_numpy(dtype="datetime64[ns]")


def usable_window(
    time_coord: np.ndarray,
    *,
    analysis_period: Limits[np.datetime64] | None,
    time_tolerance: np.timedelta64,
) -> Limits[np.datetime64]:
    """Span of times that can be matched to a time step, i.e. the field's coverage widened by the tolerance.

    Args:
        time_coord: Time coordinate of the field
        analysis_period: Period to restrict the window to, or ``None`` to use the whole time coverage. It is
            intersected with the time coverage before widening
        time_tolerance: How far either side of the (restricted) coverage a time can be and still be matched

    Returns:
        Inclusive bounds of the usable window
    """
    start = time_coord.min()
    end = time_coord.max()
    if analysis_period is not None:
        start = max(start, analysis_period.lower)
        end = min(end, analysis_period.upper)
    return Limits(start - time_tolerance, end + time_tolerance)


def check_analysis_period(  # used by ResamplingDesign (phase 4+)
    *,
    analysis_period: Limits[np.datetime64],
    time_coord: np.ndarray,
    time_step: np.timedelta64 | None,
) -> None:
    """Refuse an analysis period that extends more than one time step beyond the field's time coverage.

    Args:
        analysis_period: Period the analysis is restricted to
        time_coord: Time coordinate of the field
        time_step: Time step of the field, or ``None`` if it has a single step, in which case there is nothing to
            compare against and the check is skipped

    Raises:
        ValueError: If the analysis period starts more than one time step before the coverage or ends more than one
            time step after it
    """
    if time_step is None:
        return
    start = time_coord.min()
    end = time_coord.max()
    if analysis_period.lower < start - time_step or analysis_period.upper > end + time_step:
        raise ValueError(
            f"The analysis period {analysis_period.lower} to {analysis_period.upper} extends more than one time step "
            f"({time_step}) beyond the field's time coverage {start} to {end}. Restrict the analysis period to the "
            "field's time coverage or load the field over the whole analysis period"
        )


def check_observation_period(*, observation_period: Limits[np.datetime64], time_coord: np.ndarray) -> None:
    """Refuse observations whose time span does not overlap the field's time coverage at all.

    Args:
        observation_period: Earliest and latest observation time
        time_coord: Time coordinate of the field

    Raises:
        ValueError: If the observations end before the coverage starts or start after it ends
    """
    start = time_coord.min()
    end = time_coord.max()
    if observation_period.upper < start or observation_period.lower > end:
        raise ValueError(
            f"The observations, from {observation_period.lower} to {observation_period.upper}, do not overlap the "
            f"field's time coverage from {start} to {end}. Load observations and a field for the same period"
        )


def refuse_if_no_time_tolerance(*, time_coord: np.ndarray, time_tolerance: np.timedelta64 | None) -> None:
    """Refuse a field with a single time step when no time tolerance is given, as none can be derived from it.

    Args:
        time_coord: Time coordinate of the field
        time_tolerance: Time tolerance given by the caller, or ``None`` to derive it from the time step

    Raises:
        ValueError: If ``time_tolerance`` is ``None`` and ``time_coord`` has fewer than two steps
    """
    if time_tolerance is None and _median_time_step(time_coord) is None:
        raise ValueError(
            "The field has a single time step, so a time tolerance cannot be derived from its time step. "
            "Pass time_tolerance explicitly"
        )


def _trim_partition(
    partition: pd.DataFrame, lower: np.datetime64, upper: np.datetime64, time_column: str
) -> pd.DataFrame:
    times = as_naive_utc_datetime64(partition[time_column])
    # Missing times compare False, so they are kept here and counted as unlocated downstream
    is_outside = (times < lower) | (times > upper)
    n_outside = int(np.count_nonzero(is_outside))
    if n_outside:
        warnings.warn(
            f"Dropped {n_outside} observations with times outside the usable window {lower} to {upper}. "
            "Exclude them when loading the observations, e.g. with filters= when reading parquet, "
            "to avoid reading them at all",
            UserWarning,
            stacklevel=2,
        )
    return partition[~is_outside]


def trim_observations(
    *,
    observations: "dd.DataFrame",
    usable: Limits[np.datetime64],
    time_column: str,
) -> "dd.DataFrame":
    """Lazily drop observations with times outside the usable window, warning when any are dropped.

    Bounds are inclusive, and rows with a missing time are kept. The warning is raised when the partitions are
    computed, not here, so that building the graph reads no data.

    Args:
        observations: Observations, with times in ``time_column``, which may be time zone aware
        usable: Inclusive bounds of the usable window, e.g. from :func:`usable_window`
        time_column: Name of the column holding the observation times

    Returns:
        The observations inside the usable window, with the same columns
    """
    # Explicit meta, so that dask does not run the trimming (and its warning) on made-up data to infer it
    meta = dict(observations.dtypes.items())
    # The bounds are passed as plain scalars rather than as the Limits tuple, as dask may traverse tuple arguments
    return observations.map_partitions(_trim_partition, usable.lower, usable.upper, time_column, meta=meta)
