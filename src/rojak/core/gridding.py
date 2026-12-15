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
"""Count point observations, and the events among them, on the cells of a gridded field.

:func:`grid_observations` locates each observation at its nearest grid point in time, (optionally) level, latitude and
longitude, and counts the observations and events per grid point. The counts are lazy and have the template's dims
and coordinates.

The counting is one additive reduction over the observations, with no shuffle: each partition is located on its own,
the per-cell totals are summed with a ``groupby``, and the (small) table of occupied cells is sorted once and
scattered into one dense block per time chunk of the template.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from math import prod
from typing import TYPE_CHECKING, Final, Protocol, runtime_checkable

import dask.array as da
import numpy as np
import pandas as pd
import xarray as xr
from dask.delayed import delayed

from rojak.core._coverage import (
    _median_time_step,
    as_naive_utc_datetime64,
    check_observation_period,
    refuse_if_no_time_tolerance,
    trim_observations,
    usable_window,
)
from rojak.core.constants import LONGITUDE_PERIOD, MAX_LONGITUDE
from rojak.core.indexing import nearest_index, nearest_index_periodic
from rojak.core.longitude import is_periodic_longitude, wrap_longitude
from rojak.utilities.types import Limits

if TYPE_CHECKING:
    import dask.dataframe as dd
    from dask.delayed import Delayed
    from numpy.typing import NDArray

_TIME_DIM = "time"
_LAT_DIM = "lat"
_LON_DIM = "lon"

_FLAT_INDEX = "flat_index"
# Name of the observation count in the output, read by the modules that use the counts
N_OBS: Final[str] = "n_obs"
_N_UNLOCATED = "n_unlocated"
# Flat index of rows that are missing a coordinate, are outside the time tolerance or lie off the grid
_UNLOCATED = -1
# Two points are needed along level, latitude and longitude to know where the grid ends
_MIN_POINTS_ALONG_AXIS = 2


@runtime_checkable
class EventCondition(Protocol):
    """An event is an observation whose value in ``column`` is strictly greater than ``threshold``.

    Any object with these two attributes is accepted, e.g. a configuration object, so that it need not be imported
    here. The attributes are read-only properties so that frozen dataclasses satisfy the protocol too.

    Attributes:
        column: Name of the observation column the condition applies to
        threshold: Value that the column must be strictly greater than for an observation to be an event
    """

    @property
    def column(self) -> str: ...

    @property
    def threshold(self) -> float: ...


def _event_variable_name(event: EventCondition) -> str:
    return f"n_{event.column}_gt_{event.threshold:g}"


@dataclass(frozen=True)
class _Locator:
    """Worker-side parameters for locating the rows of a partition. Holds no coordinates and no collections."""

    time_tolerance_ns: int
    canonical_shape: tuple[int, ...]
    is_longitude_periodic: bool
    time_column: str
    lat_column: str
    lon_column: str
    level_column: str | None
    # (column, threshold, variable name) of each event
    events: tuple[tuple[str, float, str], ...]


def _nearest_within_edges(coordinate: "NDArray", values: "NDArray") -> "tuple[NDArray[np.intp], NDArray[np.bool_]]":
    """Nearest index, and whether each value is no more than half the end spacing beyond the outermost points."""
    ordered = np.sort(coordinate)
    lower_edge = ordered[0] - (ordered[1] - ordered[0]) / 2
    upper_edge = ordered[-1] + (ordered[-1] - ordered[-2]) / 2
    return nearest_index(coordinate, values), (values >= lower_edge) & (values <= upper_edge)


def _in_longitude_convention(lons: "NDArray", coordinate: "NDArray") -> "NDArray":
    """Longitudes in the convention of a regional longitude coordinate.

    A coordinate with negative values is in ``[-180, 180)`` and one with values above 180 is in ``[0, 360)``. One
    within ``[0, 180]`` is the same in both conventions, so the longitudes are left as given and do not wrap round
    the seam, e.g. 359.9 is not within half a cell of 0.
    """
    if coordinate.min() < 0:
        return wrap_longitude(lons, -MAX_LONGITUDE)
    if coordinate.max() > MAX_LONGITUDE:
        return wrap_longitude(lons, 0.0)
    return lons


def _locate_partition(
    partition: pd.DataFrame,
    times_ns: "NDArray[np.int64]",
    levels: "NDArray | None",
    latitudes: "NDArray",
    longitudes: "NDArray",
    locator: _Locator,
) -> pd.DataFrame:
    """Flat index of each row's grid point (``-1`` if unlocated), a column of ones and one column per event flag."""
    n_rows = len(partition)
    times = as_naive_utc_datetime64(partition[locator.time_column])
    lats = partition[locator.lat_column].to_numpy(dtype=float, na_value=np.nan)
    lons = partition[locator.lon_column].to_numpy(dtype=float, na_value=np.nan)
    # nearest_index maps a missing value to index 0, so incomplete rows are excluded before locating
    is_complete = ~np.isnat(times) & ~np.isnan(lats) & ~np.isnan(lons)
    row_levels: NDArray | None = None
    if locator.level_column is not None:
        row_levels = partition[locator.level_column].to_numpy(dtype=float, na_value=np.nan)
        is_complete &= ~np.isnan(row_levels)  # type: ignore[arg-type]  # numpy stubs over-restrict NDArray unions
    rows = np.flatnonzero(is_complete)

    row_times = times[rows].view(np.int64)
    time_index = nearest_index(times_ns, row_times)
    is_on_grid = np.abs(times_ns[time_index] - row_times) <= locator.time_tolerance_ns
    indices = [time_index]

    if levels is not None:
        assert row_levels is not None, "The entry point requires a level column for a template with a level dim"
        level_index, is_within = _nearest_within_edges(levels, row_levels[rows])
        indices.append(level_index)
        is_on_grid &= is_within

    lat_index, is_within = _nearest_within_edges(latitudes, lats[rows])
    indices.append(lat_index)
    is_on_grid &= is_within

    if locator.is_longitude_periodic:
        # A global grid has no edge, so every longitude is on it
        indices.append(nearest_index_periodic(longitudes, lons[rows], period=LONGITUDE_PERIOD))
    else:
        lon_index, is_within = _nearest_within_edges(longitudes, _in_longitude_convention(lons[rows], longitudes))
        indices.append(lon_index)
        is_on_grid &= is_within

    flat_index = np.full(n_rows, _UNLOCATED, dtype=np.int64)
    flat_index[rows[is_on_grid]] = np.ravel_multi_index(
        tuple(index[is_on_grid] for index in indices), locator.canonical_shape
    )
    columns: dict[str, NDArray] = {_FLAT_INDEX: flat_index, N_OBS: np.ones(n_rows, dtype=np.int64)}
    for column, threshold, name in locator.events:
        # NaN is never greater than the threshold, so a missing value is not an event
        values = partition[column].to_numpy(dtype=float, na_value=np.nan)
        columns[name] = (values > threshold).astype(np.int64)
    return pd.DataFrame(columns)


def _checked_and_sorted(
    totals: pd.DataFrame,
    earliest: pd.Timestamp,
    latest: pd.Timestamp,
    allowed_start: np.datetime64,
    allowed_end: np.datetime64,
) -> pd.DataFrame:
    """Per-cell totals sorted by flat index, once the observations are known to overlap the allowed period.

    The check is done here, in the one task that every output depends on, so that computing any output raises.
    """
    observed = as_naive_utc_datetime64(pd.Series([earliest, latest]))
    check_observation_period(
        observation_period=Limits(observed[0], observed[1]), time_coord=np.array([allowed_start, allowed_end])
    )
    return totals.sort_index()


def _count_unlocated(totals: pd.DataFrame) -> "NDArray[np.int64]":
    return np.asarray(int(totals[N_OBS].get(_UNLOCATED, 0)), dtype=np.int64)


def _scatter_block(
    totals: pd.DataFrame, variable: str, flat_start: int, block_shape: tuple[int, ...]
) -> "NDArray[np.int32]":
    """Dense block of one variable's counts for the cells from ``flat_start``, from totals sorted by flat index."""
    flat_indices = totals.index.to_numpy()
    n_cells = prod(block_shape)
    # Time is the leading canonical axis, so the block's cells are one contiguous range of flat indices
    first, last = np.searchsorted(flat_indices, [flat_start, flat_start + n_cells])
    block = np.zeros(n_cells, dtype=np.int32)
    block[flat_indices[first:last] - flat_start] = totals[variable].to_numpy()[first:last]
    return block.reshape(block_shape)


def _canonical_dims(template: xr.DataArray, level_column: str | None) -> tuple[str, ...]:
    """Template dims in (time, [level], lat, lon) order, validating the template against the arguments."""
    dims = [str(dim) for dim in template.dims]
    required = (_TIME_DIM, _LAT_DIM, _LON_DIM)
    missing = [dim for dim in required if dim not in dims]
    if missing:
        raise ValueError(f"The template must have dimensions {missing}; its dimensions are {dims}")
    level_dims = [dim for dim in dims if dim not in required]
    if len(level_dims) > 1:
        raise ValueError(f"The template can have at most one level dimension besides {required}, not {level_dims}")
    if level_dims and level_column is None:
        raise ValueError(f"The template has a level dimension {level_dims[0]!r}, so level_column must be given")
    if not level_dims and level_column is not None:
        raise ValueError("The template has no level dimension, so level_column must be None")

    canonical = (_TIME_DIM, *level_dims, _LAT_DIM, _LON_DIM)
    without_coordinate = [dim for dim in canonical if dim not in template.coords]
    if without_coordinate:
        raise ValueError(f"The template must have coordinates for dimensions {without_coordinate}")
    if not np.issubdtype(template[_TIME_DIM].dtype, np.datetime64):
        raise ValueError(f"The template's time coordinate must be datetime64, not {template[_TIME_DIM].dtype}")
    too_short = [dim for dim in canonical[1:] if template.sizes[dim] < _MIN_POINTS_ALONG_AXIS]
    if too_short:
        raise ValueError(f"The template must have at least two points along {too_short} to know where the grid ends")
    return canonical


def _validate_events(events: tuple[EventCondition, ...]) -> None:
    not_events = [event for event in events if not isinstance(event, EventCondition)]
    if not_events:
        raise TypeError(f"Events must have column and threshold attributes, but {not_events} do not")
    names = [_event_variable_name(event) for event in events]
    duplicated = sorted({name for name in names if names.count(name) > 1})
    if duplicated:
        raise ValueError(f"Events must be distinct, but {duplicated} are given more than once")


def _counts_in_template_order(
    sorted_totals: "Delayed",
    variable: str,
    *,
    canonical_shape: tuple[int, ...],
    time_chunks: tuple[int, ...],
    to_template_order: list[int],
    template_chunks: tuple[tuple[int, ...], ...] | None,
) -> da.Array:
    """One variable's counts as a dask array, one block per time chunk, transposed to the template's dims."""
    cells_per_step = prod(canonical_shape[1:])
    blocks = []
    for start, stop in pairwise(accumulate(time_chunks, initial=0)):
        block_shape = (stop - start, *canonical_shape[1:])
        block = delayed(_scatter_block, pure=True)(sorted_totals, variable, start * cells_per_step, block_shape)
        blocks.append(da.from_delayed(block, shape=block_shape, dtype=np.int32))
    counts = da.concatenate(blocks, axis=0).transpose(to_template_order)
    # Only time is chunked by construction, so a template also chunked in level or space is matched here
    return counts if template_chunks is None else counts.rechunk(template_chunks)


def grid_observations(
    observations: "dd.DataFrame",
    template: xr.DataArray,
    *,
    events: Sequence[EventCondition] = (),
    time_tolerance: np.timedelta64 | None = None,
    time_column: str = "datetime",
    lat_column: str = "latitude",
    lon_column: str = "longitude",
    level_column: str | None = None,
) -> xr.Dataset:
    """Count observations, and the events among them, at the nearest grid point of a template.

    Each observation is located at its nearest time step, level, latitude and longitude, and a tie goes to the larger
    coordinate value (so on descending latitudes, to the lower index). An observation is unlocated, and counted only
    in ``n_unlocated``, if it is missing its time, latitude, longitude or level, if it is further than
    ``time_tolerance`` from the nearest time step, or if it lies more than half the end spacing beyond the outermost
    latitude, longitude or level. Off-grid observations are dropped, never clamped into the edge cell.

    A global longitude coordinate (see :func:`~rojak.core.longitude.is_periodic_longitude`) wraps across the seam, so
    no longitude is off it and either longitude convention is accepted (see
    :func:`~rojak.core.indexing.nearest_index_periodic`, which sends a tie across the seam to the smallest
    longitude). On a regional grid, longitudes are converted to the template's convention: ``[-180, 180)`` if it has
    negative longitudes, ``[0, 360)`` if it has longitudes above 180, and left as given otherwise.

    Observations with times outside the template's time coverage widened by ``time_tolerance`` cannot match any time
    step. They are dropped with a warning when computed, and are not counted as unlocated. Observations that lie
    entirely more than one time step (or, for a single time step, ``time_tolerance``) away from the coverage are
    refused when computed.

    Nothing is computed here. Computing all the variables together reads each partition of ``observations`` once.
    Each output block holds one ``int32`` per cell for one time chunk of the template: a global 0.25 degree grid with
    37 levels and 24 time steps is about 3.7 GB per variable, so chunk such templates in time with 1 to 4 steps.

    Args:
        observations: Observations, one per row
        template: Field whose ``time``, ``lat`` and ``lon`` dims, and at most one level dim, in any order, define the
            grid. Only its coordinates and chunks are used, never its values
        events: Conditions to count events for. Each gives a variable named ``n_<column>_gt_<threshold>``
        time_tolerance: Furthest an observation can be from its nearest time step. Defaults to half the median time
            step of the template
        time_column: Column of observation times, naive (taken as UTC) or time zone aware
        lat_column: Column of observation latitudes
        lon_column: Column of observation longitudes, in either ``[0, 360)`` or ``[-180, 180)``
        level_column: Column of observation levels. Required if, and only if, the template has a level dimension

    Returns:
        Dataset with ``n_obs`` and one count per event (``int32``, with the template's dims and coordinates), and
        ``n_unlocated`` (a lazy ``int64`` scalar)

    Raises:
        ValueError: If a column is missing from ``observations``, if ``level_column`` is given without a level
            dimension or vice versa, if the template is missing a dim or coordinate, if events are duplicated, or if
            the template has a single time step and no ``time_tolerance`` is given
        TypeError: If an event does not have ``column`` and ``threshold`` attributes
    """
    canonical_dims = _canonical_dims(template, level_column)
    events = tuple(events)
    _validate_events(events)
    level_columns = [] if level_column is None else [level_column]
    columns = list(dict.fromkeys([time_column, lat_column, lon_column, *level_columns, *(e.column for e in events)]))
    missing_columns = [column for column in columns if column not in observations.columns]
    if missing_columns:
        raise ValueError(f"The observations are missing columns {missing_columns}")

    times = template[_TIME_DIM].to_numpy().astype("datetime64[ns]")
    refuse_if_no_time_tolerance(time_coord=times, time_tolerance=time_tolerance)
    time_step = _median_time_step(times)
    if time_tolerance is None:
        assert time_step is not None, "A single time step without a tolerance is refused above"
        time_tolerance = time_step / 2
    tolerance = np.timedelta64(time_tolerance, "ns")
    # Observations further than this from the coverage were loaded for the wrong period, rather than a little wide
    overlap_margin = tolerance if time_step is None else time_step

    canonical_shape = tuple(template.sizes[dim] for dim in canonical_dims)
    level_dims = canonical_dims[1:-2]
    longitudes = template[_LON_DIM].to_numpy()
    locator = _Locator(
        time_tolerance_ns=int(tolerance.astype(np.int64)),
        canonical_shape=canonical_shape,
        is_longitude_periodic=is_periodic_longitude(longitudes),
        time_column=time_column,
        lat_column=lat_column,
        lon_column=lon_column,
        level_column=level_column,
        events=tuple((event.column, event.threshold, _event_variable_name(event)) for event in events),
    )
    variables = [N_OBS, *(name for _, _, name in locator.events)]

    trimmed = trim_observations(
        observations=observations[columns],
        usable=usable_window(times, analysis_period=None, time_tolerance=tolerance),
        time_column=time_column,
    )
    located = trimmed.map_partitions(
        _locate_partition,
        # Each coordinate goes into the graph once, rather than into every partition's task
        delayed(times.view(np.int64)),
        delayed(template[level_dims[0]].to_numpy()) if level_dims else None,
        delayed(template[_LAT_DIM].to_numpy()),
        delayed(longitudes),
        locator,
        meta=pd.DataFrame({name: np.array([], dtype=np.int64) for name in [_FLAT_INDEX, *variables]}),
        clear_divisions=True,
    )
    totals = located.groupby(_FLAT_INDEX).sum(split_out=1)
    # Unoptimised, so that the reduction keeps its keys and is shared by every output variable
    (totals_part,) = totals.to_delayed(optimize_graph=False)
    sorted_totals = delayed(_checked_and_sorted, pure=True)(
        totals_part,
        observations[time_column].min().to_delayed(optimize_graph=False),
        observations[time_column].max().to_delayed(optimize_graph=False),
        times.min() - overlap_margin,
        times.max() + overlap_margin,
    )

    template_dims = tuple(str(dim) for dim in template.dims)
    to_template_order = [canonical_dims.index(dim) for dim in template_dims]
    time_chunks: tuple[int, ...] = template.chunksizes.get(_TIME_DIM, (times.size,))
    thresholds = {name: (column, threshold) for column, threshold, name in locator.events}
    data_vars = {
        variable: (
            template_dims,
            _counts_in_template_order(
                sorted_totals,
                variable,
                canonical_shape=canonical_shape,
                time_chunks=time_chunks,
                to_template_order=to_template_order,
                template_chunks=template.chunks,
            ),
            {} if variable == N_OBS else {"column": thresholds[variable][0], "threshold": thresholds[variable][1]},
        )
        for variable in variables
    }
    n_unlocated = da.from_delayed(delayed(_count_unlocated, pure=True)(sorted_totals), shape=(), dtype=np.int64)
    return xr.Dataset(
        {**data_vars, _N_UNLOCATED: ((), n_unlocated)},
        coords={dim: template[dim].variable for dim in template.dims},
        attrs={
            "time_tolerance": str(pd.Timedelta(tolerance)),
            "tie_break": "nearest grid point; a tie goes to the larger coordinate value",
        },
    )
