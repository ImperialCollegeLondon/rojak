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
"""
Utilities for indexing into and reshaping xarray/dask/pandas coordinate arrays

This module provides standalone helper functions for working with coordinates and indices, namely: building
direction-aware value slices (:func:`make_value_based_slice`), detecting regular grid spacing
(:func:`get_regular_grid_spacing`), mapping data values to their nearest coordinate index on regular and irregular
grids (:func:`nearest_index`, :func:`map_values_to_nearest_coordinate_index`,
:func:`map_values_to_nearest_index_irregular_grid`) and on periodic axes (:func:`nearest_index_periodic`, with
:func:`is_periodic_longitude` to detect a global longitude coordinate) and back
(:func:`map_index_to_coordinate_value`), reordering a list according to a target order (:func:`map_order`),
combining an array with shifted copies of itself along a dimension (:func:`shift_and_combine`), masking values with
NaN (:func:`apply_nan_mask`), and concatenating arrays along a new dimension (:func:`concat_new_dim`).
"""

import functools
import operator
from collections.abc import Callable, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any, assert_never

import numpy as np
import pandas as pd
import xarray as xr
from dask.base import is_dask_collection

if TYPE_CHECKING:
    import dask.array as da
    import dask.dataframe as dd
    from numpy.typing import NDArray


def make_value_based_slice(coordinate: Sequence, min_value: float | None, max_value: float | None) -> slice:
    """
    Make a slice from coordinate while accounting for whether values are increasing or decreasing.

    Args:
        coordinate: Sequence of values
        min_value: Minimum value in slice
        max_value: Maximum value in slice

    Returns:
        slice: Slice to be used for indexing

    >>> import numpy as np
    >>> make_value_based_slice(np.arange(10), 0, 5)
    slice(0, 5, None)
    >>> make_value_based_slice(np.arange(10, 0, -1), 0, 5)
    slice(5, 0, None)
    """
    is_increasing: bool = coordinate[0] < coordinate[-1]
    return slice(min_value, max_value) if is_increasing else slice(max_value, min_value)


def get_regular_grid_spacing[T: np.number | np.inexact | np.datetime64 | np.timedelta64](
    array: "NDArray[T]",
) -> T | None:
    """
    Determines if array has a regular grid spacing

    Args:
        array: Array to be checked

    Returns:
        Grid spacing if on a regular grid. If not, it returns None

    >>> np.set_printoptions(legacy=False)
    >>> get_regular_grid_spacing(np.linspace(5, 10, 11))
    np.float64(0.5)
    >>> get_regular_grid_spacing(np.arange(np.datetime64("1970-01-01"), np.datetime64("1970-01-02"), \
    dtype="datetime64[h]"))
    np.timedelta64(1,'h')

    None is returned if array does not have a regular grid spacing
    >>> get_regular_grid_spacing(np.asarray([9, 3, 7]))
    """
    # No need to check for ndim == 0 as np.asarray([]).ndim == 1
    if array.ndim > 1:
        raise NotImplementedError("Test to determine regular grid spacing only supported for 1D arrays")

    difference = np.diff(array)

    # See https://numpy.org/doc/stable/reference/generated/numpy.dtype.kind.html for character code
    match array.dtype.kind:
        case "f" | "c":  # f => float, c => complex floating-point
            if np.allclose(difference, difference[0]):
                return difference[0]
        case "M" | "i" | "u":  # M => datetime, i => signed integer, u => unsigned integer
            # Use exact comparison for these data types
            if np.all(difference == difference[0]):
                return difference[0]
        case _:
            raise NotImplementedError(f"Other dtypes ({array.dtype}) are not yet supported")

    return None


class NearestTieBreakConvention(StrEnum):
    """Convention for breaking ties when a value is exactly halfway between two coordinate values"""

    LOWER = "lower"
    UPPER = "upper"

    def get_operator(self) -> Callable:
        # <= ties towards lower_index (smaller value), < ties towards upper_index (larger value)
        match self:
            case NearestTieBreakConvention.LOWER:
                return operator.le
            case NearestTieBreakConvention.UPPER:
                return operator.lt
            case _ as unreachable:
                assert_never(unreachable)


def nearest_index(
    coordinate: "NDArray",
    values: "NDArray",
    *,
    tie_break_convention: NearestTieBreakConvention = NearestTieBreakConvention.UPPER,
) -> "NDArray[np.intp]":
    """
    Compute the index of the value in ``coordinate`` that is closest to each of ``values``

    ``coordinate`` does not need to be regularly spaced or sorted. It is sorted once and each value is located with a
    binary search, so it costs :math:`O((n + m) \\log m)` for :math:`n` values and :math:`m` coordinate values.

    Ties (i.e. values exactly halfway between two coordinate values) are broken according to
    ``tie_break_convention``. With :attr:`NearestTieBreakConvention.UPPER` (the default), ties are broken towards the
    larger coordinate value, consistent with :meth:`pandas.Index.get_indexer` and :meth:`xarray.DataArray.sel` with
    ``method="nearest"``. With :attr:`NearestTieBreakConvention.LOWER`, ties are broken towards the smaller coordinate
    value. Values outside of the range of ``coordinate`` map to the index of its minimum or maximum. Missing values
    (``NaN`` or ``NaT``) map to index ``0``.

    Args:
        coordinate: 1D array which is to be indexed into
        values: Values to find the closest index in ``coordinate`` of
        tie_break_convention: Convention used to break ties. Defaults to
            :attr:`NearestTieBreakConvention.UPPER`

    Returns:
        Array of the same shape as ``values`` with the index in ``coordinate`` that each value is closest to

    >>> nearest_index(np.array([0.0, 10.0, 20.0]), np.array([-5.0, 4.0, 6.0, 25.0]))
    array([0, 0, 1, 2])
    >>> nearest_index(np.array([20.0, 10.0, 0.0]), np.array([-5.0, 4.0, 6.0, 25.0]))
    array([2, 2, 1, 0])
    >>> nearest_index(np.array([10.0, 0.0, 30.0, 20.0]), np.array([1.0, 12.0, 27.0]))
    array([1, 0, 2])

    Ties are broken towards the larger coordinate value

    >>> nearest_index(np.array([0.0, 10.0, 20.0]), np.array([5.0, 15.0]))
    array([1, 2])
    >>> nearest_index(np.array([20.0, 10.0, 0.0]), np.array([5.0, 15.0]))
    array([1, 0])
    """
    coordinate = np.asarray(coordinate)
    values = np.asarray(values)

    if coordinate.ndim != 1:
        raise ValueError(f"Coordinate must be 1D not {coordinate.ndim}D")
    if coordinate.size == 1:
        return np.zeros(values.shape, dtype=np.intp)

    coord_sort_order: np.ndarray = np.argsort(coordinate, kind="stable")
    sorted_coordinate: np.ndarray = coordinate[coord_sort_order]

    # Positions in sorted_cordinate to compare against closest upper/lower neighbours to determine which is the nearest
    # coordinate index
    upper_index: np.ndarray = np.clip(np.searchsorted(sorted_coordinate, values), 1, sorted_coordinate.size - 1)
    lower_index: np.ndarray = upper_index - 1

    tie_break_operator = tie_break_convention.get_operator()
    nearest_in_sorted_coord: np.ndarray = np.where(
        tie_break_operator(values - sorted_coordinate[lower_index], sorted_coordinate[upper_index] - values),
        lower_index,
        upper_index,
    )

    nearest_in_coordinate: np.ndarray = coord_sort_order[nearest_in_sorted_coord]
    nearest_in_coordinate[np.isnan(values)] = 0

    return nearest_in_coordinate


def nearest_index_periodic(
    coordinate: "NDArray",
    values: "NDArray",
    *,
    period: float,
    tie_break_convention: NearestTieBreakConvention = NearestTieBreakConvention.UPPER,
) -> "NDArray[np.intp]":
    """
    Compute the index of the value in ``coordinate`` that is closest to each of ``values`` on a periodic axis

    Distances are measured round the circle, so a value just below the smallest coordinate value plus ``period`` is
    closest to the smallest coordinate value, e.g. a longitude of 179.9 is closest to -180 on a global
    ``[-180, 180)`` grid. ``coordinate`` does not need to be regularly spaced or sorted, and ``values`` can be in any
    convention, e.g. ``[0, 360)`` longitudes on a ``[-180, 180)`` grid.

    The coordinate is sorted ascending and its smallest value, one period on, is appended. Each value is wrapped into
    ``[min(coordinate), min(coordinate) + period)`` and located with :func:`nearest_index`; the appended position
    stands for the smallest coordinate value. Ties are broken according to ``tie_break_convention``, so with
    :attr:`NearestTieBreakConvention.UPPER` a tie across the seam, between the largest coordinate value and the
    smallest one a period on, goes to the smallest coordinate value. Missing values map to the index of the smallest
    coordinate value, so callers must handle them first.

    Args:
        coordinate: 1D array of coordinate values, spanning less than one period
        values: Values to find the closest index in ``coordinate`` of
        period: Period of the axis, e.g. ``360.0`` for longitudes in degrees
        tie_break_convention: Convention used to break ties. Defaults to :attr:`NearestTieBreakConvention.UPPER`

    Returns:
        Array of the same shape as ``values`` with the index in ``coordinate`` that each value is closest to

    Raises:
        ValueError: If ``coordinate`` is not 1D

    >>> nearest_index_periodic(np.arange(0.0, 360.0, 90.0), np.array([350.0, 100.0, -50.0]), period=360.0)
    array([0, 1, 3])

    The coordinate may be descending, and the values in another convention

    >>> nearest_index_periodic(np.array([90.0, 0.0, -90.0, -180.0]), np.array([179.0, 260.0]), period=360.0)
    array([3, 2])
    """
    coordinate = np.asarray(coordinate)
    values = np.asarray(values)
    if coordinate.ndim != 1:
        raise ValueError(f"Coordinate must be 1D not {coordinate.ndim}D")

    ascending_order: np.ndarray = np.argsort(coordinate, kind="stable")
    ascending: np.ndarray = coordinate[ascending_order]
    smallest = ascending[0]
    extended = np.append(ascending, smallest + period)
    wrapped = smallest + np.mod(values - smallest, period)
    nearest_in_extended = nearest_index(extended, wrapped, tie_break_convention=tie_break_convention)
    # The appended position is the smallest coordinate value one period on
    return ascending_order[nearest_in_extended % coordinate.size]


def is_periodic_longitude(lons: np.ndarray) -> bool:
    """Whether the longitudes cover the whole globe, such that interpolation should wrap across the seam.

    The meridian gap is the gap from the largest longitude, round the globe, to the smallest longitude, i.e.
    ``360 - (max - min)``. The longitudes are periodic if the seam gap is no larger than the largest spacing between
    adjacent longitudes, i.e. crossing the seam is no different to crossing any other grid cell. This does not
    require the longitudes to be regularly spaced or sorted.

    If the seam gap is zero (e.g. ``[0, 360]`` inclusive), the longitudes already cover the seam so they are not
    treated as periodic.

    Args:
        lons: 1D array of longitudes in degrees, in either ``[-180, 180)`` or ``[0, 360)``.

    Returns:
        ``True`` if interpolation should wrap across the seam.

    >>> is_periodic_longitude(np.arange(0, 360, 0.25))
    True
    >>> is_periodic_longitude(np.arange(-80, 20.1, 0.25))
    False

    The longitudes do not need to be regularly spaced

    >>> is_periodic_longitude(np.array([0.0, 0.5, *np.arange(1.0, 360.0, 1.0)]))
    True

    Including both 0 and 360 degrees means the seam is already covered

    >>> is_periodic_longitude(np.arange(0, 360.1, 0.25))
    False
    """
    if lons.size < 2:  # noqa: PLR2004
        return False
    sorted_lons = np.sort(lons)
    meridian_gap: float = 360.0 - (sorted_lons[-1] - sorted_lons[0])
    if meridian_gap <= 0 or np.isclose(meridian_gap, 0.0):
        return False
    largest_spacing: float = np.diff(sorted_lons).max()
    return bool(meridian_gap < largest_spacing or np.isclose(meridian_gap, largest_spacing))


def map_values_to_nearest_index_irregular_grid(
    series: "dd.Series | pd.Series",
    coordinate: "NDArray",
    *,
    tie_breaker: NearestTieBreakConvention = NearestTieBreakConvention.LOWER,
) -> "da.Array | NDArray":
    """
    Compute the closest index in ``coordinate`` that each value in ``series`` corresponds to

    Unlike :func:`map_values_to_nearest_coordinate_index`, this does not require ``coordinate`` to be a regular grid
    or even sorted. See :func:`nearest_index` for details, including how ties are broken.

    Args:
        series: Data which corresponds to a given value in the coordinate array and needs to be mapped to the
            closest index in the coordinate array
        coordinate: 1D array which is to be indexed into

    Returns:
        Array of the closest index in ``coordinate`` that each value in ``series`` maps to. If ``series`` is a dask
        series, this is a lazy dask array.

    >>> import pandas as pd
    >>> map_values_to_nearest_index_irregular_grid(pd.Series([1.0, 12.0, 27.0]), np.array([10.0, 0.0, 30.0, 20.0]))
    array([1, 0, 2])
    """
    if is_dask_collection(series):
        return series.to_dask_array(lengths=True).map_blocks(
            functools.partial(nearest_index, coordinate, tie_break_convention=tie_breaker), dtype=np.intp
        )
    return nearest_index(coordinate, series.to_numpy(), tie_break_convention=tie_breaker)


def map_values_to_nearest_coordinate_index[T: (np.datetime64, np.number, np.inexact)](
    series: "dd.Series | pd.Series",
    coordinate: "NDArray[T]",
    valid_window: np.timedelta64 | np.number | np.inexact | None = None,
) -> "dd.Series | pd.Series[int]":
    """
    Assuming the coordinate is a regular grid, compute the closest index that the values in the series correspond to.

    Args:
        series: Data which corresponds to a given value in the coordinate array and needs to be mapped to the closest
            index in the coordinate array
        coordinate: Array which is to be indexed into
        valid_window: Symmetric window (e.g. +- 3 hrs => np.timedelta64(3, "h"))

    Returns:
        Series which contains the closest index the data maps to

    >>> import pandas as pd
    >>> time_coordinate = np.arange(np.datetime64("2018-08-01"), np.datetime64("2018-08-03"), np.timedelta64(6, "h"))
    >>> data_series = pd.Series([np.datetime64("2018-08-02T16:06"), np.datetime64("2018-08-01T07:37"), \
    np.datetime64("2018-08-02T09:12"), np.datetime64("2018-08-02T07:27"), np.datetime64("2018-08-02T19:09")])
    >>> map_values_to_nearest_coordinate_index(data_series, time_coordinate, valid_window=np.timedelta64(3, "h"))
        0    7
        1    1
        2    6
        3    5
        4    7
        dtype: int64
    >>> map_values_to_nearest_coordinate_index(data_series, time_coordinate, valid_window=np.timedelta64(2, "h"))
    Traceback (most recent call last):
    NotImplementedError: Function currently only supports regular grids with a symmetric window specified. \
    And the window must correspond to half of the grid spacing

    Not specifying the valid window, forces the minimum and maximum of the data in the Series to be strictly within
    the range of the coordinate

    >>> map_values_to_nearest_coordinate_index(data_series, time_coordinate)
    Traceback (most recent call last):
    ValueError: Values in series must be within the range of the coordinate

    By extending the time coordiante to include the last 6 hours on 2018-08-03 places the 2018-08-02T19:09 within
    the range of the coordinate

    >>> time_coordinate = np.arange(np.datetime64("2018-08-01"), np.datetime64("2018-08-03T06"), np.timedelta64(6, "h"))
    >>> map_values_to_nearest_coordinate_index(data_series, time_coordinate)
        0    7
        1    1
        2    6
        3    5
        4    7
        dtype: int64
    """
    if coordinate.ndim > 1:
        raise ValueError(f"Coordinate must be 1D not {coordinate.ndim}D")

    if valid_window is None:
        if series.min() < coordinate.min() or series.max() > coordinate.max():
            raise ValueError("Values in series must be within the range of the coordinate")
    elif series.min() < coordinate.min() - valid_window or series.max() > coordinate.max() + valid_window:  # pyright: ignore[reportOperatorIssue]
        # pyright CI flags this as an issue due to the possible combinations, e.g. datetime64[Any]* and number[Any, Any]
        # or datetime64[Any]* and inexact[Any, Any]
        # I don't know how to specify in the python typing that np.datetime64 must correspond to the timedelta64 and
        # the np.number to the np.number (in valid_window), etc
        # This is an edge case that would be hit by the user if they don't give the correct "units" of input. I defer
        # this bug to when we get there.
        raise ValueError("Values in series must be within the window of the coordinate")

    # Regular grid => monotonic function (in fact, it should be stricter)
    spacing = get_regular_grid_spacing(coordinate)
    if spacing is None:
        raise NotImplementedError(
            "Optimisation to map values to index into coordinate is only supported for regular grids",
        )
    if valid_window is not None and 2 * valid_window != spacing:
        raise NotImplementedError(
            "Function currently only supports regular grids with a symmetric window specified."
            " And the window must correspond to half of the grid spacing",
        )

    approximate_index = (series - coordinate[0]) / spacing  # pyright: ignore[reportOperatorIssue]
    # rint - rounds to the closest integer => gives closest index
    return np.rint(approximate_index).astype(int)


def map_index_to_coordinate_value(
    indices: "pd.Series | pd.Index",
    coordinate: "NDArray",
    series_name: str | None = None,
) -> "pd.Series":
    """
    Retrieve original value based on index

    This function is the inverse of :py:func:`map_values_to_nearest_coordinate_index`

    Args:
        indices: Indices of the values to map
        coordinate: Values which the indices correspond to
        series_name: Name of the new pandas series

    Returns: new pandas series with values

    """
    if coordinate.ndim > 1:
        raise ValueError(f"Coordinate must be 1D not {coordinate.ndim}D")
    if indices.min() < 0:
        raise ValueError("Index must be non-negative")
    if indices.max() > coordinate.size:
        raise ValueError("Index must be within the range of the coordinate")

    as_numpy_array = indices.to_numpy(dtype=int)
    return pd.Series(data=coordinate[as_numpy_array], name=series_name)


def map_order[T](on: list[T], by: list[int]) -> list[T]:
    """
    Maps order of ``on`` based on the order specified in ``by``.

    Args:
        on: List which order is to be mapped onto.
        by: List which specifies the new order of ``on``

    >>> descending = [5, 4, 3, 2, 1, 0]
    >>> ascending = list(range(10, 16))
    >>> map_order(ascending, descending)
    [15, 14, 13, 12, 11, 10]
    """
    length: int = len(by)
    by_as_set: set[int] = set(by)

    if len(on) != length:
        raise ValueError("Order mapping must be on lists of the same length")
    if len(by_as_set) != length:
        raise ValueError("Order of items must have unique values")
    # if max(by) != length - 1:
    #     raise ValueError(f"Maximum value of the order to impose must be length - 1 not {max(by)}")
    # if min(by) != 0:
    #     raise ValueError("Minimum value of the order to impose must be 0")
    if set(range(length)) != by_as_set:
        raise ValueError("Order of items must be increasing by 1 from 0 to length")

    in_order: list = [None] * length
    for position, value in zip(by, on, strict=True):
        in_order[position] = value

    return in_order


def shift_and_combine[T: (xr.Dataset, xr.DataArray)](
    target_array: T,
    *,
    combine_func: Callable[[T, T], T] = lambda start_shifted, end_shifted: start_shifted | end_shifted,
    shift_dim: str = "pressure_level",
    offset_start: int = 1,
    offset_end: int = 1,
    shift_fill: Any = np.nan,  # noqa: ANN401
) -> T:
    """
    Combine each element along ``shift_dim`` with the elements ``offset_start`` before and ``offset_end`` after it

    ``target_array`` is shifted forward by ``offset_start`` and backward by ``offset_end`` along ``shift_dim``, and
    the two shifted copies are combined element-wise using ``combine_func``. The result is that, at each position,
    the value at ``offset_start`` before it is combined with the value at ``offset_end`` after it. The boundary
    positions which would have required data outside of ``target_array`` (and were therefore filled with
    ``shift_fill``) are trimmed from the result.

    With the default ``combine_func`` (logical OR), this is useful for e.g. dilating a boolean mask along
    ``shift_dim`` so that a value is also marked True if either of its neighbours (at the given offsets) is True.

    Args:
        target_array: Array to shift and combine
        combine_func: Function used to combine the two shifted copies of ``target_array``. Defaults to logical OR.
        shift_dim: Coordinate/dimension to shift along. Defaults to ``"pressure_level"``.
        offset_start: Number of positions to look before each element. Must be non-negative. Defaults to ``1``.
        offset_end: Number of positions to look after each element. Must be non-negative. Defaults to ``1``.
        shift_fill: Fill value used at the boundary introduced by shifting, before it is trimmed away. Defaults to
            ``np.nan``.

    Returns:
        ``target_array`` combined with its shifted copies, with the invalid boundary positions removed

    Raises:
        ValueError: If ``offset_start`` or ``offset_end`` is negative, or if ``shift_dim`` is not a coordinate of
            ``target_array``

    >>> import xarray as xr
    >>> array = xr.DataArray([False, False, True, False, False], dims="x", coords={"x": [0, 1, 2, 3, 4]})
    >>> shift_and_combine(array, shift_dim="x").values
    array([ True, False,  True])
    """
    if offset_start < 0:
        raise ValueError("Start offset (i.e. start shift amount) must be non-negative")
    if offset_end < 0:
        raise ValueError("End offset (i.e. end shift amount) must be non-negative")

    if shift_dim not in set(target_array.coords):
        raise ValueError("Dimension to shift must be a coordinate")

    right_shifted = (
        target_array.shift({shift_dim: offset_start}, fill_value=shift_fill) if offset_start != 0 else target_array
    )
    left_shifted = (
        target_array.shift({shift_dim: -offset_end}, fill_value=shift_fill) if offset_end != 0 else target_array
    )

    return combine_func(right_shifted, left_shifted).isel(
        indexers={shift_dim: slice(offset_start, -offset_end if offset_end != 0 else None)}
    )


def apply_nan_mask[T: (xr.Dataset, xr.DataArray)](target_array: T, nan_mask: T, drop: bool = False) -> T:
    """
    Replace values in ``target_array`` with NaN wherever ``nan_mask`` is True

    Args:
        target_array: Array to mask
        nan_mask: Boolean array of where to set values to NaN. Must be broadcastable against ``target_array``.
        drop: If ``True``, drop the masked-out values (via :meth:`xarray.DataArray.where`'s ``drop`` argument)
            instead of just replacing them with NaN. Defaults to ``False``.

    Returns:
        ``target_array`` with values masked by NaN wherever ``nan_mask`` is True
    """
    return target_array.where(~nan_mask, other=np.nan, drop=drop)


def concat_new_dim[T: (xr.Dataset, xr.DataArray, xr.DataTree)](
    targets: Sequence[T], *, dim_name: str, dim_values: Sequence[Any]
) -> T:
    """
    Concatenate a sequence of arrays along a new dimension

    Args:
        targets: Arrays to concatenate. Must all share the same dimensions/shape.
        dim_name: Name of the new dimension to concatenate along
        dim_values: Coordinate values for the new dimension, one per element of ``targets``

    Returns:
        ``targets`` concatenated along a new ``dim_name`` dimension, with coordinate values ``dim_values``
    """
    # False positives from pyright
    return xr.concat(objs=targets, dim=xr.Variable(dims=dim_name, data=dim_values))  # pyright: ignore[reportArgumentType, reportCallIssue]
