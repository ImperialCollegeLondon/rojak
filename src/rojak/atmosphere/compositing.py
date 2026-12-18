"""Composite a field onto a common km-scale grid centred on a set of centres.

There are two ways to specify the centres:

- :func:`composite_about_extrema`: The centres are the extrema of a field, as marked on the grid by
  :func:`rojak.atmosphere.regions.identify_circular_extrema`. The result is lazy: one task per time chunk finds the
  extrema in its block, so each time step with extrema is read once, and every vertical level and data variable is
  re-projected about the same centre. To composite several fields about the same extrema, use
  :class:`ExtremaCompositor` to only count the extrema once.
- :func:`composite_about_rows`: The centres are arbitrary points stored in a :class:`dask.dataframe.DataFrame`, with
  the nearest time step and vertical level selected for each centre. This scales to a large number of centres as the
  centres are grouped by the chunk of the field they require (along either the time or vertical dimension). To
  composite several fields on the same grid about the same centres, use :class:`DataFramePointCompositor` to only
  locate and group the centres once.

To composite the gridded counts of :func:`rojak.core.gridding.grid_observations` about extrema and sum over them,
use :func:`sum_counts_about_extrema`.

The re-projection of a single field about a single centre is implemented in
:mod:`rojak.atmosphere._compositing_kernels`.
"""

import dataclasses
import functools
from collections.abc import Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Final, Self, assert_never, overload

import dask.array as da
import dask.dataframe as dd
import numpy as np
import xarray as xr
from dask.dataframe.dispatch import make_meta
from dask.delayed import delayed

from rojak.atmosphere._compositing_kernels import bilinear_project_about_centre, project_about_centre
from rojak.core.gridding import N_OBS
from rojak.core.indexing import nearest_index
from rojak.core.longitude import is_periodic_longitude

if TYPE_CHECKING:
    from collections.abc import Callable

    from rojak.utilities.types import PandasDataFrame


# Default name of the dimension indexing the centres of the composites about the rows of a dataframe, and the name of
# the number of centres in the output of sum_counts_about_extrema, read by the modules that use the sums
N_CENTRES: Final[str] = "n_centres"


class CompositeInterpolation(StrEnum):
    """Interpolation used to map data onto the km grid when compositing.

    Used by :func:`composite_about_extrema`, :func:`composite_about_rows` and :class:`DataFramePointCompositor`.

    Attributes:
        GRIDDATA: Linear interpolation in projected (km) space with :func:`scipy.interpolate.griddata`. Requires a
            Delaunay triangulation per centre. Both methods are linear and neither conserves counts. Extrapolates
            slightly beyond the native grid boundary, so the output has no NaN rim.
        BILINEAR: Bilinear interpolation on the native lat/lon grid evaluated at the inverse-projected km grid points.
            Uses the same projection and km grid as ``GRIDDATA`` and only differs in the interpolation stencil. It
            is significantly faster. Returns ``NaN`` for km-grid points that fall outside the native lat/lon domain.
            Requires monotonically ordered longitudes; a seam-crossing regional grid will raise.
    """

    GRIDDATA = "griddata"
    BILINEAR = "bilinear"


def _km_grid(max_km_extent: float, grid_km_spacing: float) -> np.ndarray:
    """Symmetric km coordinates of a composite grid spanning ``[-max_km_extent, +max_km_extent]``.

    Used for both the x and the y axis of the output grid. The grid is built from a whole number of steps, so it is
    symmetric, contains 0 km and ends exactly at ``±max_km_extent``.

    Args:
        max_km_extent: Half-width of the grid in km.
        grid_km_spacing: Spacing between grid points in km.

    Returns:
        The km coordinates, from ``-max_km_extent`` to ``+max_km_extent`` in steps of ``grid_km_spacing``.

    Raises:
        ValueError: If either value is not finite and positive, or if ``max_km_extent`` is not a whole multiple of
            ``grid_km_spacing``.

    Examples:
        >>> _km_grid(100.0, 50.0)
        array([-100.,  -50.,    0.,   50.,  100.])
    """
    for name, value in (("max_km_extent", max_km_extent), ("grid_km_spacing", grid_km_spacing)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be finite and positive, got {value}")

    ratio = max_km_extent / grid_km_spacing
    n_steps = round(ratio)

    if not np.isclose(ratio, n_steps):
        nearest_extent = max(n_steps, 1) * grid_km_spacing
        raise ValueError(
            f"max_km_extent ({max_km_extent}) must be a whole multiple of grid_km_spacing ({grid_km_spacing}); "
            f"the nearest valid max_km_extent is {nearest_extent}"
        )
    return np.arange(-n_steps, n_steps + 1) * grid_km_spacing


def _composite_output_dtype(dtype: np.dtype) -> np.dtype:
    """Dtype of a composite of data of ``dtype``.

    Interpolation produces fractional values, so integer input cannot keep its dtype.

    Examples:
        >>> _composite_output_dtype(np.dtype(np.int16))
        dtype('float64')
        >>> _composite_output_dtype(np.dtype(np.float32))
        dtype('float32')
    """
    return dtype if np.issubdtype(dtype, np.floating) else np.dtype(np.float64)


def _project_with_interpolation(
    data_values: np.ndarray,
    km_coords: np.ndarray,
    centre_lat: float,
    centre_lon: float,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    interpolation: CompositeInterpolation,
    is_lon_periodic: bool,
    lat_lon_buffer: float,
) -> np.ndarray:
    """Re-project ``data_values`` of shape ``(lat, lon, *trailing)`` about one centre with ``interpolation``."""
    match interpolation:
        case CompositeInterpolation.GRIDDATA:
            return project_about_centre(
                data_values, km_coords, centre_lat, centre_lon, lats, lons, lat_lon_buffer, km_coords.size
            )
        case CompositeInterpolation.BILINEAR:
            return bilinear_project_about_centre(
                data_values, km_coords, centre_lat, centre_lon, lats, lons, is_lon_periodic=is_lon_periodic
            )
        case _ as unreachable:
            assert_never(unreachable)


def _composite_block_about_extrema(
    field: np.ndarray,
    centres: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    filtered: np.ndarray | None = None,
    *,
    max_km_extent: float,
    grid_km_spacing: float,
    interpolation: CompositeInterpolation,
    is_lon_periodic: bool,
    out_dtype: np.dtype,
    lat_lon_buffer: float = 0.5,
) -> np.ndarray:
    """Re-project a block of time steps about every extremum in it.

    Called once per time chunk by :func:`_composite_extrema_per_time_chunk`. The trailing dimensions (vertical level
    and data variable) share the centre of the extremum, so they are re-projected together.

    Args:
        field: Shape ``(step, lat, lon, *trailing)``.
        centres: Ints, shape ``(extremum, 3)``, the step within ``field``, row and column of each extremum, in the
            order of the output.
        lats: Latitude of each row of ``field``.
        lons: Longitude of each column of ``field``.
        filtered: Optional, shape ``(step, lat, lon)``, the ``extrema_filtered`` output of
            :func:`~rojak.atmosphere.regions.identify_circular_extrema`. If given, each extremum is composited over
            its own region only: the field is ``NaN`` where ``filtered`` differs from its value at the centre.
        max_km_extent: Half-width of the km grid, see :func:`_km_grid`.
        grid_km_spacing: Spacing of the km grid, see :func:`_km_grid`.
        interpolation: Interpolation used to map the field onto the km grid.
        is_lon_periodic: Whether ``lons`` covers the whole globe, see :func:`is_periodic_longitude`.
        out_dtype: Dtype of the output.
        lat_lon_buffer: Only used by :attr:`CompositeInterpolation.GRIDDATA`.

    Returns:
        numpy.ndarray: Shape ``(extremum, n_km, n_km, *trailing)``, one composite per row of ``centres``, in the same
        order.
    """
    assert np.issubdtype(centres.dtype, np.integer)
    assert centres.shape == (len(centres), 3)
    km_coords = _km_grid(max_km_extent, grid_km_spacing)
    trailing_shape: tuple[int, ...] = field.shape[3:]

    composited = np.empty((len(centres), km_coords.size, km_coords.size, *trailing_shape), dtype=out_dtype)
    for extremum, (step, row, column) in enumerate(centres):
        step_field: np.ndarray = field[step]
        if filtered is not None:
            # The region of an extremum is where the extrema filter has its value, as other extrema have other values
            own_region: np.ndarray = filtered[step] == filtered[step, row, column]
            step_field = np.where(
                own_region.reshape(*own_region.shape, *(1,) * len(trailing_shape)), step_field, np.nan
            )
        composited[extremum] = _project_with_interpolation(
            step_field,
            km_coords,
            float(lats[row]),
            float(lons[column]),
            lats,
            lons,
            interpolation=interpolation,
            is_lon_periodic=is_lon_periodic,
            lat_lon_buffer=lat_lon_buffer,
        )
    return composited


@overload
def composite_about_extrema(
    target_data: xr.DataArray,
    extrema: xr.Dataset,
    *,
    time_dim_name: str = ...,
    num_extrema_dim: str = ...,
    lat_dim_name: str = ...,
    lon_dim_name: str = ...,
    vert_dim_name: str | None = ...,
    max_km_extent: float = ...,
    grid_km_spacing: float = ...,
    is_only_extrema_region: bool = ...,
    interpolation: CompositeInterpolation = ...,
) -> xr.DataArray: ...


@overload
def composite_about_extrema(
    target_data: xr.Dataset,
    extrema: xr.Dataset,
    *,
    time_dim_name: str = ...,
    num_extrema_dim: str = ...,
    lat_dim_name: str = ...,
    lon_dim_name: str = ...,
    vert_dim_name: str | None = ...,
    max_km_extent: float = ...,
    grid_km_spacing: float = ...,
    is_only_extrema_region: bool = ...,
    interpolation: CompositeInterpolation = ...,
) -> xr.Dataset: ...


def composite_about_extrema(
    target_data: xr.DataArray | xr.Dataset,
    extrema: xr.Dataset,
    *,
    time_dim_name: str = "time",
    num_extrema_dim: str = "n_extrema",
    lat_dim_name: str = "latitude",
    lon_dim_name: str = "longitude",
    vert_dim_name: str | None = None,
    max_km_extent: float = 2000,
    grid_km_spacing: float = 25,
    is_only_extrema_region: bool = False,
    interpolation: CompositeInterpolation = CompositeInterpolation.GRIDDATA,
) -> xr.DataArray | xr.Dataset:
    """Composite a geophysical field onto a common km-scale grid centred on each extremum.

    For every extremum marked in ``extrema["local_extrema"]``, the corresponding time step of ``target_data`` is
    re-projected onto a regular Cartesian grid (in km) centred on that extremum using a WGS-84 orthographic projection.
    The result is a stack of re-projected fields - one per extremum - that can subsequently be averaged to produce a
    mean composite structure.

    Optionally supports a vertical dimension in ``target_data``. Every level is re-projected about the centre of the
    extremum, which has no level of its own. The data variables of an :class:`xarray.Dataset` also share one
    projection.

    The result is always a lazy dask array. One task composites each time chunk of ``target_data``, so each time step
    with extrema is read once and time steps without extrema are not read. The latitude, longitude, vertical and
    variable dimensions of ``target_data`` are rechunked to a single chunk each, and its time chunks are kept. Numpy
    inputs (``target_data``, ``extrema["local_extrema"]`` and, when used, ``extrema["extrema_filtered"]``) are copied
    into the graph once, so pass dask arrays for large records.

    The output is rechunked along ``num_extrema_dim`` with ``chunks="auto"``, so its chunks are regular whatever the
    time chunks of ``target_data`` are, and sized by the ``array.chunk-size`` setting of dask. This only changes what
    consumers see: one task still builds the composites of a whole time chunk, so a very large time chunk of
    ``target_data`` still means a large task.

    To composite several fields about the same extrema while counting the extrema only once, use
    :class:`ExtremaCompositor`.

    Note:
        The number of extrema in each time step is computed eagerly, as it sets the length of the output. Nothing else
        is computed until the result is. Persist ``extrema`` beforehand if it is expensive to compute, as it is
        otherwise computed again when the composite is.

    Args:
        target_data (xr.DataArray | xr.Dataset): Geophysical field to composite. Must contain at minimum the
            dimensions ``lat_dim_name``, ``lon_dim_name``, and ``time_dim_name``. If ``vert_dim_name`` is provided,
            that dimension must also be present. If it is an :class:`xarray.Dataset`, every data variable must have
            the same dimensions.
        extrema (xr.Dataset): Extrema, as returned by :func:`~rojak.atmosphere.regions.identify_circular_extrema`.
            Must contain the variable ``local_extrema`` with exactly the dimensions ``time_dim_name``,
            ``lat_dim_name`` and ``lon_dim_name``, nonzero (e.g. ``True``) at the centre of each extremum. It may be
            bool or any numeric dtype. If ``is_only_extrema_region`` is ``True``, must also contain the variable
            ``extrema_filtered``, the output of the extrema filter, with the same dimensions. Its latitude and longitude
            coordinates must be the same as those of ``target_data``, and each of its time steps must be in
            ``target_data``.
        time_dim_name (str): Name of the time dimension in ``target_data`` and ``extrema``.
            Defaults to ``"time"``.
        num_extrema_dim (str): Name of the output dimension that indexes individual extrema.
            Defaults to ``"n_extrema"``.
        lat_dim_name (str): Name of the latitude dimension.
            Defaults to ``"latitude"``.
        lon_dim_name (str): Name of the longitude dimension.
            Defaults to ``"longitude"``.
        vert_dim_name (str, optional): Name of the vertical dimension in ``target_data`` (e.g. ``"level"``).
            If ``None``, the input is treated as purely 2D in space. Defaults to ``None``.
        max_km_extent (float): Half-width of the output Cartesian grid in kilometres. The grid spans
            ``[-max_km_extent, +max_km_extent]`` in both x and y. Defaults to ``2000``.
        grid_km_spacing (float): Spacing between output grid points in kilometres. Defaults to ``25``.
        is_only_extrema_region (bool): If ``True``, each extremum is composited over its own region only: pixels in
            ``target_data`` where ``extrema["extrema_filtered"]`` differs from its value at the extremum's centre are
            masked to ``NaN`` before compositing. The regions of other extrema, even in the same time step, are
            therefore masked too. Extrema whose filtered values are equal share one region, as the extrema filter
            cannot tell them apart. Defaults to ``False``.
        interpolation (CompositeInterpolation): Interpolation used to map the data onto the km grid. See
            :class:`CompositeInterpolation`. Defaults to :attr:`CompositeInterpolation.GRIDDATA`.

    Returns:
        xr.DataArray | xr.Dataset: Dask-backed composited field with dimensions
        ``(num_extrema_dim, [vert_dim_name,] y_km, x_km)``, of the same type as ``target_data``. Its dtype is that of
        ``target_data`` if it is a floating point type, otherwise ``float64``. For an :class:`xarray.Dataset`, this is
        the dtype the data variables are promoted to when stacked together. The extrema are ordered by time step, in
        the order of ``extrema``, then in row-major (latitude, then longitude index) order within a time step. It has
        the coordinates:

        - ``num_extrema_dim`` - integer index for each extremum, from ``0``.
        - ``time_dim_name`` - time step of each extremum, attached to ``num_extrema_dim``.
        - ``y_km``, ``x_km`` - symmetric kilometre-coordinate arrays spanning
          ``[-max_km_extent, +max_km_extent]`` with spacing
          ``grid_km_spacing``.
        - ``vert_dim_name`` - vertical coordinate values, if applicable.

        For an :class:`xarray.Dataset`, each data variable has these dimensions and coordinates. The dimension the
        variables are stacked along while compositing is not in the output.

    Raises:
        ValueError: If ``extrema`` has no ``local_extrema`` variable, or no ``extrema_filtered`` variable when
            ``is_only_extrema_region`` is ``True``.
        ValueError: If ``target_data`` lacks the time, latitude or longitude dimension, or ``vert_dim_name`` when it
            is given.
        ValueError: If ``extrema["local_extrema"]``, or ``extrema["extrema_filtered"]`` when
            ``is_only_extrema_region`` is ``True``, does not have exactly the time, latitude and longitude
            dimensions, e.g. if it has extrema per vertical level.
        ValueError: If ``extrema`` has no time coordinate, or one of its time steps is not in ``target_data``.
        ValueError: If the time coordinate of ``target_data`` has duplicate values.
        ValueError: If the latitude or longitude coordinate of ``extrema`` differs from that of ``target_data``.
        ValueError: If ``extrema["local_extrema"]`` has no extremum at all.
        ValueError: If ``target_data`` is an :class:`xarray.Dataset` whose data variables have different dimensions.
    """
    compositor = ExtremaCompositor.from_extrema(
        extrema,
        interpolation=interpolation,
        time_dim_name=time_dim_name,
        lat_dim_name=lat_dim_name,
        lon_dim_name=lon_dim_name,
        max_km_extent=max_km_extent,
        grid_km_spacing=grid_km_spacing,
        is_only_extrema_region=is_only_extrema_region,
    )
    return compositor(target_data, vert_dim_name=vert_dim_name, num_extrema_dim=num_extrema_dim)


def _as_dask_backed(variable: xr.DataArray) -> xr.DataArray:
    """Wrap numpy data as a dask array once, so every graph built from it shares its keys.

    Dask stores numpy chunks as literals rather than tasks, so wrap before any further operation: the operations
    after it are then tasks that every graph built from the result shares, and run once when computed together.
    """
    return variable if isinstance(variable.data, da.Array) else variable.copy(data=da.asarray(variable.data))


def _keep_relevant_steps(
    centres: np.ndarray, extrema_per_step: np.ndarray, step_times: np.ndarray, to_keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the relevant time steps, those where ``to_keep`` is True, as new read-only arrays.

    Each centre's step number is renumbered to its index among the kept steps. Boolean indexing copies, so the
    inputs are not changed.

    Args:
        centres: Extrema as ``(step, row, column)`` rows, in row-major order.
        extrema_per_step: Number of extrema in each step.
        step_times: Time of each step.
        to_keep: Boolean mask with one entry per step.

    Returns:
        The centres, extrema per step and step times of the kept steps only.
    """
    kept_centres: np.ndarray = centres[to_keep[centres[:, 0]]]
    kept_centres[:, 0] = (np.cumsum(to_keep) - 1)[kept_centres[:, 0]]
    kept_extrema_per_step: np.ndarray = extrema_per_step[to_keep]
    kept_step_times: np.ndarray = step_times[to_keep]
    for array in (kept_centres, kept_extrema_per_step, kept_step_times):
        array.flags.writeable = False
    return kept_centres, kept_extrema_per_step, kept_step_times


@dataclasses.dataclass(frozen=True, eq=False)
class ExtremaCompositor:
    """Composite fields onto a common km-scale grid about the same extrema, counting the extrema only once.

    Construct it only with :meth:`from_extrema`, which checks ``extrema`` and finds the position of every extremum,
    the one eager computation. Then call it on each field to composite: each call computes nothing and returns a lazy
    composite, as :func:`composite_about_extrema` does. The compositor keeps the positions, not the mask, so without
    region masking a composite no longer depends on ``extrema``: computing it does not compute ``extrema`` again.
    With ``is_only_extrema_region=True``, each task still needs ``extrema["extrema_filtered"]`` for its time steps to
    mask out the other regions, so that path still depends on ``extrema`` when computed. Composites from one
    compositor share the tasks of that field, so computing them together reads it once. See
    :func:`composite_about_extrema` for how the compositing works and what the output holds. :meth:`sum_counts` is the
    counterpart of :func:`sum_counts_about_extrema` for several sums of counts about the same extrema. To composite
    about the extrema at only some of the time steps, narrow the compositor with :meth:`for_times`.

    Attributes:
        interpolation: Interpolation used to map the data onto the km grid.
        max_km_extent: Half-width of the km grid.
        grid_km_spacing: Spacing of the km grid.
        is_only_extrema_region: Whether each extremum is composited over its own region only.
        time_dim_name: Name of the time dimension.
        lat_dim_name: Name of the latitude dimension.
        lon_dim_name: Name of the longitude dimension.
        extrema_per_step: Number of extrema in each time step that has any. Read-only.
        step_times: Time of each of those steps. Read-only.

    Example:
        >>> composite = ExtremaCompositor.from_extrema(
        ...     extrema, interpolation=CompositeInterpolation.BILINEAR
        ... )  # doctest: +SKIP
        >>> temperature_composite = composite(ds["temperature"], vert_dim_name="pressure_level")  # doctest: +SKIP
        >>> mslp_composite = composite(ds["mslp"])  # doctest: +SKIP
    """

    interpolation: CompositeInterpolation
    max_km_extent: float
    grid_km_spacing: float
    is_only_extrema_region: bool
    time_dim_name: str
    lat_dim_name: str
    lon_dim_name: str
    extrema_per_step: np.ndarray
    step_times: np.ndarray
    _centres: np.ndarray
    _filtered: da.Array | None
    _lats: np.ndarray
    _lons: np.ndarray
    _km_coords: np.ndarray
    _is_lon_periodic: bool

    # Temporary dim along which a Dataset's data variables are stacked into one array, so they are composited
    # together. Unstacked again before returning, so never in the output
    _STACK_TMP_DIM: ClassVar[str] = "stack-tmp"

    @classmethod
    def from_extrema(
        cls,
        extrema: xr.Dataset,
        *,
        interpolation: CompositeInterpolation,
        time_dim_name: str = "time",
        lat_dim_name: str = "latitude",
        lon_dim_name: str = "longitude",
        max_km_extent: float = 2000,
        grid_km_spacing: float = 25,
        is_only_extrema_region: bool = False,
    ) -> Self:
        """Check ``extrema`` and find the time step, row and column of every extremum.

        Finding them is the only computation, as the length of every composite depends on their number. It reads
        ``extrema["local_extrema"]`` once. Without region masking, the composites do not depend on ``extrema`` after
        that. With ``is_only_extrema_region=True``, persist ``extrema`` beforehand if it is expensive to compute, as it
        is otherwise computed again when a composite is.

        Args:
            extrema (xr.Dataset): Extrema, as described in :func:`composite_about_extrema`.
            interpolation (CompositeInterpolation): Interpolation used to map the data onto the km grid. It has no
                default, as the functions built on this class default to different interpolations.
            time_dim_name (str): Name of the time dimension. Defaults to ``"time"``.
            lat_dim_name (str): Name of the latitude dimension. Defaults to ``"latitude"``.
            lon_dim_name (str): Name of the longitude dimension. Defaults to ``"longitude"``.
            max_km_extent (float): Half-width of the km grid. Defaults to ``2000``.
            grid_km_spacing (float): Spacing of the km grid. Defaults to ``25``.
            is_only_extrema_region (bool): Whether each extremum is composited over its own region only, see
                :func:`composite_about_extrema`. Defaults to ``False``.

        Returns:
            ExtremaCompositor: Compositor about the extrema.

        Raises:
            ValueError: If ``extrema`` lacks a variable, dimension or coordinate, see :func:`composite_about_extrema`.
            ValueError: If ``max_km_extent`` or ``grid_km_spacing`` is not finite and positive, or ``max_km_extent``
                is not a whole multiple of ``grid_km_spacing``.
            ValueError: If ``extrema["local_extrema"]`` has no extremum at all.
        """
        _check_extrema(
            extrema,
            time_dim_name=time_dim_name,
            lat_dim_name=lat_dim_name,
            lon_dim_name=lon_dim_name,
            is_only_extrema_region=is_only_extrema_region,
        )
        # Built before the extrema are counted, so a bad grid fails before anything is computed
        km_coords = _km_grid(max_km_extent, grid_km_spacing)
        spatial_dims: list[str] = [lat_dim_name, lon_dim_name]
        step_dims: list[str] = [time_dim_name, *spatial_dims]
        # Any nonzero value is an extremum. Cast before finding them, so a value above one is still one extremum
        centre_mask: np.ndarray | da.Array = extrema["local_extrema"].astype(bool).transpose(*step_dims).data

        # The one eager computation, as the length of the output depends on it. Both give the centres in row-major
        # order (step, then row, then column), which is the order of the output
        centres: np.ndarray = (
            da.argwhere(centre_mask).compute() if isinstance(centre_mask, da.Array) else np.argwhere(centre_mask)
        )
        extrema_per_step: np.ndarray = np.bincount(centres[:, 0], minlength=extrema.sizes[time_dim_name])
        has_extrema: np.ndarray = extrema_per_step > 0
        if not has_extrema.any():
            raise ValueError("Expected local_extrema of extrema to contain at least one extremum")

        # Only the steps with extrema are relevant
        centres, extrema_per_step, step_times = _keep_relevant_steps(
            centres, extrema_per_step, extrema[time_dim_name].to_numpy(), has_extrema
        )

        filtered: da.Array | None = (
            _as_dask_backed(extrema["extrema_filtered"]).isel({time_dim_name: has_extrema}).transpose(*step_dims).data
            if is_only_extrema_region
            else None
        )
        lons: np.ndarray = extrema[lon_dim_name].to_numpy()
        return cls(
            interpolation=CompositeInterpolation(interpolation),
            max_km_extent=max_km_extent,
            grid_km_spacing=grid_km_spacing,
            is_only_extrema_region=is_only_extrema_region,
            time_dim_name=time_dim_name,
            lat_dim_name=lat_dim_name,
            lon_dim_name=lon_dim_name,
            extrema_per_step=extrema_per_step,
            step_times=step_times,
            _centres=centres,
            _filtered=filtered,
            _lats=extrema[lat_dim_name].to_numpy(),
            _lons=lons,
            _km_coords=km_coords,
            _is_lon_periodic=is_periodic_longitude(lons),
        )

    @property
    def n_extrema(self) -> int:
        """Total number of extrema, which is the length of every composite."""
        return int(self.extrema_per_step.sum())

    def for_times(self, times: xr.DataArray) -> Self:
        """Narrow the compositor to the extrema at the time steps in ``times``. Computes nothing about the extrema.

        Keeps only the time steps of :attr:`step_times` whose time is in ``times``, in the compositor's order rather
        than the order of ``times``, so the result equals a compositor built from ``extrema`` at the kept time steps,
        in their original order. The extrema are not found again. Use it to composite, or sum counts, about the
        extrema at some of the time steps, for example when the target covers fewer time steps than the extrema. The
        compositor it is called on is not changed.

        Times in ``times`` that are not in :attr:`step_times` are ignored, unlike with ``.sel``. The compositor
        cannot tell a time step without extrema, dropped when it was built, from a time that was never in
        ``extrema``, so ignoring both is the only consistent rule.

        Args:
            times (xr.DataArray): Time labels to keep, typically the time coordinate of the target. Only its values
                are used. They are read eagerly, because the kept time steps decide the sizes of the narrowed arrays,
                so which steps to keep must be known in memory. Reading them computes ``times`` only, never
                ``extrema``. Pass in-memory labels such as a time coordinate; a dask-backed ``times`` is computed
                once. Its dtype must be of the same kind as :attr:`step_times` (``datetime64`` of any precision
                matches ``datetime64``). Note that object arrays of strings and cftime objects are both of kind
                ``"O"``, so they are not told apart here. Numpy string arrays are of kind ``"U"`` and are rejected
                against ``datetime64`` time steps.

        Returns:
            ExtremaCompositor: New compositor with the same settings and only the extrema at the kept time steps.

        Raises:
            ValueError: If ``times`` is not of the same dtype kind as :attr:`step_times`.
            ValueError: If none of the time steps with extrema is in ``times``. A loop over time windows that may
                hold no extrema must catch this.

        Example:
            >>> lows = ExtremaCompositor.from_extrema(
            ...     extrema, interpolation=CompositeInterpolation.BILINEAR
            ... )  # doctest: +SKIP
            >>> sums_shifted_backwards = lows.for_times(counts_shifted_backwards.time).sum_counts(
            ...     counts_shifted_backwards
            ... )  # doctest: +SKIP
        """
        if times.dtype.kind != self.step_times.dtype.kind:
            raise ValueError(
                f"Expected times of the same kind as the time steps of the extrema ({self.step_times.dtype}), "
                f"got {times.dtype}"
            )
        is_within_times: np.ndarray = xr.DataArray(self.step_times, dims=self.time_dim_name).isin(times).to_numpy()
        if not is_within_times.any():
            raise ValueError("Expected times to contain at least one time step with extrema")

        centres, extrema_per_step, step_times = _keep_relevant_steps(
            self._centres, self.extrema_per_step, self.step_times, is_within_times
        )
        return dataclasses.replace(
            self,
            extrema_per_step=extrema_per_step,
            step_times=step_times,
            _centres=centres,
            # Slicing with a numpy mask stays lazy and keeps the parent's chunk tasks
            _filtered=None if self._filtered is None else self._filtered[is_within_times],
        )

    @overload
    def __call__(
        self, target_data: xr.DataArray, *, vert_dim_name: str | None = None, num_extrema_dim: str = "n_extrema"
    ) -> xr.DataArray: ...

    @overload
    def __call__(
        self, target_data: xr.Dataset, *, vert_dim_name: str | None = None, num_extrema_dim: str = "n_extrema"
    ) -> xr.Dataset: ...

    def __call__(
        self,
        target_data: xr.DataArray | xr.Dataset,
        *,
        vert_dim_name: str | None = None,
        num_extrema_dim: str = "n_extrema",
    ) -> xr.DataArray | xr.Dataset:
        """Composite ``target_data`` about each extremum. Computes nothing.

        Args:
            target_data (xr.DataArray | xr.Dataset): Field to composite, as described in
                :func:`composite_about_extrema`. Only the time steps in :attr:`step_times` must be in it.
            vert_dim_name (str, optional): Name of the vertical dimension in ``target_data``, if it has one.
                Defaults to ``None``.
            num_extrema_dim (str): Name of the output dimension that indexes individual extrema.
                Defaults to ``"n_extrema"``.

        Returns:
            xr.DataArray | xr.Dataset: Lazy composite, see :func:`composite_about_extrema`.

        Raises:
            ValueError: If ``target_data`` lacks a dimension, a time step in :attr:`step_times`, or has duplicate
                times or a different latitude or longitude coordinate, see :func:`composite_about_extrema`.
            ValueError: If ``target_data`` is an :class:`xarray.Dataset` whose data variables have different
                dimensions.
        """
        time_dim_name = self.time_dim_name
        _check_target(
            target_data,
            extrema_times=self.step_times,
            lats=self._lats,
            lons=self._lons,
            time_dim_name=time_dim_name,
            lat_dim_name=self.lat_dim_name,
            lon_dim_name=self.lon_dim_name,
            vert_dim_name=vert_dim_name,
        )
        step_dims: list[str] = [time_dim_name, self.lat_dim_name, self.lon_dim_name]

        # Only the time steps with extrema are read
        target_data = target_data.sel({time_dim_name: self.step_times})
        is_dataset: bool = isinstance(target_data, xr.Dataset)
        target_array: xr.DataArray = (
            _stack_data_variables(target_data, self._STACK_TMP_DIM) if is_dataset else target_data
        )

        # Dims after (lat, lon) that share one centre, so are re-projected together
        shared_dims: list[str] = []
        if vert_dim_name is not None:
            shared_dims.append(vert_dim_name)
        if is_dataset:
            shared_dims.append(self._STACK_TMP_DIM)
        field: xr.DataArray = target_array.transpose(*step_dims, *shared_dims)

        output_dtype: np.dtype = _composite_output_dtype(target_array.dtype)
        composite_block = functools.partial(
            _composite_block_about_extrema,
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
            interpolation=self.interpolation,
            is_lon_periodic=self._is_lon_periodic,
            out_dtype=output_dtype,
        )

        composited: da.Array = _composite_extrema_per_time_chunk(
            composite_block,
            field.data,
            self._centres,
            self._lats,
            self._lons,
            self._filtered,
            extrema_per_step=self.extrema_per_step,
            n_km=self._km_coords.size,
            out_dtype=output_dtype,
        )

        coords = {
            num_extrema_dim: np.arange(self.n_extrema),
            time_dim_name: (num_extrema_dim, np.repeat(self.step_times, self.extrema_per_step)),
            "y_km": self._km_coords,
            "x_km": self._km_coords,
        }
        # The vertical levels and, for a Dataset, the variable names, which become the data variables again below
        coords |= {dim: target_array[dim] for dim in shared_dims}
        composited_data = xr.DataArray(
            composited, dims=(num_extrema_dim, "y_km", "x_km", *shared_dims), coords=coords
        ).transpose(num_extrema_dim, *shared_dims, "y_km", "x_km")
        return composited_data.to_dataset(dim=self._STACK_TMP_DIM) if is_dataset else composited_data

    def sum_counts(self, counts: xr.Dataset, *, vert_dim_name: str | None = None) -> xr.Dataset:
        """Composite gridded counts about every extremum, then sum over the extrema. Computes nothing.

        As :func:`sum_counts_about_extrema`, but the interpolation, km grid, dimension names and region flag are the
        compositor's. Sums built from one compositor are therefore composited the same way, so are comparable by
        construction. Sums from different compositors should be compared with ``xr.align(a, b, join="exact")`` or by
        checking their recorded attributes, because plain arithmetic between sums on different km grids silently
        trims them to the points they share.

        Args:
            counts (xarray.Dataset): Gridded counts, as described in :func:`sum_counts_about_extrema`. Only the time
                steps in :attr:`step_times` must be in it. May be dask-backed. Not modified.
            vert_dim_name (str | None): Name of the vertical dim of ``counts``, if it has one. Defaults to ``None``.

        Returns:
            xarray.Dataset: Lazy sums, see :func:`sum_counts_about_extrema`. Its attributes ``max_km_extent``,
            ``grid_km_spacing``, ``interpolation`` and ``is_only_extrema_region`` record the compositor's settings.

        Raises:
            ValueError: If ``counts`` has no variable with the grid's dims, if those variables have a dim that is not
                one of the grid's (e.g. a level dim without ``vert_dim_name``), or as :meth:`__call__`.
        """
        grid_variables = _select_grid_variables(
            counts, _grid_dims(self.time_dim_name, self.lat_dim_name, self.lon_dim_name, vert_dim_name)
        )
        # float32, not float64: the composite stacks the variables, so float64 would double the memory of each
        gridded = counts[grid_variables].astype(np.float32)

        # Only exists until the sum below removes it
        extrema_dim = "n_extrema"
        composited = self(gridded, vert_dim_name=vert_dim_name, num_extrema_dim=extrema_dim)
        # float64, so summing thousands of float32 composites doesn't lose precision
        summed = composited.sum(extrema_dim, dtype=np.float64, skipna=True)
        n_centres = composited[N_OBS].notnull().sum(extrema_dim)
        return summed.assign({N_CENTRES: n_centres}).assign_attrs(
            max_km_extent=self.max_km_extent,
            grid_km_spacing=self.grid_km_spacing,
            interpolation=self.interpolation,
            is_only_extrema_region=bool(self.is_only_extrema_region),
        )


def _check_extrema(
    extrema: xr.Dataset,
    *,
    time_dim_name: str,
    lat_dim_name: str,
    lon_dim_name: str,
    is_only_extrema_region: bool,
) -> None:
    """Check that ``extrema`` has the variables, dimensions and time coordinate :func:`composite_about_extrema` needs.

    Only looks at names and dimensions, so nothing is computed.

    Raises:
        ValueError: See :func:`composite_about_extrema`.
    """
    if "local_extrema" not in extrema.data_vars:
        raise ValueError(
            "Expected extrema to have the variable 'local_extrema', as returned by identify_circular_extrema"
        )
    if is_only_extrema_region and "extrema_filtered" not in extrema.data_vars:
        raise ValueError(
            "Expected extrema to have the variable 'extrema_filtered' when is_only_extrema_region is True, as "
            "returned by identify_circular_extrema"
        )

    expected_dims = {time_dim_name, lat_dim_name, lon_dim_name}
    for name in ("local_extrema", "extrema_filtered") if is_only_extrema_region else ("local_extrema",):
        mask_dims = {str(dim) for dim in extrema[name].dims}
        if mask_dims != expected_dims:
            raise ValueError(
                f"Expected {name} of extrema to have exactly the dimensions {sorted(expected_dims)}, got "
                f"{sorted(mask_dims)}. Extrema per vertical level are not supported"
            )

    if time_dim_name not in extrema.coords:
        raise ValueError(f"Expected extrema to have a '{time_dim_name}' coordinate")


def _check_target(
    target_data: xr.DataArray | xr.Dataset,
    *,
    extrema_times: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    time_dim_name: str,
    lat_dim_name: str,
    lon_dim_name: str,
    vert_dim_name: str | None,
) -> None:
    """Check that ``target_data`` has the dimensions and coordinates needed to composite it about the extrema.

    Only looks at names and coordinates, so nothing is computed. The check that every data variable of a Dataset has
    the same dimensions is made by :func:`_stack_data_variables`.

    Args:
        target_data (xr.DataArray | xr.Dataset): Field to composite.
        extrema_times (np.ndarray): Time steps of the extrema, each of which must be in ``target_data``.
        lats (np.ndarray): Latitude coordinate of the extrema.
        lons (np.ndarray): Longitude coordinate of the extrema.
        time_dim_name (str): Name of the time dimension.
        lat_dim_name (str): Name of the latitude dimension.
        lon_dim_name (str): Name of the longitude dimension.
        vert_dim_name (str | None): Name of the vertical dimension, if ``target_data`` must have one.

    Raises:
        ValueError: See :func:`composite_about_extrema`.
    """
    expected_dims = {time_dim_name, lat_dim_name, lon_dim_name}
    if missing_dims := expected_dims.difference(target_data.dims):
        raise ValueError(f"Expected target_data to have the dimensions {sorted(missing_dims)}")
    if vert_dim_name is not None and vert_dim_name not in target_data.dims:
        raise ValueError(f"Expected '{vert_dim_name}' to be a dimension of target_data")

    if not np.isin(extrema_times, target_data[time_dim_name].to_numpy()).all():
        raise ValueError(f"Expected every '{time_dim_name}' step of extrema to be a '{time_dim_name}' of target_data")
    # Selecting the steps with extrema would repeat a row, so the output would not match the count of extrema
    target_time_index = target_data.indexes.get(time_dim_name)
    if target_time_index is not None and target_time_index.has_duplicates:
        raise ValueError(f"Expected the '{time_dim_name}' coordinate of target_data to have no duplicate values")

    # A centre's pixel must be the same place in both, so the grids must be identical, not only overlap
    for dim, extrema_coord in ((lat_dim_name, lats), (lon_dim_name, lons)):
        if not np.array_equal(extrema_coord, target_data[dim].to_numpy()):
            raise ValueError(
                f"Expected the '{dim}' coordinate of extrema to be the same as that of target_data. Composite on the "
                "grid the extrema were identified on"
            )


def _stack_data_variables(dataset: xr.Dataset, dim: str) -> xr.DataArray:
    """Stack the data variables of a dataset along a new dimension ``dim``, promoting them to a common dtype.

    Args:
        dataset (xr.Dataset): Dataset whose data variables are stacked.
        dim (str): Name of the new dimension, e.g. ``ExtremaCompositor._STACK_TMP_DIM``. Its coordinate holds the
            names of the data variables.

    Raises:
        ValueError: If the data variables do not all have the same dimensions.
    """
    dims_of_variables: dict[str, set[str]] = {
        str(name): {str(variable_dim) for variable_dim in variable.dims} for name, variable in dataset.data_vars.items()
    }
    if len({frozenset(dims) for dims in dims_of_variables.values()}) > 1:
        raise ValueError(
            "Expected every data variable of target_data to have the same dimensions, so that they can be composited "
            f"together. Composite the variables separately instead. Got {dims_of_variables}"
        )
    return dataset.to_dataarray(dim=dim)


def _coordinate_as_dask(values: np.ndarray) -> da.Array:
    """Wrap a 1D coordinate as a single chunk dask array, so the graph stores it once instead of once per task."""
    # dask types `chunks` as str only
    return da.from_array(values, chunks=-1)  # pyright: ignore[reportArgumentType]


def _composite_extrema_per_time_chunk(
    composite_block: "Callable[..., np.ndarray]",
    field: np.ndarray | da.Array,
    centres: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    filtered: np.ndarray | da.Array | None,
    *,
    extrema_per_step: np.ndarray,
    n_km: int,
    out_dtype: np.dtype,
) -> da.Array:
    """Apply ``composite_block`` to each time chunk of ``field``, with one task per time chunk.

    Numpy inputs are wrapped as dask arrays here, so they are copied into the graph once. The centres are split into
    one block per time chunk of ``field``, with each step made relative to the start of its chunk, and block *i* of
    the centres is paired with time chunk *i*. ``filtered`` is rechunked to the time chunks of ``field``.

    Args:
        composite_block: :func:`_composite_block_about_extrema` with its keyword arguments bound.
        field: Shape ``(step, lat, lon, *trailing)``. Every step has at least one extremum.
        centres: Ints, shape ``(extremum, 3)``, the step of ``field``, row and column of each extremum, in row-major
            order.
        lats: Latitude of each row of ``field``.
        lons: Longitude of each column of ``field``.
        filtered: Optional, shape ``(step, lat, lon)``, see :func:`_composite_block_about_extrema`.
        extrema_per_step: Number of extrema in each step.
        n_km: Size of the km grid.
        out_dtype: Dtype of the output.

    Returns:
        dask.array.Array: Shape ``(extremum, n_km, n_km, *trailing)``, rechunked along the extrema with
        ``chunks="auto"``.
    """
    # Only lat, lon and the trailing dims are rechunked, so each time chunk is still read once
    field_data: da.Array = da.asarray(field)
    # dask types `chunks` as str only
    field_data = field_data.rechunk(dict.fromkeys(range(1, field_data.ndim), -1))  # pyright: ignore[reportArgumentType]
    step_chunks: tuple[int, ...] = field_data.chunks[0]
    assert extrema_per_step.size == field_data.shape[0]
    chunk_starts: np.ndarray = np.cumsum((0, *step_chunks[:-1]))
    extrema_per_chunk: np.ndarray = np.add.reduceat(extrema_per_step, chunk_starts)
    assert (extrema_per_chunk > 0).all()
    assert centres.shape == (extrema_per_step.sum(), 3)

    # Each task indexes its own block of steps, so make each centre's step relative to the start of its chunk
    chunk_start_of_step: np.ndarray = np.repeat(chunk_starts, step_chunks)
    centres_in_chunk: np.ndarray = centres.copy()
    centres_in_chunk[:, 0] -= chunk_start_of_step[centres[:, 0]]
    # Named by content, so composites of fields with the same time chunks share these keys
    centre_blocks: da.Array = da.from_array(centres_in_chunk, chunks=(tuple(extrema_per_chunk.tolist()), 3))  # pyright: ignore[reportArgumentType]

    filtered_args = ()
    if filtered is not None:
        filtered_chunks = (step_chunks, -1, -1)
        filtered_args = (da.asarray(filtered, chunks=filtered_chunks).rechunk(filtered_chunks), "tab")

    # Indices of the trailing dims, after those used above
    trailing = "".join(chr(ord("c") + axis) for axis in range(field_data.ndim - 3))
    composited: da.Array = da.blockwise(
        composite_block,
        f"tyx{trailing}",
        field_data,
        f"tab{trailing}",
        # Block i of the centres is paired with time chunk i of the field (align_arrays=False)
        centre_blocks,
        "tz",
        # Dask arrays, so the graph stores each coordinate once instead of once per task
        _coordinate_as_dask(lats),
        "a",
        _coordinate_as_dask(lons),
        "b",
        *filtered_args,
        new_axes={"y": n_km, "x": n_km},
        concatenate=True,
        adjust_chunks={"t": tuple(extrema_per_chunk.tolist())},
        align_arrays=False,
        dtype=out_dtype,
        meta=np.empty((0,) * field_data.ndim, dtype=out_dtype),
    )
    # dask types `chunks` as str only
    return composited.rechunk({0: "auto", **dict.fromkeys(range(1, composited.ndim), -1)})  # pyright: ignore[reportArgumentType]


class _LocationColumn(StrEnum):
    """Columns added to the centres by :class:`DataFramePointCompositor` to describe where their data is located.

    The group dimension is the dimension of the target data whose chunks the centres are grouped by. The other
    dimension is the remaining non-horizontal dimension (i.e. vertical if grouped by time, and time if grouped by
    vertical).
    """

    GROUP_INDEX = "_group_index"
    LOCAL_GROUP_INDEX = "_local_group_index"
    OTHER_INDEX = "_other_index"
    CHUNK_INDEX = "_chunk_index"
    NEAREST_TIME = "_nearest_time"
    NEAREST_VERT = "_nearest_vert"
    SOURCE_PARTITION = "_source_partition"
    SOURCE_ROW = "_source_row"


# The functions below are run by dask on each partition or block. They are module-level, rather than methods, so that
# the tasks do not embed the compositor and its dask arrays


def _locate_centres_in_target(
    centres: "PandasDataFrame",
    *,
    time_column: str,
    vert_column: str | None,
    time_coord: np.ndarray,
    vert_coord: np.ndarray | None,
    is_grouped_by_time: bool,
    group_chunk_edges: np.ndarray,
    time_tolerance: np.timedelta64 | None,
    partition_info: dict | None = None,
) -> "PandasDataFrame":
    """Assign each centre the nearest time step (and vertical level) of the target data and its chunk.

    The chunk is the chunk of the group dimension (time if ``is_grouped_by_time``, otherwise vertical) that contains
    the time step (or vertical level) of the centre. Rows without a valid time, or further than ``time_tolerance``
    from the nearest time step, are dropped. Each row is also tagged with its original partition and position so that
    it has a unique, deterministic sort key. Intended to be called on each partition via
    :meth:`dask.dataframe.DataFrame.map_partitions`.
    """
    # Time column has been normalised to naive UTC in _TargetGrid.locate_centres()
    centre_times: np.ndarray = centres[time_column].to_numpy()
    time_index = nearest_index(time_coord, centre_times)

    if vert_column is not None and vert_coord is not None:
        vert_index = nearest_index(vert_coord, centres[vert_column].to_numpy(dtype=float))
        nearest_vert = vert_coord[vert_index]
    else:
        vert_index = np.zeros(time_index.shape, dtype=np.intp)
        nearest_vert = np.full(time_index.shape, np.nan)

    group_index, other_index = (time_index, vert_index) if is_grouped_by_time else (vert_index, time_index)
    chunk_index = np.searchsorted(group_chunk_edges, group_index, side="right") - 1

    is_valid = ~np.isnat(centre_times)
    if time_tolerance is not None:
        is_valid &= np.abs(time_coord[time_index] - centre_times) <= time_tolerance

    return centres.assign(
        **{
            _LocationColumn.GROUP_INDEX: group_index.astype(np.intp),
            _LocationColumn.LOCAL_GROUP_INDEX: (group_index - group_chunk_edges[chunk_index]).astype(np.intp),
            _LocationColumn.OTHER_INDEX: other_index.astype(np.intp),
            _LocationColumn.CHUNK_INDEX: chunk_index.astype(np.intp),
            _LocationColumn.NEAREST_TIME: time_coord[time_index],
            _LocationColumn.NEAREST_VERT: nearest_vert,
            _LocationColumn.SOURCE_PARTITION: np.intp(partition_info["number"] if partition_info is not None else 0),
            _LocationColumn.SOURCE_ROW: np.arange(len(centres), dtype=np.intp),
        }
    )[is_valid]


def _sort_partition_deterministically(partition: "PandasDataFrame") -> "PandasDataFrame":
    """Sort a partition by its index then by the unique source tags.

    Rows sharing the same group index can otherwise come out of a shuffle in a different order each time it is
    evaluated. As dask pushes column projections below the shuffle, each column extracted from the shuffled dataframe
    can come from a separate shuffle. Without a total order, the rows of the composite and its coordinates may not
    align.
    """
    return partition.sort_values(
        [_LocationColumn.SOURCE_PARTITION, _LocationColumn.SOURCE_ROW], kind="stable"
    ).sort_index(kind="stable")


def _split_counts_into_blocks(centres_per_chunk: np.ndarray, max_per_block: int) -> tuple[list[int], list[int]]:
    """Split the number of centres per chunk into blocks of at most ``max_per_block`` centres.

    Returns:
        The size of each block and the chunk each block belongs to. Empty chunks are dropped.

    >>> _split_counts_into_blocks(np.array([5, 0, 2]), 2)
    ([2, 2, 1, 2], [0, 0, 0, 2])
    """
    block_sizes: list[int] = []
    block_chunk_index: list[int] = []
    for chunk, count in enumerate[int](centres_per_chunk):
        num_full, remainder = divmod(int(count), max_per_block)
        sizes = [max_per_block] * num_full + ([remainder] if remainder else [])
        block_sizes.extend(sizes)
        block_chunk_index.extend([chunk] * len(sizes))
    return block_sizes, block_chunk_index


def _composite_block_about_rows(
    centres: np.ndarray,
    field_block: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    km_coords: np.ndarray,
    interpolation: CompositeInterpolation,
    lat_lon_buffer: float,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Composite one block of centres against the chunk of the field that contains all of their data.

    Intended to be called via :func:`dask.array.blockwise` within
    :meth:`DataFramePointCompositor._composite_centre_blocks`.

    Args:
        centres: Array of shape ``(n_centres, 4)`` whose columns are the centre latitude, centre longitude, index
            along the group dimension within ``field_block`` and index along the other dimension.
        field_block: Array of shape ``(group, other, lat, lon)``, i.e. one chunk of the group dimension (time or
            vertical) and all of the other non-horizontal dimension (vertical or time).
        lats: 1D latitude coordinate of ``field_block``.
        lons: 1D longitude coordinate of ``field_block``.
        km_coords: 1D km coordinates of the output grid along x and y.
        interpolation: Interpolation scheme.
        lat_lon_buffer: Only used by :attr:`CompositeInterpolation.GRIDDATA`.
        out_dtype: dtype of the output.

    Returns:
        numpy.ndarray: Array of shape ``(n_centres, n_km, n_km)``.
    """
    n_km = km_coords.size
    is_lon_periodic = is_periodic_longitude(lons)
    group_indices = centres[:, 2].astype(np.intp)
    other_indices = centres[:, 3].astype(np.intp)

    result = np.empty((centres.shape[0], n_km, n_km), dtype=out_dtype)
    for i, (centre_lat, centre_lon, group_index, other_index) in enumerate[tuple[int, int, int, int]](
        zip(centres[:, 0], centres[:, 1], group_indices, other_indices, strict=True)
    ):
        result[i] = _project_with_interpolation(
            field_block[group_index, other_index],
            km_coords,
            float(centre_lat),
            float(centre_lon),
            lats,
            lons,
            interpolation=interpolation,
            is_lon_periodic=is_lon_periodic,
            lat_lon_buffer=lat_lon_buffer,
        )
    return result


@dataclasses.dataclass(frozen=True, eq=False)
class _TargetGrid:
    """Dimensions, coordinates and chunks of the fields composited by :class:`DataFramePointCompositor`.

    Only describes the grid, not the values on it, so the same grid is shared by every field composited about the same
    centres.
    """

    time_dim_name: str
    lat_dim_name: str
    lon_dim_name: str
    vert_dim_name: str | None
    group_dim_name: str
    time_coord: np.ndarray
    vert_coord: np.ndarray | None
    lats: np.ndarray
    lons: np.ndarray
    group_chunks: tuple[int, ...]

    @classmethod
    def from_template(
        cls,
        template: xr.DataArray | xr.Dataset,
        *,
        time_dim_name: str,
        lat_dim_name: str,
        lon_dim_name: str,
        vert_dim_name: str | None,
        group_dim_name: str | None,
    ) -> "_TargetGrid":
        """Read the grid of ``template``, see :func:`composite_about_rows` for the errors raised."""
        spatial_dims = {lat_dim_name, lon_dim_name}
        if group_dim_name is None:
            group_dim_name = time_dim_name
        if group_dim_name not in template.dims:
            raise ValueError(f"Expected group_dim_name '{group_dim_name}' to be a dimension of target_data")
        if group_dim_name in spatial_dims:
            raise ValueError(f"Cannot group by the horizontal dimension '{group_dim_name}'")
        if group_dim_name not in {time_dim_name, vert_dim_name}:
            raise ValueError(
                f"Expected group_dim_name '{group_dim_name}' to be either time_dim_name '{time_dim_name}' or "
                f"vert_dim_name '{vert_dim_name}'"
            )

        expected_dims: set[str | None] = {time_dim_name, *spatial_dims, vert_dim_name} - {None}
        if set(template.dims) != expected_dims:
            raise ValueError(f"Expected target_data to have dimensions {expected_dims}, got {template.dims}")

        return cls(
            time_dim_name=time_dim_name,
            lat_dim_name=lat_dim_name,
            lon_dim_name=lon_dim_name,
            vert_dim_name=vert_dim_name,
            group_dim_name=group_dim_name,
            time_coord=template[time_dim_name].to_numpy(),
            vert_coord=template[vert_dim_name].to_numpy() if vert_dim_name is not None else None,
            lats=template[lat_dim_name].to_numpy(),
            lons=template[lon_dim_name].to_numpy(),
            group_chunks=template.chunksizes.get(group_dim_name, (template.sizes[group_dim_name],)),
        )

    @property
    def is_grouped_by_time(self) -> bool:
        return self.group_dim_name == self.time_dim_name

    @property
    def other_dim_name(self) -> str:
        """Remaining non-horizontal dimension, which is a placeholder if there is no vertical dimension."""
        return self.time_dim_name if not self.is_grouped_by_time else (self.vert_dim_name or "_vertical")

    @property
    def group_chunk_edges(self) -> np.ndarray:
        return np.cumsum((0, *self.group_chunks))

    def check_matches(self, field: xr.DataArray) -> None:
        """Raise a ``ValueError`` if ``field`` is not on this grid."""
        expected_dims: set[str | None] = {
            self.time_dim_name,
            self.lat_dim_name,
            self.lon_dim_name,
            self.vert_dim_name,
        } - {None}
        if set(field.dims) != expected_dims:
            raise ValueError(f"Expected target_data to have dimensions {expected_dims}, got {field.dims}")

        # The centres were located using these coordinates, so they must be the same for the indices to be valid
        for dim_name, coord in (
            (self.time_dim_name, self.time_coord),
            (self.vert_dim_name, self.vert_coord),
            (self.lat_dim_name, self.lats),
            (self.lon_dim_name, self.lons),
        ):
            if dim_name is not None and coord is not None and not np.array_equal(field[dim_name].to_numpy(), coord):
                raise ValueError(f"Coordinate '{dim_name}' of target_data differs from the one it was set up with")

    def to_group_major(self, field: xr.DataArray) -> da.Array:
        """Lay out ``field`` as ``(group, other, lat, lon)``, chunked only along the group dimension.

        The group dimension is chunked by ``group_chunks``, which is a no-op if ``field`` is already chunked that way.
        The other dimension is added as a placeholder of size 1 if it is not in ``field``.
        """
        spatial_dims = [self.lat_dim_name, self.lon_dim_name]
        if self.other_dim_name not in field.dims:
            field = field.expand_dims(self.other_dim_name)
        field = field.transpose(self.group_dim_name, self.other_dim_name, *spatial_dims)
        return field.chunk(
            {self.group_dim_name: self.group_chunks, **dict.fromkeys([self.other_dim_name, *spatial_dims], -1)}
        ).data

    def locate_centres(
        self,
        centres: dd.DataFrame,
        *,
        time_column: str,
        vert_column: str | None,
        time_tolerance: np.timedelta64 | None,
    ) -> dd.DataFrame:
        """Annotate each centre with the location of its data on this grid, see :func:`_locate_centres_in_target`."""
        # Normalise to naive UTC so that it can be compared with the (naive) time coordinate of the xr.DataArray. Naive
        # times are assumed to already be in UTC
        centres = centres.assign(**{time_column: dd.to_datetime(centres[time_column], utc=True).dt.tz_convert(None)})
        locate_centres_partial = functools.partial(
            _locate_centres_in_target,
            time_column=time_column,
            vert_column=vert_column,
            vert_coord=self.vert_coord,
            is_grouped_by_time=self.is_grouped_by_time,
            time_tolerance=time_tolerance,
        )
        return centres.map_partitions(
            locate_centres_partial,
            time_coord=delayed(self.time_coord, pure=True),
            group_chunk_edges=delayed(self.group_chunk_edges, pure=True),
            meta=locate_centres_partial(
                make_meta(centres, parent_meta=centres),
                time_coord=self.time_coord,
                group_chunk_edges=self.group_chunk_edges,
            ),
        )

    def group_by_chunk(self, located: dd.DataFrame) -> tuple[dd.DataFrame, np.ndarray]:
        """Shuffle the located centres such that partition ``i`` contains exactly the centres whose data is in chunk
        ``i``.

        Returns:
            The shuffled centres and the number of centres in each chunk.

        Raises:
            ValueError: If there are no centres.
        """
        group_chunk_edges = self.group_chunk_edges
        num_group_chunks = len(self.group_chunks)
        # Number of centres in each chunk. Required to know the shape of the output. Counted before the shuffle below
        # so that the shuffle is only evaluated once (by the composite)
        counts_per_chunk: np.ndarray = da.bincount(
            located[_LocationColumn.CHUNK_INDEX].to_dask_array(), minlength=num_group_chunks
        ).compute()
        if counts_per_chunk.sum() == 0:
            raise ValueError("There are no centres within the time range of target_data")

        by_chunk: dd.DataFrame = located.set_index(
            _LocationColumn.GROUP_INDEX,
            divisions=[*group_chunk_edges[:-1].tolist(), int(group_chunk_edges[-1]) - 1],
            sorted=False,
        ).map_partitions(_sort_partition_deterministically)
        assert by_chunk.npartitions == num_group_chunks
        return by_chunk, counts_per_chunk


@dataclasses.dataclass(frozen=True, eq=False)
class DataFramePointCompositor:
    """Composite fields on a common grid about the centres stored in a :class:`dask.dataframe.DataFrame`.

    Build it once with :meth:`from_centres`, which locates, counts and shuffles the centres, then call it on each field
    to composite. Only the interpolation is built for each field. As every composite shares the same (lazy) centre
    arrays, computing the composites together evaluates the shuffle once. See :func:`composite_about_rows` for how
    the compositing works.

    It is callable, so it can be applied to every data variable of a :class:`xarray.Dataset` with
    :meth:`xarray.Dataset.map`.

    Example:
        >>> composite = DataFramePointCompositor.from_centres(
        ...     ds, centres, vert_dim_name="pressure_level", vert_column="level"
        ... )  # doctest: +SKIP
        >>> composites = ds[["temperature", "u_wind"]].map(composite)  # doctest: +SKIP
        >>> geopotential_composite = composite(ds["geopotential"])  # doctest: +SKIP
    """

    _grid: _TargetGrid
    centre_dim_name: str
    _block_sizes: list[int]
    _block_chunk_index: list[int]
    _centre_array: da.Array
    _centre_coords: dict[str, Any]
    _km_coords: np.ndarray
    interpolation: CompositeInterpolation
    lat_lon_buffer: float

    @classmethod
    def from_centres(
        cls,
        template: xr.DataArray | xr.Dataset,
        centres: dd.DataFrame,
        *,
        time_dim_name: str = "time",
        lat_dim_name: str = "latitude",
        lon_dim_name: str = "longitude",
        vert_dim_name: str | None = None,
        group_dim_name: str | None = None,
        time_column: str = "time",
        lat_column: str = "latitude",
        lon_column: str = "longitude",
        vert_column: str | None = None,
        carry_columns: Sequence[str] = (),
        time_tolerance: np.timedelta64 | None = None,
        max_km_extent: float = 2000,
        grid_km_spacing: float = 25,
        interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
        max_centres_per_task: int = 500,
        centre_dim_name: str = N_CENTRES,
        lat_lon_buffer: float = 0.5,
    ) -> "DataFramePointCompositor":
        """Locate and group the centres on the grid of ``template``.

        Takes the same arguments as :func:`composite_about_rows`, with ``template`` in place of ``target_data``.
        Only the dimensions, coordinates and chunks along ``group_dim_name`` of ``template`` are used, not its values.
        The number of centres per chunk is computed.

        Args:
            template (xr.DataArray | xr.Dataset): Has the dimensions, coordinates and chunks of the fields to
                composite. If it is a :class:`xarray.Dataset`, it must be chunked consistently along
                ``group_dim_name``.

        Raises:
            ValueError: See :func:`composite_about_rows`.
        """
        grid = _TargetGrid.from_template(
            template,
            time_dim_name=time_dim_name,
            lat_dim_name=lat_dim_name,
            lon_dim_name=lon_dim_name,
            vert_dim_name=vert_dim_name,
            group_dim_name=group_dim_name,
        )

        if (vert_dim_name is None) != (vert_column is None):
            raise ValueError("vert_dim_name and vert_column must either both be specified or both be None")
        required_columns = {time_column, lat_column, lon_column, *carry_columns, vert_column} - {None}
        if missing_columns := required_columns.difference(centres.columns):
            raise ValueError(f"Columns {missing_columns} are missing from centres")
        if max_centres_per_task <= 0:
            raise ValueError("max_centres_per_task must be positive")
        # Built before the centres are counted, so a bad grid fails before anything is computed
        km_coords = _km_grid(max_km_extent, grid_km_spacing)

        by_chunk, counts_per_chunk = grid.group_by_chunk(
            grid.locate_centres(
                centres, time_column=time_column, vert_column=vert_column, time_tolerance=time_tolerance
            )
        )

        # Further split each partition so that each output block is bounded in size. As the new blocks are a refinement
        # of the partitions, the rechunk does not move centres across chunks
        block_sizes, block_chunk_index = _split_counts_into_blocks(counts_per_chunk, max_centres_per_task)
        column_as_array = functools.partial(
            cls._column_as_array, by_chunk, partition_lengths=counts_per_chunk.tolist(), block_sizes=block_sizes
        )

        centre_coords: dict[str, Any] = {
            time_dim_name: (centre_dim_name, column_as_array(_LocationColumn.NEAREST_TIME)),
            "centre_latitude": (centre_dim_name, column_as_array(lat_column)),
            "centre_longitude": (centre_dim_name, column_as_array(lon_column)),
        }
        if vert_dim_name is not None:
            centre_coords[vert_dim_name] = (centre_dim_name, column_as_array(_LocationColumn.NEAREST_VERT))
        for column in carry_columns:
            centre_coords[column] = (centre_dim_name, column_as_array(column))

        return cls(
            _grid=grid,
            centre_dim_name=centre_dim_name,
            _block_sizes=block_sizes,
            _block_chunk_index=block_chunk_index,
            _centre_array=column_as_array(
                [lat_column, lon_column, _LocationColumn.LOCAL_GROUP_INDEX, _LocationColumn.OTHER_INDEX]
            ).astype(np.float64),
            _centre_coords=centre_coords,
            _km_coords=km_coords,
            interpolation=CompositeInterpolation(interpolation),
            lat_lon_buffer=lat_lon_buffer,
        )

    def __call__(self, field: xr.DataArray) -> xr.DataArray:
        """Composite ``field`` about the centres.

        Args:
            field (xr.DataArray): Field to composite. Must have the same dimensions and the same time, vertical,
                latitude and longitude coordinates as the template. It is rechunked along the group dimension to match
                the template, so chunk it the same way to avoid a rechunk.

        Returns:
            xr.DataArray: See :func:`composite_about_rows`.

        Raises:
            ValueError: If the dimensions or coordinates of ``field`` do not match the template.
        """
        self._grid.check_matches(field)
        out_dtype = _composite_output_dtype(field.dtype)
        return xr.DataArray(
            self._composite_centre_blocks(self._grid.to_group_major(field), out_dtype),
            dims=(self.centre_dim_name, "y_km", "x_km"),
            coords={"y_km": self._km_coords, "x_km": self._km_coords, **self._centre_coords},
            name=field.name if field.name is not None else "composite",
            attrs=field.attrs,
        )

    def _composite_centre_blocks(self, field_data: da.Array, out_dtype: np.dtype) -> da.Array:
        """Composite each block of centres against the chunk of ``field_data`` given by ``_block_chunk_index``.

        Returns:
            dask.array.Array: Array of shape ``(n_centres, n_km, n_km)`` chunked by ``_block_sizes``.
        """
        n_km = self._km_coords.size
        # Chunk that matches each block of centres. The blocks are references to the existing chunks
        field_per_block: da.Array = da.concatenate(
            [field_data.blocks[chunk] for chunk in self._block_chunk_index],  # pyright: ignore[reportAttributeAccessIssue]
            axis=0,
        )

        # Block i of _centre_array is paired with block i of field_per_block (align_arrays=False). The lat/lon coords
        # are dask arrays so that they are stored in the graph once instead of being embedded in every task
        return da.blockwise(
            _composite_block_about_rows,
            "cyx",
            self._centre_array,
            "ck",
            field_per_block,
            "czab",
            _coordinate_as_dask(self._grid.lats),
            "a",
            _coordinate_as_dask(self._grid.lons),
            "b",
            new_axes={"y": n_km, "x": n_km},
            adjust_chunks={"c": tuple(self._block_sizes)},
            align_arrays=False,
            concatenate=True,
            dtype=out_dtype,
            meta=np.empty((0, 0, 0), dtype=out_dtype),
            km_coords=self._km_coords,
            interpolation=self.interpolation,
            lat_lon_buffer=self.lat_lon_buffer,
            out_dtype=out_dtype,
        )

    @staticmethod
    def _column_as_array(
        by_chunk: dd.DataFrame, columns: str | list[str], *, partition_lengths: list[int], block_sizes: list[int]
    ) -> da.Array:
        """Extract column(s) of ``by_chunk`` as a dask array, rechunked to match ``block_sizes``."""
        array: da.Array = by_chunk[columns].to_dask_array(lengths=partition_lengths)
        return array.rechunk({0: tuple(block_sizes), 1: -1} if array.ndim == 2 else {0: tuple(block_sizes)})  # pyright: ignore[reportArgumentType] # noqa: PLR2004


def composite_about_rows(
    target_data: xr.DataArray,
    centres: dd.DataFrame,
    *,
    time_dim_name: str = "time",
    lat_dim_name: str = "latitude",
    lon_dim_name: str = "longitude",
    vert_dim_name: str | None = None,
    group_dim_name: str | None = None,
    time_column: str = "time",
    lat_column: str = "latitude",
    lon_column: str = "longitude",
    vert_column: str | None = None,
    carry_columns: Sequence[str] = (),
    time_tolerance: np.timedelta64 | None = None,
    max_km_extent: float = 2000,
    grid_km_spacing: float = 25,
    interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
    max_centres_per_task: int = 500,
    centre_dim_name: str = N_CENTRES,
    lat_lon_buffer: float = 0.5,
) -> xr.DataArray:
    """Composite a geophysical field onto a common km-scale grid centred on each row of a dataframe.

    This is the counterpart of :func:`composite_about_extrema` for when the centres are arbitrary points (e.g.
    observations) stored in a :class:`dask.dataframe.DataFrame` rather than extrema on the grid of ``target_data``.
    For each centre, the nearest time step (and, if ``vert_dim_name`` is given, nearest vertical level) of
    ``target_data`` is re-projected onto a regular Cartesian grid (in km) centred on that point using a WGS-84
    orthographic projection.

    Rather than expanding ``target_data`` to have one slice per centre, the centres are grouped by the chunks of
    ``target_data`` along ``group_dim_name`` (time by default, or the vertical dimension). The centres are shuffled
    so that partition ``i`` of the dataframe contains exactly the centres whose nearest time step (or vertical level)
    lies in chunk ``i`` of ``target_data``. Each output block is computed by a single task that depends only on its
    block of centres and the one matching chunk, which keeps the graph small: every task refers to existing chunks by
    key and no data is duplicated or embedded in the graph.

    Note:
        The only computation triggered is the number of centres per chunk, an integer per chunk, which is needed for
        the shape of the output. Persist ``centres`` beforehand if it is expensive to compute.

        The centres in the output are sorted by their index along ``group_dim_name``, not in the order of
        ``centres``. Use ``carry_columns`` to keep an identifier.

    Args:
        target_data (xr.DataArray): Geophysical field to composite with dimensions ``time_dim_name``,
            ``lat_dim_name``, ``lon_dim_name`` and optionally ``vert_dim_name``. It should be chunked along
            ``group_dim_name`` only; other dimensions are rechunked to a single chunk.
        centres (dask.dataframe.DataFrame): Centres to composite about. Must contain ``time_column``,
            ``lat_column``, ``lon_column`` (and ``vert_column`` if ``vert_dim_name`` is given) as columns.
        time_dim_name (str): Name of the time dimension in ``target_data``. Defaults to ``"time"``.
        lat_dim_name (str): Name of the latitude dimension in ``target_data``. Defaults to ``"latitude"``.
        lon_dim_name (str): Name of the longitude dimension in ``target_data``. Defaults to ``"longitude"``.
        vert_dim_name (str, optional): Name of the vertical dimension in ``target_data``. The level nearest to the
            centre's ``vert_column`` value is used. Defaults to ``None``.
        group_dim_name (str, optional): Dimension of ``target_data`` whose chunks the centres are grouped by. Must be
            either ``time_dim_name`` or ``vert_dim_name``, as each centre selects a single slice along these. Each
            task loads one chunk along this dimension and all of the other dimensions, so it should be the dimension
            ``target_data`` is chunked along. If ``None``, ``time_dim_name`` is used. Defaults to ``None``.
        time_column (str): Column with the time of each centre. Naive times are assumed to be UTC.
            Defaults to ``"time"``.
        lat_column (str): Column with the latitude of each centre in degrees. Defaults to ``"latitude"``.
        lon_column (str): Column with the longitude of each centre in degrees. Defaults to ``"longitude"``.
        vert_column (str, optional): Column with the vertical position of each centre in the same units as
            ``target_data[vert_dim_name]``. Required if ``vert_dim_name`` is given. Defaults to ``None``.
        carry_columns (Sequence[str]): Additional columns of ``centres`` to attach as coordinates along
            ``centre_dim_name``, e.g. a cluster label. Defaults to ``()``.
        time_tolerance (numpy.timedelta64, optional): Centres further than this from the nearest time step are
            dropped, e.g. ``np.timedelta64(30, "m")``. If ``None``, all centres are kept. Defaults to ``None``.
        max_km_extent (float): Half-width of the output Cartesian grid in kilometres. Defaults to ``2000``.
        grid_km_spacing (float): Spacing between output grid points in kilometres. Defaults to ``25``.
        interpolation (CompositeInterpolation): Interpolation scheme. For a centre at a grid point and time step of
            ``target_data``, the composite matches that of :func:`composite_about_extrema` without
            ``is_only_extrema_region`` when both use the same ``interpolation`` (its default is
            :attr:`CompositeInterpolation.GRIDDATA`) and ``lat_lon_buffer`` is ``0.5``.
            Defaults to :attr:`CompositeInterpolation.BILINEAR`.
        max_centres_per_task (int): Maximum number of centres in a single output block. Bounds the memory of each
            task to roughly ``max_centres_per_task * n_km**2 * 8`` bytes. Defaults to ``500``.
        centre_dim_name (str): Name of the output dimension indexing the centres. Defaults to :data:`N_CENTRES`
            (``"n_centres"``).
        lat_lon_buffer (float): Extra margin in degrees added when subsetting the input lat/lon arrays before
            interpolation, to avoid edge artefacts near the projection boundary. Only used by
            :attr:`CompositeInterpolation.GRIDDATA`. Defaults to ``0.5``.

    Returns:
        xr.DataArray: Dask-backed composited field with dimensions ``(centre_dim_name, y_km, x_km)`` and
        coordinates:

        - ``y_km``, ``x_km`` - symmetric kilometre-coordinate arrays.
        - ``time_dim_name`` - time step of ``target_data`` used for each centre.
        - ``vert_dim_name`` - vertical level of ``target_data`` used for each centre, if applicable.
        - ``centre_latitude``, ``centre_longitude`` - location of each centre.
        - Each of ``carry_columns``.

    Raises:
        ValueError: If ``group_dim_name`` is not a dimension of ``target_data``, is a horizontal dimension, or is
            neither ``time_dim_name`` nor ``vert_dim_name``.
        ValueError: If ``target_data`` does not have exactly the specified dimensions.
        ValueError: If only one of ``vert_dim_name`` and ``vert_column`` is specified.
        ValueError: If a required column is missing from ``centres``.
        ValueError: If there are no centres to composite about.
    """
    return DataFramePointCompositor.from_centres(
        target_data,
        centres,
        time_dim_name=time_dim_name,
        lat_dim_name=lat_dim_name,
        lon_dim_name=lon_dim_name,
        vert_dim_name=vert_dim_name,
        group_dim_name=group_dim_name,
        time_column=time_column,
        lat_column=lat_column,
        lon_column=lon_column,
        vert_column=vert_column,
        carry_columns=carry_columns,
        time_tolerance=time_tolerance,
        max_km_extent=max_km_extent,
        grid_km_spacing=grid_km_spacing,
        interpolation=interpolation,
        max_centres_per_task=max_centres_per_task,
        centre_dim_name=centre_dim_name,
        lat_lon_buffer=lat_lon_buffer,
    )(target_data)


def sum_counts_about_extrema(
    counts: xr.Dataset,
    extrema: xr.Dataset,
    *,
    time_dim_name: str = "time",
    lat_dim_name: str = "latitude",
    lon_dim_name: str = "longitude",
    max_km_extent: float,
    grid_km_spacing: float,
    interpolation: CompositeInterpolation = CompositeInterpolation.BILINEAR,
    is_only_extrema_region: bool = False,
    vert_dim_name: str | None = None,
) -> xr.Dataset:
    """Composite gridded counts about every extremum, then sum over the extrema.

    The variables with the grid's dims (``n_obs`` and each ``n_<event>``; not the scalar ``n_unlocated``) are cast to
    float32 and composited together with :func:`composite_about_extrema`, so every variable shares one projection per
    extremum. The composites are then summed over the extrema in float64, skipping NaN. Only the number of
    extrema per time step is computed, as in :func:`composite_about_extrema`.

    Sums that are to be compared with each other (e.g. a feature and its controls) should all be built here, with the
    same settings, so that they are composited the same way. For the composite of each extremum, call
    :func:`composite_about_extrema` directly. For several sums about the same extrema, use
    :meth:`ExtremaCompositor.sum_counts`, which counts the extrema only once.

    The composited values are per-cell densities, not counts: the interpolation is linear but doesn't conserve totals.
    Ratios (e.g. an event rate) are therefore valid; absolute numbers are "observations per grid cell". With
    ``is_only_extrema_region=True``, each extremum is composited over its own region only. Two extrema whose filtered
    values are equal share one region, so its cells count for both.

    ``n_centres`` is the number of extrema whose composite of ``n_obs`` is finite at each km point:

    - with ``is_only_extrema_region=False``, the extrema whose km grid reaches that point within the data's domain. A
      point with no observations is ``0``, not NaN, so it still counts: zero traffic is data;
    - with ``is_only_extrema_region=True``, the extrema whose own region covers that point, minus a rim
      at the regions' edges where the masked NaNs propagate through the interpolation (about one cell with
      :attr:`CompositeInterpolation.BILINEAR`; with :attr:`CompositeInterpolation.GRIDDATA`, the triangles that touch
      a masked point).

    Memory: the latitude, longitude and vertical dims are rechunked to one chunk each and the time chunks are kept.
    Each task holds ``(1 + number of events) x (time chunk x levels x lat x lon) x 4`` bytes of input, so subset the
    counts to the region of interest before compositing.

    Args:
        counts (xarray.Dataset): Gridded counts on a ``(time_dim_name, [vert_dim_name,] lat_dim_name, lon_dim_name)``
            grid, as returned by :func:`rojak.core.gridding.grid_observations`. May be dask-backed. Not modified.
        extrema (xarray.Dataset): Extrema on the grid of ``counts``, as returned by
            :func:`~rojak.atmosphere.regions.identify_circular_extrema`: ``local_extrema`` and, if
            ``is_only_extrema_region`` is ``True``, ``extrema_filtered``, each with exactly the dims
            ``(time_dim_name, lat_dim_name, lon_dim_name)``. See :func:`composite_about_extrema`.
        time_dim_name (str): Name of the time dim of ``counts`` and ``extrema``. Keyword only. Defaults to
            ``"time"``.
        lat_dim_name (str): Name of the latitude dim. Keyword only. Defaults to ``"latitude"``.
        lon_dim_name (str): Name of the longitude dim. Keyword only. Defaults to ``"longitude"``.
        max_km_extent (float): Half-width of the km grid. Keyword only.
        grid_km_spacing (float): Spacing of the km grid. Keyword only.
        interpolation (CompositeInterpolation): Interpolation onto the km grid. Keyword only. Defaults to
            :attr:`CompositeInterpolation.BILINEAR`.
        is_only_extrema_region (bool): If ``True``, each extremum is composited over its own region only. Keyword
            only. Defaults to ``False``.
        vert_dim_name (str | None): Name of the vertical dim of ``counts``, if it has one. Keyword only.

    Returns:
        xarray.Dataset: Lazy, with dims ``([vert_dim_name,] y_km, x_km)``: the summed ``n_obs`` and
        ``n_<event>`` in float64, and ``n_centres`` as an integer. Its attributes ``max_km_extent``,
        ``grid_km_spacing``, ``interpolation`` and ``is_only_extrema_region`` record the settings, so that sums can be
        checked to have been composited the same way before they are compared.

    Raises:
        ValueError: If ``counts`` has no variable with the grid's dims, if those variables have a dim that is not
            one of the grid's (e.g. a level dim without ``vert_dim_name``), or as :func:`composite_about_extrema`.
    """
    # Checked before the extrema are counted, so bad counts fail before anything is computed
    _select_grid_variables(counts, _grid_dims(time_dim_name, lat_dim_name, lon_dim_name, vert_dim_name))
    compositor = ExtremaCompositor.from_extrema(
        extrema,
        interpolation=interpolation,
        time_dim_name=time_dim_name,
        lat_dim_name=lat_dim_name,
        lon_dim_name=lon_dim_name,
        max_km_extent=max_km_extent,
        grid_km_spacing=grid_km_spacing,
        is_only_extrema_region=is_only_extrema_region,
    )
    return compositor.sum_counts(counts, vert_dim_name=vert_dim_name)


def _grid_dims(time_dim_name: str, lat_dim_name: str, lon_dim_name: str, vert_dim_name: str | None) -> set[str]:
    """Dimensions of the grid of counts."""
    vert_dims: list[str] = [vert_dim_name] if vert_dim_name is not None else []
    return {time_dim_name, lat_dim_name, lon_dim_name, *vert_dims}


def _select_grid_variables(counts: xr.Dataset, grid_dims: set[str]) -> list[str]:
    """Names of the variables of ``counts`` with the grid's dimensions.

    Only looks at names and dimensions, so nothing is computed.

    Raises:
        ValueError: If no variable has the grid's dimensions, or if those variables have another dimension.
    """
    grid_variables = [str(name) for name, variable in counts.data_vars.items() if grid_dims <= set(variable.dims)]
    if not grid_variables:
        raise ValueError(
            f"counts must have at least one variable with the dims {sorted(grid_dims)}, such as the n_obs of "
            f"grid_observations; got the variables {list(counts.data_vars)}"
        )
    extra_dims = {str(dim) for name in grid_variables for dim in counts[name].dims} - grid_dims
    if extra_dims:
        raise ValueError(
            f"counts has the dims {sorted(extra_dims)} besides {sorted(grid_dims)}; pass vert_dim_name if one of them "
            "is the vertical dim, or select along them before compositing"
        )
    return grid_variables
