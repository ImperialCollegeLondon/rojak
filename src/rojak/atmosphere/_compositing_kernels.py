"""Numpy kernels for re-projecting a field onto a km-scale grid centred on a point.

The functions in this module operate on in-memory numpy arrays for a single centre (i.e. a single ``(lat, lon)`` slice).
They contain no dask, xarray or pandas logic, so that they can be called from within dask tasks and
:func:`xarray.apply_ufunc`. The orchestration of these kernels over many centres lives in
:mod:`rojak.atmosphere.compositing`.
"""

import numpy as np
import pyproj
import scipy.interpolate as si


def wrap_longitude_offset(lons: np.ndarray, relative_to: float) -> np.ndarray:
    """Longitude offsets relative to a reference longitude, wrapped to the range ``[-180, 180)``

    Args:
        lons (numpy.ndarray): Longitudes in degrees. Can be in either ``[-180, 180)`` or ``[0, 360)``.
        relative_to (float): Reference longitude in degrees, e.g. the longitude of a centre. Can be in either
            ``[-180, 180)`` or ``[0, 360)``.

    Returns:
        numpy.ndarray: ``lons - relative_to`` wrapped to ``[-180, 180)``, i.e. the signed angular difference in degrees
        of each longitude from ``relative_to``. Positive values are east of ``relative_to``.

    Examples
    --------

    >>> wrap_longitude_offset(np.array([-190.0, -180.0, 0.0, 170.0, 180.0, 350.0]), 0.0)
    array([ 170., -180.,    0.,  170., -180.,  -10.])

    Longitudes either side of the antimeridian are close to a reference longitude of 175 degrees

    >>> wrap_longitude_offset(np.array([170.0, 179.5, -180.0, -175.0]), 175.0)
    array([-5. ,  4.5,  5. , 10. ])

    Longitudes either side of the 0/360 seam are close to a reference longitude of 2 degrees

    >>> wrap_longitude_offset(np.array([355.0, 0.0, 5.0]), 2.0)
    array([-7., -2.,  3.])
    """
    return (lons - relative_to + 180) % 360 - 180


def project_about_centre(
    data_values: np.ndarray,
    km_coords: np.ndarray,
    centre_lat: float,
    centre_lon: float,
    lats: np.ndarray,
    lons: np.ndarray,
    lat_lon_buffer: float,
    n_km: int,
) -> np.ndarray:
    """Re-project a data field onto a km-scale Cartesian grid centred on a given latitude and longitude.

    Constructs a WGS-84 orthographic projection (:class:`pyproj.Proj`) anchored at the centre and interpolates
    ``data_values`` from its native lat/lon grid onto a regular ``(y_km, x_km)`` Cartesian grid using linear
    interpolation via :func:`scipy.interpolate.griddata`. This is the shared implementation used by
    :func:`~rojak.atmosphere.compositing._project_about_centre`.

    Trailing dimensions after ``(lat, lon)`` (e.g. vertical levels) share one triangulation.

    The re-projection pipeline is:

    1. Use the inverse orthographic projection to find which latitudes and longitudes fall within the output grid
       extent (plus ``lat_lon_buffer``). Longitudes are compared as offsets from ``centre_lon`` wrapped to
       ``[-180, 180)`` (see :func:`wrap_longitude_offset`), so that grids crossing the antimeridian or the 0/360 seam
       only select the longitudes near the centre.
    2. Use the forward projection to convert those native lat/lon points to km coordinates.
    3. Discard any points that are not visible from the centre (i.e. on the far side of the globe), as the
       orthographic projection maps them to ``inf`` and :func:`scipy.interpolate.griddata` cannot triangulate them.
    4. Interpolate the remaining native data onto the regular km grid.

    Args:
        data_values (numpy.ndarray): Geophysical field to re-project, of shape ``(lat, lon, *trailing)``.
        km_coords (numpy.ndarray): 1D array of the km coordinates of the output grid, used for both x and y.
        centre_lat (float): Latitude of the centre in degrees.
        centre_lon (float): Longitude of the centre in degrees. Can be in either ``[-180, 180)`` or ``[0, 360)``,
            independent of the convention used by ``lons``.
        lats (numpy.ndarray): 1D array of latitude values in degrees, corresponding to axis 0 of ``data_values``.
        lons (numpy.ndarray): 1D array of longitude values in degrees, corresponding to axis 1 of ``data_values``.
            Can be in either ``[-180, 180)`` or ``[0, 360)``.
        lat_lon_buffer (float): Extra margin in degrees added when subsetting the input lat/lon arrays before
            interpolation, to avoid edge artefacts near the boundary of the output grid.
        n_km (int): Number of points in ``km_coords``.

    Returns:
        numpy.ndarray: Data field interpolated onto the km grid, of shape ``(n_km, n_km, *trailing)`` with the axes
        ordered ``(y_km, x_km, *trailing)``. Points of the km grid that lie outside of the input data (e.g. beyond the
        edge of a regional domain) are ``NaN``. If fewer than 3 visible input points fall within the extent of the km
        grid (e.g. the centre is outside of the domain of the input data), an array filled with ``NaN`` is returned.
    """
    trailing_shape: tuple[int, ...] = data_values.shape[2:]
    # km grid that we want to map the data onto
    x_km_mesh, y_km_mesh = np.meshgrid(km_coords, km_coords)

    # Inverse projection to find what lat/lon indices are within range
    ortho = pyproj.Proj(proj="ortho", lat_0=centre_lat, lon_0=centre_lon, units="km", ellps="WGS84")
    new_lons, new_lats = ortho(x_km_mesh, y_km_mesh, inverse=True)

    lat_mask = (lats >= new_lats.min() - lat_lon_buffer) & (lats <= new_lats.max() + lat_lon_buffer)
    # Longitudes are compared as offsets from the centre, wrapped to [-180, 180). Otherwise, when the grid crosses the
    # antimeridian, the min and max of new_lons are ~-180 and ~180, which selects every longitude. This also makes it
    # independent of whether the longitudes are in [-180, 180) or [0, 360)
    lon_offsets = wrap_longitude_offset(lons, centre_lon)
    new_lon_offsets = wrap_longitude_offset(new_lons, centre_lon)
    lon_mask = (lon_offsets >= new_lon_offsets.min() - lat_lon_buffer) & (
        lon_offsets <= new_lon_offsets.max() + lat_lon_buffer
    )
    lats_within = lats[lat_mask]
    lons_within = lons[lon_mask]

    data_within = data_values[np.ix_(lat_mask, lon_mask)]

    # Forward projection identify what these data points are in km so that scipy.griddata() can use to to interpolate
    # to our desired grid system
    lon_grid, lat_grid = np.meshgrid(lons_within, lats_within)
    x_km_within, y_km_within = ortho(lon_grid, lat_grid)

    # Points on the far side of the globe are not visible in an orthographic projection and are projected to inf.
    # These must be removed as scipy.griddata() (qhull) fails with a QhullError if any of the points are not finite
    is_finite = np.isfinite(x_km_within) & np.isfinite(y_km_within)
    min_points_for_triangulation: int = 3
    if np.count_nonzero(is_finite) < min_points_for_triangulation:
        return np.full((n_km, n_km, *trailing_shape), np.nan)

    # Values are (n_points, *trailing), so griddata triangulates once for every trailing slice
    return si.griddata(
        points=(x_km_within[is_finite], y_km_within[is_finite]),
        values=data_within[is_finite],
        xi=(x_km_mesh.ravel(), y_km_mesh.ravel()),
        method="linear",
    ).reshape(n_km, n_km, *trailing_shape)


def is_periodic_longitude(lons: np.ndarray) -> bool:
    """Whether the longitudes cover the whole globe, such that interpolation should wrap across the seam.

    The meridian gap is the gap from the largest longitude, round the globe, to the smallest longitude, i.e.
    ``360 - (max - min)``. The longitudes are periodic if the seam gap is no larger than the largest spacing between
    adjacent longitudes, i.e. crossing the seam is no different to crossing any other grid cell. This does not
    require the longitudes to be regularly spaced.

    If the seam gap is zero (e.g. ``[0, 360]`` inclusive), the longitudes already cover the seam so they are not
    treated as periodic.

    Args:
        lons (numpy.ndarray): 1D array of longitudes in degrees, in either ``[-180, 180)`` or ``[0, 360)``.

    Returns:
        bool: ``True`` if interpolation should wrap across the seam.

    Examples
    --------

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


def bilinear_about_point(
    data_values: np.ndarray,
    *,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    is_lon_periodic: bool,
) -> np.ndarray:
    """Bilinearly interpolate a ``(lat, lon, *trailing)`` field at the given target lat/lon points.

    Uses :class:`scipy.interpolate.RegularGridInterpolator`. Points outside the domain are ``NaN``. The output has the
    shape of the target points followed by any trailing dimensions of ``data_values``.

    The interpolator is only built on the window covering the targets plus one point either side, so the result matches
    the whole field but the cost does not grow with it.
    """
    trailing_shape: tuple[int, ...] = data_values.shape[2:]
    # Normalise longitudes into the same convention as the data, e.g. [-180, 180) vs [0, 360), i.e. into the 360
    # degrees centred on the middle of the range of the data
    middle_of_lons: float = lons.min() + 180.0
    target_lons = middle_of_lons + wrap_longitude_offset(target_lons, middle_of_lons)

    # Targets not visible in the projection are not finite
    is_finite = np.isfinite(target_lats) & np.isfinite(target_lons)
    if not is_finite.any():
        return np.full((*np.shape(target_lats), *trailing_shape), np.nan)
    finite_lats = target_lats[is_finite]
    finite_lons = target_lons[is_finite]
    lat_window = _window_about(lats, float(finite_lats.min()), float(finite_lats.max()))

    if is_lon_periodic:
        if lons[0] > lons[-1]:
            # Make ascending so that the longitudes can be continued past the seam
            lons = lons[::-1]
            data_values = data_values[:, ::-1]
        # Targets either side of the seam sit at opposite ends of the range. Shift those after it by 360 degrees
        # if that makes the targets one contiguous range
        across_seam = np.where(target_lons < lons[0] + 180.0, target_lons + 360.0, target_lons)
        if np.ptp(across_seam[is_finite]) < np.ptp(finite_lons):
            target_lons = across_seam
            finite_lons = across_seam[is_finite]
        # RegularGridInterpolator does not wrap, so continue the window past the seam
        lon_indices = _periodic_window_about(lons, float(finite_lons.min()), float(finite_lons.max()))
        window_lons = lons[lon_indices % lons.size] + 360.0 * (lon_indices // lons.size)
        window_values = data_values[lat_window][:, lon_indices % lons.size]
    else:
        lon_window = _window_about(lons, float(finite_lons.min()), float(finite_lons.max()))
        window_lons = lons[lon_window]
        window_values = data_values[lat_window, lon_window]

    # One call for all trailing slices. It matches separate 2D calls only to rounding, as 2D input takes a faster path
    return si.RegularGridInterpolator(
        (lats[lat_window], window_lons), window_values, method="linear", bounds_error=False, fill_value=np.nan
    )((target_lats, target_lons))


def _ascending_window_about(ascending: np.ndarray, low: float, high: float) -> tuple[int, int]:
    """Start and (exclusive) stop of the points of ``ascending`` that bracket ``[low, high]``, plus one either side.

    The window is clipped to ``ascending``, and has at least two points if ``ascending`` does.

    >>> _ascending_window_about(np.arange(10.0), 3.5, 5.0)
    (2, 7)
    >>> _ascending_window_about(np.arange(10.0), -4.0, -2.0)
    (0, 2)
    """
    start = int(np.searchsorted(ascending, low, side="right")) - 2
    stop = int(np.searchsorted(ascending, high, side="left")) + 2
    return max(start, 0), min(stop, ascending.size)


def _window_about(coord: np.ndarray, low: float, high: float) -> slice:
    """Slice of a monotonic (ascending or descending) ``coord`` that brackets ``[low, high]``, plus one point either
    side.

    >>> _window_about(np.arange(9.0, -0.1, -1.0), 3.5, 5.0)
    slice(3, 8, None)
    """
    if coord[0] <= coord[-1]:
        return slice(*_ascending_window_about(coord, low, high))
    start, stop = _ascending_window_about(coord[::-1], low, high)
    return slice(coord.size - stop, coord.size - start)


def _periodic_window_about(ascending_lons: np.ndarray, low: float, high: float) -> np.ndarray:
    """Indices of the longitudes that bracket ``[low, high]``, plus one either side, continued periodically.

    Index ``k`` is the longitude ``ascending_lons[k % n] + 360 * (k // n)``, where ``n = ascending_lons.size``, so an
    index is negative or at least ``n`` where the window crosses the seam.

    >>> _periodic_window_about(np.arange(0.0, 360.0, 90.0), 300.0, 370.0)
    array([2, 3, 4, 5, 6])
    """
    n = ascending_lons.size
    first_lon = float(ascending_lons[0])
    turns_low = int(np.floor((low - first_lon) / 360.0))
    below_low = int(np.searchsorted(ascending_lons, low - 360.0 * turns_low, side="right")) - 1
    turns_high = int(np.floor((high - first_lon) / 360.0))
    above_high = int(np.searchsorted(ascending_lons, high - 360.0 * turns_high, side="left"))
    return np.arange(turns_low * n + below_low - 1, turns_high * n + above_high + 2)


def bilinear_project_about_centre(
    data_values: np.ndarray,
    km_coords: np.ndarray,
    centre_lat: float,
    centre_lon: float,
    lats: np.ndarray,
    lons: np.ndarray,
    *,
    is_lon_periodic: bool,
) -> np.ndarray:
    """Re-project a data field onto a km-scale Cartesian grid centred on a given latitude and longitude.

    Uses the same WGS-84 orthographic projection and km grid as :func:`project_about_centre`, but interpolates
    bilinearly on the native lat/lon grid (see :func:`bilinear_about_point`) instead of triangulating in projected
    space. This is significantly faster as no triangulation is required.

    Args:
        data_values (numpy.ndarray): Geophysical field to re-project, of shape ``(lat, lon, *trailing)``.
        km_coords (numpy.ndarray): 1D array of the km coordinates of the output grid, used for both x and y.
        centre_lat (float): Latitude of the centre in degrees.
        centre_lon (float): Longitude of the centre in degrees.
        lats (numpy.ndarray): 1D array of latitude values in degrees, corresponding to axis 0 of ``data_values``.
        lons (numpy.ndarray): 1D array of longitude values in degrees, corresponding to axis 1 of ``data_values``.
        is_lon_periodic (bool): Whether ``lons`` covers the whole globe, see :func:`is_periodic_longitude`.

    Returns:
        numpy.ndarray: Data field interpolated onto the km grid, of shape ``(n_km, n_km, *trailing)`` with the axes
        ordered ``(y_km, x_km, *trailing)``. Points of the km grid that lie outside of the input data are ``NaN``.
    """
    x_km_mesh, y_km_mesh = np.meshgrid(km_coords, km_coords)
    ortho: pyproj.Proj = pyproj.Proj(proj="ortho", lat_0=centre_lat, lon_0=centre_lon, units="km", ellps="WGS84")
    new_lons, new_lats = ortho(x_km_mesh, y_km_mesh, inverse=True)
    return bilinear_about_point(
        data_values,
        target_lats=new_lats,
        target_lons=new_lons,
        lats=lats,
        lons=lons,
        is_lon_periodic=is_lon_periodic,
    )
