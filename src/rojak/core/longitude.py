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
"""Wrapping longitudes round the globe, and telling whether a grid goes all the way round.

Every conversion between longitude conventions, e.g. ``[0, 360)`` and ``[-180, 180)``, is :func:`wrap_longitude`
with a different start. :func:`is_periodic_longitude` tells whether a longitude coordinate covers the globe, so
that interpolation and nearest-neighbour lookups should wrap across the seam.
"""

from typing import TYPE_CHECKING

import numpy as np

from rojak.core.constants import LONGITUDE_PERIOD

if TYPE_CHECKING:
    from numpy.typing import NDArray


def wrap_longitude(lons: "NDArray", start: float) -> "NDArray":
    """Longitudes wrapped into the 360 degrees ``[start, start + 360)``.

    Args:
        lons: Longitudes in degrees, in any convention
        start: Lower bound of the wrapped longitudes, e.g. ``-180`` for ``[-180, 180)`` or ``0`` for ``[0, 360)``

    Returns:
        ``lons`` wrapped into ``[start, start + 360)``

    >>> wrap_longitude(np.array([-180.0, -10.0, 0.0, 190.0]), 0.0)
    array([180., 350.,   0., 190.])
    >>> wrap_longitude(np.array([180.0, 350.0, 360.0]), -180.0)
    array([-180.,  -10.,    0.])
    """
    return start + np.mod(lons - start, LONGITUDE_PERIOD)


def wrap_longitude_offset(lons: "NDArray", relative_to: float) -> "NDArray":
    """Longitude offsets relative to a reference longitude, wrapped to the range ``[-180, 180)``

    Args:
        lons: Longitudes in degrees. Can be in either ``[-180, 180)`` or ``[0, 360)``.
        relative_to: Reference longitude in degrees, e.g. the longitude of a centre. Can be in either
            ``[-180, 180)`` or ``[0, 360)``.

    Returns:
        ``lons - relative_to`` wrapped to ``[-180, 180)``, i.e. the signed angular difference in degrees of each
        longitude from ``relative_to``. Positive values are east of ``relative_to``.

    >>> wrap_longitude_offset(np.array([-190.0, -180.0, 0.0, 170.0, 180.0, 350.0]), 0.0)
    array([ 170., -180.,    0.,  170., -180.,  -10.])

    Longitudes either side of the antimeridian are close to a reference longitude of 175 degrees

    >>> wrap_longitude_offset(np.array([170.0, 179.5, -180.0, -175.0]), 175.0)
    array([-5. ,  4.5,  5. , 10. ])

    Longitudes either side of the 0/360 seam are close to a reference longitude of 2 degrees

    >>> wrap_longitude_offset(np.array([355.0, 0.0, 5.0]), 2.0)
    array([-7., -2.,  3.])
    """
    return wrap_longitude(lons - relative_to, -LONGITUDE_PERIOD / 2)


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
    meridian_gap: float = LONGITUDE_PERIOD - (sorted_lons[-1] - sorted_lons[0])
    if meridian_gap <= 0 or np.isclose(meridian_gap, 0.0):
        return False
    largest_spacing: float = np.diff(sorted_lons).max()
    return bool(meridian_gap < largest_spacing or np.isclose(meridian_gap, largest_spacing))
