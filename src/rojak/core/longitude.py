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
"""Wrapping longitudes round the globe.

Every conversion between longitude conventions, e.g. ``[0, 360)`` and ``[-180, 180)``, is :func:`wrap_longitude`
with a different start.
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
