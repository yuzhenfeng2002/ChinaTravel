"""Distance helpers with an optional geopy dependency."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

try:
    from geopy.distance import geodesic as geodesic
except ModuleNotFoundError:

    class _Distance:
        def __init__(self, kilometers: float):
            self.kilometers = kilometers
            self.km = kilometers

    def geodesic(point_a: Iterable[float], point_b: Iterable[float]) -> _Distance:
        lat1, lon1 = _lat_lon(point_a)
        lat2, lon2 = _lat_lon(point_b)
        radius_km = 6371.0088
        d_lat = math.radians(lat2 - lat1)
        d_lon = math.radians(lon2 - lon1)
        a = (
            math.sin(d_lat / 2) ** 2
            + math.cos(math.radians(lat1))
            * math.cos(math.radians(lat2))
            * math.sin(d_lon / 2) ** 2
        )
        return _Distance(2 * radius_km * math.asin(math.sqrt(a)))

    def _lat_lon(point: Iterable[float]) -> Tuple[float, float]:
        values = tuple(point)
        return float(values[0]), float(values[1])
