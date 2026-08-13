"""Cached adapter around ChinaTravel environment tool APIs."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Hashable, List, Optional, Tuple

import pandas as pd

from chinatravel.environment.language import CITY_NAMES, CITY_SLUGS, normalize_lang

from .ir import CandidatePool, TaskIR


logger = logging.getLogger(__name__)


class EnvAdapter:
    """Typed, cached access to ChinaTravel environment data.

    Tabular methods return pandas DataFrames. Route methods return plain Python
    dict lists or scalars. Underlying API error strings are normalized to empty
    values and logged.
    """

    def __init__(self, lang: str = "en"):
        self.lang = normalize_lang(lang)
        self._cache: Dict[Tuple[Hashable, ...], Any] = {}
        self._tools: Dict[str, Any] = {}

    def attractions(self, city: str) -> pd.DataFrame:
        key = ("attractions", self._city_key(city))
        return self._cached_df(key, lambda: self._table("attractions", city))

    def restaurants(self, city: str) -> pd.DataFrame:
        key = ("restaurants", self._city_key(city))
        return self._cached_df(key, lambda: self._table("restaurants", city))

    def accommodations(self, city: str) -> pd.DataFrame:
        key = ("accommodations", self._city_key(city))
        return self._cached_df(key, lambda: self._table("accommodations", city))

    def intercity(
        self,
        start_city: str,
        target_city: str,
        mode: str,
        earliest_leave_time: str = "00:00",
    ) -> pd.DataFrame:
        normalized_mode = self._intercity_mode(mode)
        leave_time = self._time_key(earliest_leave_time)
        key = (
            "intercity",
            self._city_key(start_city),
            self._city_key(target_city),
            normalized_mode,
            leave_time,
        )

        def loader() -> pd.DataFrame:
            try:
                result = self._intercity_tool().select(
                    self._city_name(start_city),
                    self._city_name(target_city),
                    normalized_mode,
                    earliest_leave_time=leave_time,
                )
            except Exception as exc:
                logger.warning(
                    "intercity lookup failed for %s -> %s by %s: %s",
                    start_city,
                    target_city,
                    normalized_mode,
                    exc,
                )
                return pd.DataFrame()
            df = self._ensure_df(result, "intercity")
            if not df.empty:
                df = df.copy()
                df["mode"] = normalized_mode
                df["start_city"] = self._city_name(start_city)
                df["target_city"] = self._city_name(target_city)
            return df

        return self._cached_df(key, loader)

    def goto(
        self,
        city: str,
        start: str,
        end: str,
        start_time: str,
        mode: str,
    ) -> List[Dict[str, Any]]:
        normalized_mode = self._innercity_mode(mode)
        if self._cache.get(self._invalid_goto_poi_key(city, start)) or self._cache.get(self._invalid_goto_poi_key(city, end)):
            return []
        invalid_pair_key = self._invalid_goto_pair_key(city, start, end)
        if self._cache.get(invalid_pair_key):
            return []
        key = (
            "goto",
            self._city_key(city),
            self._text_key(start),
            self._text_key(end),
            self._time_key(start_time),
            normalized_mode,
        )
        if key not in self._cache:
            try:
                result = self._transportation_tool().goto(
                    self._city_name(city),
                    start,
                    end,
                    self._time_key(start_time),
                    normalized_mode,
                )
            except Exception as exc:
                if self._is_bad_poi_route_error(exc):
                    self._cache[invalid_pair_key] = True
                    self._cache[self._invalid_goto_pair_key(city, end, start)] = True
                    self._record_bad_goto_poi(city, start)
                    self._record_bad_goto_poi(city, end)
                    logger.warning(
                        "goto lookup disabled for invalid POI pair %s %s <-> %s: %s",
                        city,
                        start,
                        end,
                        exc,
                    )
                else:
                    logger.warning(
                        "goto lookup failed for %s %s -> %s by %s: %s",
                        city,
                        start,
                        end,
                        normalized_mode,
                        exc,
                    )
                result = []
            self._cache[key] = self._ensure_records(result, "goto")
        return [dict(item) for item in self._cache[key]]

    def poi_distance(
        self,
        city: str,
        p1: str,
        p2: str,
        mode: str = "walk",
        start_time: str = "00:00",
    ) -> Optional[float]:
        normalized_mode = self._innercity_mode(mode)
        key = (
            "poi_distance",
            self._city_key(city),
            self._text_key(p1),
            self._text_key(p2),
            normalized_mode,
            self._time_key(start_time),
        )
        if key in self._cache:
            return self._cache[key]

        distance = self._route_distance(city, p1, p2, normalized_mode, start_time)
        self._cache[key] = distance
        return distance

    def poi_location(self, city: str, poi: str) -> Optional[Tuple[float, float]]:
        key = ("poi_location", self._city_key(city), self._text_key(poi))
        if key in self._cache:
            return self._cache[key]
        try:
            result = self._poi_tool().search(self._city_name(city), poi)
        except Exception as exc:
            logger.warning("poi lookup failed for %s/%s: %s", city, poi, exc)
            result = None
        if isinstance(result, str) or result is None:
            logger.info("poi not found for %s/%s", city, poi)
            self._cache[key] = None
        else:
            self._cache[key] = (float(result[0]), float(result[1]))
        return self._cache[key]

    def candidate_pool(self, task: TaskIR) -> CandidatePool:
        from .candidates import CandidateGenerator

        return CandidateGenerator(self).generate(task)

    def _cached_df(self, key: Tuple[Hashable, ...], loader: Any) -> pd.DataFrame:
        if key not in self._cache:
            self._cache[key] = loader()
        value = self._cache[key]
        return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()

    def _table(self, tool_name: str, city: str) -> pd.DataFrame:
        tool = {
            "attractions": self._attractions_tool,
            "restaurants": self._restaurants_tool,
            "accommodations": self._accommodations_tool,
        }[tool_name]()
        city_name = self._city_name(city)
        try:
            result = tool.data.get(city_name)
        except Exception as exc:
            logger.warning("%s table lookup failed for %s: %s", tool_name, city, exc)
            return pd.DataFrame()
        return self._ensure_df(result, tool_name)

    def _route_distance(
        self,
        city: str,
        p1: str,
        p2: str,
        mode: str,
        start_time: str,
    ) -> Optional[float]:
        if mode in {"walk", "taxi"}:
            loc1 = self.poi_location(city, p1)
            loc2 = self.poi_location(city, p2)
            if loc1 is None or loc2 is None:
                return None
            try:
                from chinatravel.environment.distance import geodesic

                return float(geodesic(loc1, loc2).kilometers)
            except Exception as exc:
                logger.warning("poi distance failed for %s -> %s: %s", p1, p2, exc)
                return None

        route = self.goto(city, p1, p2, start_time, mode)
        if not route:
            return None
        distance = 0.0
        for segment in route:
            try:
                distance += float(segment.get("distance") or 0.0)
            except (TypeError, ValueError):
                pass
        return distance

    def _ensure_df(self, result: Any, label: str) -> pd.DataFrame:
        if isinstance(result, pd.DataFrame):
            return result.copy()
        if result is None:
            logger.warning("%s lookup returned no data", label)
            return pd.DataFrame()
        if isinstance(result, str):
            logger.warning("%s lookup returned error: %s", label, result)
            return pd.DataFrame()
        try:
            return pd.DataFrame(result)
        except Exception as exc:
            logger.warning("could not convert %s result to DataFrame: %s", label, exc)
            return pd.DataFrame()

    def _ensure_records(self, result: Any, label: str) -> List[Dict[str, Any]]:
        if result is None:
            if label == "goto":
                logger.info("%s lookup returned no data", label)
            else:
                logger.warning("%s lookup returned no data", label)
            return []
        if isinstance(result, str):
            if label == "goto":
                logger.info("%s lookup returned error: %s", label, result)
            else:
                logger.warning("%s lookup returned error: %s", label, result)
            return []
        if isinstance(result, pd.DataFrame):
            return result.to_dict("records")
        if isinstance(result, list):
            return [dict(item) for item in result if isinstance(item, dict)]
        if isinstance(result, dict):
            return [dict(result)]
        logger.warning("could not convert %s result to records", label)
        return []

    def _attractions_tool(self) -> Any:
        from chinatravel.environment.tools import Attractions

        return self._tool("attractions", lambda: Attractions(lang=self.lang))

    def _restaurants_tool(self) -> Any:
        from chinatravel.environment.tools import Restaurants

        return self._tool("restaurants", lambda: Restaurants(lang=self.lang))

    def _accommodations_tool(self) -> Any:
        from chinatravel.environment.tools import Accommodations

        return self._tool("accommodations", lambda: Accommodations(lang=self.lang))

    def _intercity_tool(self) -> Any:
        from chinatravel.environment.tools import IntercityTransport

        return self._tool("intercity", lambda: IntercityTransport(lang=self.lang))

    def _transportation_tool(self) -> Any:
        from chinatravel.environment.tools import Transportation

        return self._tool("transportation", lambda: Transportation(lang=self.lang))

    def _poi_tool(self) -> Any:
        from chinatravel.environment.tools import Poi

        return self._tool("poi", lambda: Poi(lang=self.lang))

    def _tool(self, name: str, factory: Any) -> Any:
        if name not in self._tools:
            self._tools[name] = factory()
        return self._tools[name]

    def _city_name(self, city: str) -> str:
        key = self._city_key(city)
        if key in CITY_SLUGS:
            return CITY_NAMES[self.lang][CITY_SLUGS.index(key)]
        for candidate in CITY_NAMES[self.lang]:
            if str(candidate).casefold() == key:
                return candidate
        return city

    def _city_key(self, city: str) -> str:
        text = str(city or "").strip()
        lowered = text.casefold()
        if lowered in CITY_SLUGS:
            return lowered
        for lang, names in CITY_NAMES.items():
            for idx, name in enumerate(names):
                if str(name).casefold() == lowered:
                    return CITY_SLUGS[idx]
        return lowered

    def _text_key(self, text: str) -> str:
        return str(text or "").strip().casefold()

    def _invalid_goto_pair_key(self, city: str, start: str, end: str) -> Tuple[str, str, str, str]:
        return (
            "goto_invalid_pair",
            self._city_key(city),
            self._text_key(start),
            self._text_key(end),
        )

    def _invalid_goto_poi_key(self, city: str, poi: str) -> Tuple[str, str, str]:
        return ("goto_invalid_poi", self._city_key(city), self._text_key(poi))

    def _bad_goto_poi_count_key(self, city: str, poi: str) -> Tuple[str, str, str]:
        return ("goto_bad_poi_count", self._city_key(city), self._text_key(poi))

    def _record_bad_goto_poi(self, city: str, poi: str) -> None:
        text = self._text_key(poi)
        if not text:
            return
        invalid_key = self._invalid_goto_poi_key(city, poi)
        if self._cache.get(invalid_key):
            return
        count_key = self._bad_goto_poi_count_key(city, poi)
        count = int(self._cache.get(count_key, 0) or 0) + 1
        self._cache[count_key] = count
        if count >= self._bad_goto_poi_threshold():
            self._cache[invalid_key] = True
            logger.warning("goto lookup disabled for repeatedly invalid POI %s %s", city, poi)

    @staticmethod
    def _bad_goto_poi_threshold() -> int:
        try:
            return max(2, int(os.environ.get("TPC_V2_BAD_GOTO_POI_THRESHOLD", 3)))
        except (TypeError, ValueError):
            return 3

    @staticmethod
    def _is_bad_poi_route_error(exc: Exception) -> bool:
        text = str(exc or "").casefold()
        return (
            "failed to create point" in text
            or "unknown format" in text
            or "could not convert string to float" in text
        )

    def _time_key(self, value: str) -> str:
        text = str(value or "00:00").strip()
        if not re_time(text):
            logger.info("invalid time %r; using 00:00", value)
            return "00:00"
        hour, minute = text.split(":")
        return "{:02d}:{:02d}".format(int(hour), int(minute))

    def _intercity_mode(self, mode: str) -> str:
        text = str(mode or "").strip().casefold()
        if text in {"flight", "plane", "airplane", "air"}:
            return "airplane"
        return "train" if text != "airplane" else text

    def _innercity_mode(self, mode: str) -> str:
        text = str(mode or "walk").strip().casefold()
        if text in {"subway", "metro"}:
            return "metro"
        if text in {"taxi", "cab"}:
            return "taxi"
        return "walk" if text not in {"metro", "taxi"} else text


def re_time(value: str) -> bool:
    if ":" not in value:
        return False
    parts = value.split(":")
    if len(parts) != 2:
        return False
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return 0 <= hour <= 23 and 0 <= minute <= 59


EnvironmentAdapter = EnvAdapter
