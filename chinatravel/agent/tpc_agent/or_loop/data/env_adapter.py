"""Lazy environment adapter facade for the V2 OR loop."""

from typing import Any, Dict, Optional


class EnvAdapter:
    """Thin lazy wrapper around the legacy environment adapter.

    Importing this module is safe. The legacy adapter, and therefore
    `chinatravel.environment`, is imported only when a data method is invoked.
    """

    def __init__(self, lang: str = "en", legacy_adapter: Optional[Any] = None):
        self.lang = lang
        self._legacy_adapter = legacy_adapter

    @property
    def legacy(self) -> Any:
        if self._legacy_adapter is None:
            self._legacy_adapter = _build_legacy_adapter(self.lang)
        return self._legacy_adapter

    def attractions(self, city: str) -> Any:
        return self.legacy.attractions(city)

    def restaurants(self, city: str) -> Any:
        return self.legacy.restaurants(city)

    def accommodations(self, city: str) -> Any:
        return self.legacy.accommodations(city)

    def intercity(self, start_city: str, target_city: str, mode: str, earliest_leave_time: str = "00:00") -> Any:
        return self.legacy.intercity(start_city, target_city, mode, earliest_leave_time)

    def goto(self, city: str, start: str, end: str, start_time: str, mode: str) -> Any:
        return self.legacy.goto(city, start, end, start_time, mode)

    def poi_distance(self, city: str, p1: str, p2: str, mode: str = "walk", start_time: str = "00:00") -> Any:
        return self.legacy.poi_distance(city, p1, p2, mode=mode, start_time=start_time)

    def to_dict(self) -> Dict[str, Any]:
        return {"lang": self.lang, "legacy_loaded": self._legacy_adapter is not None}


def _build_legacy_adapter(lang: str) -> Any:
    from ...or_bridge.env_adapter import EnvAdapter as LegacyEnvAdapter

    return LegacyEnvAdapter(lang=lang)


EnvironmentAdapter = EnvAdapter


__all__ = ["EnvAdapter", "EnvironmentAdapter"]
