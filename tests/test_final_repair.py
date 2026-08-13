from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from chinatravel.agent.tpc_agent.or_loop.tools.final_repair import (
    _available_meal_slots,
    _align_window_activity_after_transport,
    _best_open_slot,
    _best_required_window_day,
    _canonicalize_activity_names,
    _clip_window_to_opening_hours,
    _dedupe_meal_types,
    _enforce_innercity_mode_transports,
    _enforce_required_time_windows,
    _enforce_intercity_mode_constraints,
    _find_restaurant_record,
    _meal_slot_matches_opening_hours,
    _normalize_accommodation_facts,
    _normalize_required_restaurant_meals,
    _record_for_activity,
    _repair_space_chain_transports,
    _required_meal_slot_assignment,
    _required_restaurant_names,
    _restore_required_restaurants_from_source,
    _shift_overlapping_required_after_window,
)


class _ProjectedPool:
    def records_for_domain(self, domain):
        if domain != "hotel":
            return []
        return [
            {
                "name": "Required Hotel",
                "price": 206,
                "room_type": 1,
            }
        ]


class _CanonicalEnvironment:
    def accommodations(self, city):
        return pd.DataFrame(
            [
                {
                    "name": "Required Hotel",
                    "price": 206,
                    "numbed": 2,
                }
            ]
        )


class _ProjectedRestaurantPool:
    def records_for_domain(self, domain):
        if domain == "restaurant":
            return [{"name": "Hotel Projected as Restaurant", "price": 0}]
        return []


class _CanonicalRestaurantEnvironment:
    def restaurants(self, city):
        return pd.DataFrame(
            [
                {"name": "Real Restaurant", "price": 50},
                {"name": "Na+", "price": 20},
            ]
        )

    def accommodations(self, city):
        return pd.DataFrame([{"name": "Required Hotel", "price": 206, "numbed": 2}])


class _EarlyClosingRestaurantEnvironment:
    def restaurants(self, city):
        return pd.DataFrame(
            [
                {
                    "name": "Early Restaurant",
                    "price": 10,
                    "opentime": "05:30",
                    "endtime": "18:00",
                }
            ]
        )


class _MealMatchingEnvironment:
    def restaurants(self, city):
        return pd.DataFrame(
            [
                {"name": "Flexible", "price": 10, "opentime": "11:00", "endtime": "21:00"},
                {"name": "Lunch Only", "price": 10, "opentime": "10:00", "endtime": "17:30"},
            ]
        )


class _SimilarAttractionEnvironment:
    def attractions(self, city):
        return pd.DataFrame(
            [
                {"name": "Campus", "price": 0, "opentime": "09:00", "endtime": "18:00"},
                {"name": "Campus - Museum", "price": 0, "opentime": "09:00", "endtime": "17:00"},
            ]
        )


class FinalRepairRegressionTests(unittest.TestCase):
    @patch(
        "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._strict_innercity_route"
    )
    def test_forbidden_taxi_repair_preserves_cross_day_transport_chain(self, route_mock):
        route_mock.return_value = [
            {
                "start": "Merchant Marco Edgelake Hotel",
                "end": "Baiye Homestay",
                "mode": "metro",
                "type": "metro",
                "start_time": "07:00",
                "end_time": "07:20",
            }
        ]
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "accommodation",
                            "position": "Merchant Marco Edgelake Hotel",
                            "start_time": "20:00",
                            "end_time": "23:00",
                            "transports": [],
                        }
                    ],
                },
                {
                    "day": 2,
                    "activities": [
                        {
                            "type": "breakfast",
                            "position": "Baiye Homestay",
                            "start_time": "08:00",
                            "end_time": "08:45",
                            "transports": [
                                {
                                    "start": "Merchant Marco Edgelake Hotel",
                                    "end": "Baiye Homestay",
                                    "mode": "taxi",
                                    "type": "taxi",
                                }
                            ],
                        }
                    ],
                },
            ]
        }
        constraint = SimpleNamespace(
            kind="innercity_mode", operator="forbid_any", value=["taxi"]
        )
        context = SimpleNamespace(
            task=SimpleNamespace(constraints=[constraint], people_number=4),
            env_adapter=SimpleNamespace(),
        )

        changed = _enforce_innercity_mode_transports(plan, context)

        route = plan["itinerary"][1]["activities"][0]["transports"]
        self.assertEqual(changed, 1)
        self.assertEqual(route[0]["start"], "Merchant Marco Edgelake Hotel")
        self.assertEqual(route[-1]["end"], "Baiye Homestay")
        self.assertEqual(route[0]["mode"], "metro")
        self.assertEqual(route_mock.call_args.args[3], "06:30")

    @patch(
        "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._available_meal_slots",
        return_value=[],
    )
    def test_required_restaurant_is_restored_when_no_slot_can_be_assigned(self, _slots_mock):
        required_name = "Mandatory Dessert Shop"
        required = {
            "type": "lunch",
            "position": required_name,
            "start_time": "12:00",
            "end_time": "13:00",
            "price": 10.0,
            "cost": 10.0,
            "tickets": 1,
            "transports": [],
        }
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "attraction",
                            "position": "Optional Museum",
                            "start_time": "11:30",
                            "end_time": "13:30",
                            "transports": [],
                        },
                        required,
                    ],
                }
            ]
        }
        constraint = SimpleNamespace(
            kind="restaurant_name",
            operator="require_all",
            value=[required_name],
            metadata={},
        )
        context = SimpleNamespace(
            task=SimpleNamespace(constraints=[constraint], or_groups=[]),
            pool=SimpleNamespace(records_for_domain=lambda _domain: []),
            env_adapter=SimpleNamespace(),
        )

        changes = _normalize_required_restaurant_meals(plan, context)

        names = [
            activity.get("position")
            for day in plan["itinerary"]
            for activity in day["activities"]
        ]
        self.assertIn(required_name, names)
        self.assertNotIn("Optional Museum", names)
        self.assertTrue(
            any(change.get("reason") == "restore_unassigned_required_restaurant" for change in changes)
        )

    def test_accommodation_time_window_is_enforced(self):
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "accommodation",
                            "position": "Required Hotel",
                            "start_time": "20:30",
                            "end_time": "23:00",
                            "transports": [],
                        }
                    ],
                }
            ]
        }
        constraint = SimpleNamespace(
            kind="visit_time_window",
            operator="eq",
            value={
                "poi": "Required Hotel",
                "start": "21:29",
                "end": "24:00",
                "activity_domain": "hotel",
            },
            metadata={"activity_domain": "hotel"},
        )
        context = SimpleNamespace(
            pool=_ProjectedPool(),
            env_adapter=_CanonicalEnvironment(),
            task=SimpleNamespace(
                target_city="Suzhou",
                constraints=[constraint],
                or_groups=[],
            ),
        )

        changes = _enforce_required_time_windows(plan, context)

        self.assertTrue(changes)
        hotel = plan["itinerary"][0]["activities"][0]
        self.assertEqual((hotel["start_time"], hotel["end_time"]), ("21:29", "24:00"))

    @patch(
        "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._repair_day_transports",
        return_value=0,
    )
    def test_time_window_inserts_exact_target_instead_of_fuzzy_neighbor(self, _repair_mock):
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "attraction",
                            "position": "Campus",
                            "start_time": "10:00",
                            "end_time": "11:00",
                            "transports": [],
                        }
                    ],
                }
            ]
        }
        window = SimpleNamespace(
            kind="visit_time_window",
            operator="require_all",
            value={
                "poi": "Campus - Museum",
                "start": "16:01",
                "end": "17:10",
                "activity_domain": "attraction",
            },
            metadata={"activity_domain": "attraction"},
        )
        context = SimpleNamespace(
            pool=SimpleNamespace(records_for_domain=lambda _domain: []),
            env_adapter=_SimilarAttractionEnvironment(),
            task=SimpleNamespace(
                target_city="Chengdu",
                people_number=2,
                constraints=[window],
                or_groups=[],
            ),
        )

        _enforce_required_time_windows(plan, context)

        names = [activity["position"] for activity in plan["itinerary"][0]["activities"]]
        self.assertIn("Campus - Museum", names)

    @patch("chinatravel.agent.tpc_agent.or_loop.tools.final_repair._best_intercity_record")
    def test_global_intercity_mode_set_is_distributed_across_both_anchors(self, best_record):
        best_record.side_effect = lambda _context, _direction, **kwargs: (
            {
                "id": "T1",
                "mode": "train",
                "begin_time": "04:00",
                "end_time": "06:00",
                "price": 100,
                "start": "A",
                "end": "B",
            }
            if kwargs.get("allowed_modes") == {"train"}
            else None
        )
        outbound = {
            "type": "airplane",
            "FlightID": "F1",
            "direction": "outbound",
            "start_time": "01:00",
            "end_time": "02:00",
            "transports": [],
        }
        returned = {
            "type": "airplane",
            "FlightID": "F2",
            "direction": "return",
            "start_time": "22:00",
            "end_time": "23:00",
            "transports": [],
        }
        plan = {
            "itinerary": [
                {"day": 1, "activities": [outbound]},
                {"day": 2, "activities": [returned]},
            ]
        }
        constraint = SimpleNamespace(
            kind="intercity_mode",
            operator="require_all",
            value=["airplane", "train"],
            metadata={},
        )
        context = SimpleNamespace(
            task=SimpleNamespace(
                constraints=[constraint],
                or_groups=[],
                people_number=2,
                start_city="A",
                target_city="B",
            )
        )

        changes = _enforce_intercity_mode_constraints(plan, context)
        modes = {
            activity["type"]
            for day in plan["itinerary"]
            for activity in day["activities"]
        }

        self.assertTrue(changes)
        self.assertEqual(modes, {"airplane", "train"})

    @patch(
        "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._record_for_activity",
        return_value={"opentime": "18:00", "endtime": "20:30"},
    )
    def test_overlapping_required_attraction_moves_after_window(self, _record_mock):
        night_cruise = {
            "type": "attraction",
            "position": "Night Cruise",
            "start_time": "18:00",
            "end_time": "20:00",
            "transports": [],
        }
        museum = {
            "type": "attraction",
            "position": "Museum",
            "start_time": "18:58",
            "end_time": "20:00",
            "transports": [],
        }
        day = {"day": 1, "activities": [night_cruise, museum]}
        required = SimpleNamespace(
            kind="attraction_name",
            operator="require_all",
            value=["Night Cruise"],
            metadata={},
        )
        window = SimpleNamespace(
            kind="visit_time_window",
            operator="eq",
            value={"poi": "Museum", "start": "18:58", "end": "20:00", "activity_domain": "attraction"},
            metadata={"activity_domain": "attraction"},
        )
        context = SimpleNamespace(task=SimpleNamespace(constraints=[required, window], or_groups=[]))

        changes = _shift_overlapping_required_after_window(day, museum, context)

        self.assertTrue(changes)
        self.assertEqual((night_cruise["start_time"], night_cruise["end_time"]), ("20:05", "20:30"))

    def test_hotel_breakfast_name_is_not_fuzzily_rewritten_as_a_restaurant(self):
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "breakfast",
                            "position": "Required Hotel",
                            "start_time": "07:30",
                            "end_time": "08:15",
                        }
                    ],
                }
            ]
        }
        context = SimpleNamespace(
            pool=_ProjectedPool(),
            env_adapter=_CanonicalRestaurantEnvironment(),
            task=SimpleNamespace(target_city="Beijing"),
        )

        changes = _canonicalize_activity_names(plan, context)

        self.assertEqual(changes, [])
        self.assertEqual(plan["itinerary"][0]["activities"][0]["position"], "Required Hotel")
        self.assertTrue(
            _meal_slot_matches_opening_hours(
                context,
                plan["itinerary"][0]["activities"][0],
                "07:30",
                "08:15",
            )
        )
        self.assertFalse(
            _meal_slot_matches_opening_hours(
                context,
                plan["itinerary"][0]["activities"][0],
                "18:00",
                "19:00",
            )
        )

    def test_hotel_breakfast_is_not_bound_to_a_fuzzy_restaurant_record(self):
        class ProjectedPool:
            def records_for_domain(self, domain):
                if domain == "restaurant":
                    return [
                        {
                            "name": "Required Hotel Restaurant (Airport Street Branch)",
                            "opentime": "11:00",
                            "endtime": "21:00",
                        }
                    ]
                return []

        context = SimpleNamespace(
            pool=ProjectedPool(),
            env_adapter=_CanonicalRestaurantEnvironment(),
            task=SimpleNamespace(target_city="Beijing"),
        )
        activity = {
            "type": "breakfast",
            "position": "Required Hotel",
            "start_time": "07:30",
            "end_time": "08:15",
        }

        self.assertEqual(_record_for_activity(context, activity, {}), {})

    def test_hotel_time_window_is_not_inferred_as_restaurant_requirement(self):
        hotel_window = SimpleNamespace(
            kind="visit_time_window",
            operator="eq",
            value={"poi": "Required Hotel", "activity_domain": "hotel"},
            metadata={"activity_domain": "hotel"},
        )
        restaurant_window = SimpleNamespace(
            kind="visit_time_window",
            operator="eq",
            value={"poi": "Required Restaurant", "activity_domain": "restaurant"},
            metadata={"activity_domain": "restaurant"},
        )
        task = SimpleNamespace(constraints=[hotel_window, restaurant_window], or_groups=[])

        self.assertEqual(_required_restaurant_names(task), ["Required Restaurant"])

    def test_window_activity_starts_after_its_incoming_transport(self):
        activity = {
            "type": "attraction",
            "start_time": "12:08",
            "end_time": "14:08",
            "transports": [{"start_time": "12:08", "end_time": "12:09"}],
        }

        changed = _align_window_activity_after_transport(activity)

        self.assertTrue(changed)
        self.assertEqual(activity["start_time"], "12:09")

    def test_required_restaurant_matching_places_constrained_meal_first(self):
        context = SimpleNamespace(
            pool=_ProjectedRestaurantPool(),
            env_adapter=_MealMatchingEnvironment(),
            task=SimpleNamespace(target_city="Shanghai"),
        )
        day = {"day": 1, "activities": []}
        items = [
            ("Flexible", {"type": "lunch", "position": "Flexible"}),
            ("Lunch Only", {"type": "lunch", "position": "Lunch Only"}),
        ]
        slots = [
            (day, "lunch", "12:00", "13:00"),
            (day, "dinner", "18:00", "19:00"),
        ]

        assignment = _required_meal_slot_assignment(context, items, slots)
        by_name = {name: slot[1] for name, _, slot in assignment or []}

        self.assertEqual(by_name, {"Lunch Only": "lunch", "Flexible": "dinner"})

    def test_required_window_is_clipped_to_canonical_closing_time(self):
        context = SimpleNamespace(
            pool=_ProjectedRestaurantPool(),
            env_adapter=_EarlyClosingRestaurantEnvironment(),
            task=SimpleNamespace(target_city="Suzhou"),
        )
        activity = {
            "type": "dinner",
            "position": "Early Restaurant",
        }

        clipped = _clip_window_to_opening_hours(
            context,
            activity,
            "17:48",
            "18:05",
        )

        self.assertEqual(clipped, ("17:48", "18:00"))

    def test_duplicate_meal_cleanup_preserves_the_window_target(self):
        constrained = {
            "type": "lunch",
            "position": "Required Restaurant",
            "start_time": "11:00",
            "end_time": "12:00",
        }
        optional = {
            "type": "lunch",
            "position": "Optional Restaurant",
            "start_time": "12:30",
            "end_time": "13:30",
        }
        plan = {"itinerary": [{"day": 1, "activities": [optional, constrained]}]}
        window = SimpleNamespace(
            kind="visit_time_window",
            operator="eq",
            value={
                "poi": "Required Restaurant",
                "start": "11:00",
                "end": "12:00",
                "activity_domain": "restaurant",
            },
            metadata={"activity_domain": "restaurant"},
        )
        context = SimpleNamespace(
            task=SimpleNamespace(constraints=[window], or_groups=[]),
        )

        removed = _dedupe_meal_types(plan, context)

        self.assertEqual([item["position"] for item in removed], ["Optional Restaurant"])
        self.assertEqual(plan["itinerary"][0]["activities"], [constrained])

    @patch(
        "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._goto",
        side_effect=lambda _context, start, end, departure: [
            {
                "start": start,
                "end": end,
                "start_time": departure,
                "end_time": departure,
            }
        ],
    )
    def test_cross_day_space_repair_uses_the_new_day_clock(self, goto_mock):
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "accommodation",
                            "position": "Hotel",
                            "start_time": "20:00",
                            "end_time": "23:00",
                            "transports": [],
                        }
                    ],
                },
                {
                    "day": 2,
                    "activities": [
                        {
                            "type": "attraction",
                            "position": "Museum",
                            "start_time": "15:47",
                            "end_time": "17:00",
                            "transports": [],
                        }
                    ],
                },
            ]
        }

        _repair_space_chain_transports(plan, SimpleNamespace())

        self.assertEqual(goto_mock.call_args.args[-1], "14:17")

    def test_canonical_restaurant_database_rejects_projected_query_name(self):
        context = SimpleNamespace(
            pool=_ProjectedRestaurantPool(),
            env_adapter=_CanonicalRestaurantEnvironment(),
            task=SimpleNamespace(target_city="Shenzhen"),
        )

        self.assertIsNone(_find_restaurant_record(context, "Hotel Projected as Restaurant"))
        self.assertIsNone(
            _find_restaurant_record(
                context,
                "Beijing LanWan International Hotel (Capital Airport Xinguozhan Branch)",
            )
        )

    def test_opening_hour_repair_uses_the_matching_meal_type(self):
        repaired = _best_open_slot(
            {"type": "breakfast"},
            "11:00",
            "21:00",
            45,
        )

        self.assertEqual(repaired, ("12:00", "12:45", "lunch"))

    def test_opening_hour_repair_shortens_an_early_closing_dinner(self):
        repaired = _best_open_slot(
            {"type": "dinner"},
            "05:30",
            "18:00",
            45,
        )

        self.assertEqual(repaired, ("17:15", "18:00", "dinner"))

    def test_available_meal_slots_exclude_an_occupied_meal_type(self):
        day = {
            "day": 1,
            "activities": [
                {
                    "type": "lunch",
                    "position": "Existing Restaurant",
                    "start_time": "12:00",
                    "end_time": "13:00",
                }
            ],
        }

        meal_types = [meal for _, meal, _, _ in _available_meal_slots({"itinerary": [day]})]

        self.assertNotIn("lunch", meal_types)
        self.assertEqual(set(meal_types), {"breakfast", "dinner"})

    def test_hotel_only_name_is_not_restored_as_a_restaurant(self):
        source = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "dinner",
                            "position": "Hotel Only Name",
                            "price": 0,
                            "cost": 0,
                        }
                    ],
                }
            ]
        }
        plan = {"itinerary": [{"day": 1, "activities": []}]}
        constraint = SimpleNamespace(
            kind="restaurant_name",
            operator="require_all",
            value=["Hotel Only Name"],
        )
        context = SimpleNamespace(
            pool=_ProjectedPool(),
            env_adapter=_CanonicalEnvironment(),
            task=SimpleNamespace(
                target_city="Suzhou",
                constraints=[constraint],
                or_groups=[],
            ),
        )

        restored = _restore_required_restaurants_from_source(plan, source, context)

        self.assertEqual(restored, [])
        self.assertEqual(plan["itinerary"][0]["activities"], [])

    def test_canonical_hotel_facts_override_projected_search_fields(self):
        plan = {
            "itinerary": [
                {
                    "day": 1,
                    "activities": [
                        {
                            "type": "accommodation",
                            "position": "Required Hotel",
                            "price": 206,
                            "room_type": 1,
                            "rooms": 3,
                            "cost": 618,
                        }
                    ],
                }
            ]
        }
        context = SimpleNamespace(
            pool=_ProjectedPool(),
            env_adapter=_CanonicalEnvironment(),
            task=SimpleNamespace(target_city="Suzhou", people_number=3),
        )

        changes = _normalize_accommodation_facts(plan, context)
        hotel = plan["itinerary"][0]["activities"][0]

        self.assertTrue(changes)
        self.assertEqual(hotel["room_type"], 2)
        self.assertEqual(hotel["rooms"], 2)
        self.assertEqual(hotel["price"], 206.0)
        self.assertEqual(hotel["cost"], 412.0)

    def test_required_overlapping_windows_are_assigned_to_different_days(self):
        first = {
            "type": "attraction",
            "position": "First Required Place",
            "start_time": "10:00",
            "end_time": "12:00",
        }
        second = {
            "type": "attraction",
            "position": "Second Required Place",
            "start_time": "10:30",
            "end_time": "11:30",
        }
        day_one = {"day": 1, "activities": []}
        day_two = {"day": 2, "activities": [second]}
        plan = {"itinerary": [day_one, day_two]}
        constraints = [
            SimpleNamespace(
                kind="visit_time_window",
                operator="eq",
                value={"poi": "First Required Place", "start": "10:00", "end": "12:00"},
                metadata={},
            ),
            SimpleNamespace(
                kind="visit_time_window",
                operator="eq",
                value={"poi": "Second Required Place", "start": "10:30", "end": "11:30"},
                metadata={},
            ),
        ]
        context = SimpleNamespace(
            task=SimpleNamespace(constraints=constraints, or_groups=[]),
            pool=_ProjectedPool(),
            env_adapter=_CanonicalEnvironment(),
        )

        selected = _best_required_window_day(
            plan,
            context,
            first,
            "10:00",
            "12:00",
            preferred=day_two,
        )

        self.assertIs(selected, day_one)

    def test_required_windows_with_impossible_transfer_are_assigned_to_different_days(self):
        first = {
            "type": "attraction",
            "position": "Lingyin Temple",
            "start_time": "07:17",
            "end_time": "08:57",
        }
        second = {
            "type": "attraction",
            "position": "Fuyang Dragon Scale Dam Scenic Area",
            "start_time": "09:26",
            "end_time": "11:21",
        }
        day_one = {"day": 1, "activities": []}
        day_two = {"day": 2, "activities": [first]}
        plan = {"itinerary": [day_one, day_two]}
        constraints = [
            SimpleNamespace(
                kind="visit_time_window",
                operator="eq",
                value={"poi": first["position"], "start": "07:17", "end": "08:57"},
                metadata={},
            ),
            SimpleNamespace(
                kind="visit_time_window",
                operator="eq",
                value={"poi": second["position"], "start": "09:26", "end": "11:21"},
                metadata={},
            ),
        ]
        context = SimpleNamespace(
            task=SimpleNamespace(
                constraints=constraints,
                or_groups=[],
                target_city="Hangzhou",
                people_number=4,
            ),
            pool=_ProjectedPool(),
            env_adapter=_CanonicalEnvironment(),
        )
        delayed_route = [
            {
                "start": first["position"],
                "end": second["position"],
                "start_time": "08:57",
                "end_time": "10:11",
                "mode": "taxi",
            }
        ]

        with patch(
            "chinatravel.agent.tpc_agent.or_loop.tools.final_repair._goto",
            return_value=delayed_route,
        ):
            selected = _best_required_window_day(
                plan,
                context,
                second,
                "09:26",
                "11:21",
                preferred=day_two,
            )

        self.assertIs(selected, day_one)


if __name__ == "__main__":
    unittest.main()
