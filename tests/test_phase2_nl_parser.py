import unittest
from types import SimpleNamespace

from chinatravel.agent.tpc_agent.or_bridge.parser import parse_query
from chinatravel.agent.tpc_agent.or_loop.core.ir import ConstraintIR, TaskIR
from chinatravel.agent.tpc_agent.or_loop.parse.llm_parser_auditor import audit_and_apply
from chinatravel.agent.tpc_agent.or_loop.scoring.deterministic_scorer import (
    _activity_satisfies_time_window,
)
from chinatravel.agent.tpc_agent.or_loop.tools.final_repair import _required_room_count
from chinatravel.environment.tools.transportation.apis import Transportation


class Phase2NaturalLanguageParserTests(unittest.TestCase):
    def parse(self, requirements):
        return parse_query(
            {
                "uid": "no-dsl-fixture",
                "start_city": "Nanjing",
                "target_city": "Guangzhou",
                "days": 2,
                "people_number": 2,
                "nature_language": (
                    "We are 2 people traveling from Nanjing to Guangzhou for 2 days.\n"
                    "Requirements:\n" + "\n".join(
                        "{}. {}".format(index, item)
                        for index, item in enumerate(requirements, start=1)
                    )
                ),
            },
            backbone_llm=None,
            use_llm=False,
        )

    def test_numbered_requirements_ignore_numeric_values_as_markers(self):
        task = self.parse(
            [
                "The trip must last 2 days.",
                "Keep transportation within the destination city within 74.",
                "Visit the following attractions: Night Cruise on the Moat, Suzhou Revolutionary Museum, and Sunset at the Mountain Gate.",
                "Keep the attraction ticket cost within 55.",
                "The intercity itinerary must include train.",
            ]
        )
        by_kind = {}
        for constraint in task.constraints:
            by_kind.setdefault(constraint.kind, []).append(constraint)
        self.assertEqual(by_kind["innercity_budget"][0].value, 74.0)
        self.assertEqual(by_kind["budget_attraction"][0].value, 55.0)
        self.assertEqual(
            by_kind["attraction_name"][0].value,
            [
                "Night Cruise on the Moat",
                "Suzhou Revolutionary Museum",
                "Sunset at the Mountain Gate",
            ],
        )
        self.assertEqual(by_kind["intercity_mode"][0].value, ["train"])
        self.assertFalse(any(constraint.kind == "unknown" for constraint in task.constraints))

    def test_phase2_templates_preserve_compound_types_and_exact_windows(self):
        task = self.parse(
            [
                "Do not include any of these attraction types: Red tourism sites.",
                "Include the following attraction types: Museum/Memorial Hall and natural scenery.",
                "Dine at Guangzhou Junye Hotel between 07:50 and 08:45.",
                "Each accommodation stay must reserve 2 rooms.",
                "Use only metro and taxi for transportation within the destination city.",
            ]
        )
        constraints = task.constraints
        required_types = next(
            constraint
            for constraint in constraints
            if constraint.kind == "attraction_type" and constraint.operator == "require_all"
        )
        self.assertEqual(required_types.value, ["Museum/Memorial Hall", "natural scenery"])
        window = next(constraint for constraint in constraints if constraint.kind == "visit_time_window")
        self.assertEqual(
            window.value,
            {
                "poi": "Guangzhou Junye Hotel",
                "start": "07:50",
                "end": "08:45",
                "activity_domain": "restaurant",
            },
        )
        self.assertEqual(next(c for c in constraints if c.kind == "room_count").value, 2)
        self.assertEqual(next(c for c in constraints if c.kind == "innercity_mode").value, ["walk"])

    def test_between_window_requires_activity_to_fit_inside(self):
        window = {"poi": "Example", "start": "07:50", "end": "08:45"}
        self.assertTrue(
            _activity_satisfies_time_window(
                {"start_time": "07:55", "end_time": "08:35"}, window
            )
        )
        self.assertFalse(
            _activity_satisfies_time_window(
                {"start_time": "07:40", "end_time": "08:50"}, window
            )
        )
        covering = {**window, "window_semantics": "activity_covers"}
        self.assertTrue(
            _activity_satisfies_time_window(
                {"start_time": "07:40", "end_time": "08:50"}, covering
            )
        )

    def test_explicit_room_count_overrides_people_derived_default(self):
        context = SimpleNamespace(
            task=SimpleNamespace(
                constraints=[ConstraintIR(kind="room_count", operator="eq", value=3)]
            )
        )
        self.assertEqual(_required_room_count(context), 3)

    def test_unknown_poi_route_returns_empty_instead_of_unpacking_string(self):
        transportation = Transportation(lang="en")
        self.assertEqual(
            transportation.goto(
                "Guangzhou",
                "definitely missing start",
                "definitely missing end",
                "09:00",
                "metro",
            ),
            [],
        )

    def test_compound_entity_names_and_stay_windows_remain_exact(self):
        task = self.parse(
            [
                "Do not include any of these attractions: Bird's Nest (National Stadium), China Science and Technology Museum, and Pop Mart City Park.",
                "Dine at the following restaurants: Beijing East Hotel · FEAST · Yitai Port and Chen's Small Intestine Restaurant (Nanheng Street Branch).",
                "Stay at Beijing LanWan International Hotel (Capital Airport Xinguozhan Branch) between 20:32 and 24:00.",
                "Keep the total activity and in-city transportation cost within 7889.",
            ]
        )
        attraction = next(c for c in task.constraints if c.kind == "attraction_name")
        restaurant = next(
            c
            for c in task.constraints
            if c.kind == "restaurant_name" and len(c.value) == 2
        )
        hotels = [c for c in task.constraints if c.kind == "hotel_name" and "forbid" not in c.operator]

        self.assertEqual(
            attraction.value,
            [
                "Bird's Nest (National Stadium)",
                "China Science and Technology Museum",
                "Pop Mart City Park",
            ],
        )
        self.assertEqual(
            restaurant.value,
            [
                "Beijing East Hotel · FEAST · Yitai Port",
                "Chen's Small Intestine Restaurant (Nanheng Street Branch)",
            ],
        )
        self.assertEqual(
            {tuple(c.value) for c in hotels},
            {("Beijing LanWan International Hotel (Capital Airport Xinguozhan Branch)",)},
        )
        budget = next(c for c in task.constraints if c.kind == "budget_total")
        self.assertEqual(budget.value, 7889.0)

    def test_llm_parser_auditor_calls_model_and_merges_supported_constraint(self):
        class AuditLLM:
            name = "served-qwen"

            def __init__(self):
                self.calls = 0

            def __call__(self, messages, one_line=False, json_mode=True):
                self.calls += 1
                return (
                    '{"status":"ok","missing_constraints":[{'
                    '"kind":"budget_attraction","operator":"leq","value":55,'
                    '"unit":"CNY","raw_text":"Keep attraction tickets within 55",'
                    '"confidence":0.95}],"suspect_constraints":[],'
                    '"tool_gap":{"needed":false}}'
                )

        query = {
            "uid": "audit-fixture",
            "start_city": "Nanjing",
            "target_city": "Guangzhou",
            "days": 2,
            "people_number": 2,
            "nature_language": "Keep attraction tickets within 55.",
        }
        task = TaskIR(
            uid="audit-fixture",
            start_city="Nanjing",
            target_city="Guangzhou",
            days=2,
            people_number=2,
            nature_language=query["nature_language"],
            raw_query=dict(query),
        )
        llm = AuditLLM()

        updated, report = audit_and_apply(query, task, backbone_llm=llm, enabled=True)

        self.assertEqual(llm.calls, 1)
        self.assertTrue(report["called"])
        merged = next(c for c in updated.constraints if c.kind == "budget_attraction")
        self.assertEqual(merged.operator, "leq")
        self.assertEqual(merged.value, 55)
        self.assertEqual(merged.source, "llm_parser_auditor")


if __name__ == "__main__":
    unittest.main()
