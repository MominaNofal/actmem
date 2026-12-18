"""Regression coverage for semantic retrieval and verified routing."""

import json
import unittest

from actmem import Container, IndexInput, InMemoryStore, Memory, PlaceholderKeys


def model(prompt):
    if prompt.startswith("Generate two searchable descriptions"):
        event = json.loads(prompt.split("\n", 1)[1])["record"]
        return json.dumps({
            "task_description": event["title"],
            "applicability_description": "repair missing metering",
            # Only the integration should be able to set either of these.
            "exact_keys": ["task:invented"],
            "signals": {"gap": "partial"},
        })
    if prompt.endswith("UPDATED FIELDS\n"):
        return '{"repair": {"status": "saved"}}'
    return "Saved repair."


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory(InMemoryStore(), model)

    def test_confirmed_update_changes_routing_and_preserves_address(self):
        event = {"title": "repair missing metering"}
        saved = self.memory.record(
            "ops", event, index=IndexInput(exact_keys=("task:1842",)),
        )
        partial = IndexInput(signals={"gap": "partial"})
        self.assertEqual(self.memory.record("ops", event, index=partial).disposition, "pending")
        locator = {"system": "editor", "locator": {"event_id": "e1"}}
        self.memory.feedback(
            "ops", saved.address, "append",
            index=IndexInput(
                applicability_description="preserve existing billing rows",
                signals=partial.signals,
                evidence=(locator,),
            ),
        )
        report = {"title": "fill the missing slice without rewriting invoices"}
        self.assertEqual(self.memory.record("ops", report, index=partial).address, saved.address)
        self.assertEqual(self.memory.record("ops", event).disposition, "pending")
        near_match = IndexInput(signals={"gap": "full"})
        self.assertEqual(self.memory.record("ops", event, index=near_match).disposition, "pending")
        result = self.memory.recall("ops", "preserve existing billing rows")[0]
        self.assertEqual(result.index.evidence, (locator,))
        self.assertEqual(result.index.exact_keys, ("task:1842",))

    def test_references_and_other_task_identifiers_do_not_attach(self):
        event = {"title": "repair missing metering"}
        saved = self.memory.record(
            "ops", event, index=IndexInput(
                exact_keys=("task:1842",), references=("incident:729",),
                signals={"gap": "partial"},
            ),
        )
        query = IndexInput(exact_keys=("task:9999",), references=("incident:729",),
                           signals={"gap": "partial"})
        pending = self.memory.record("ops", event, index=query)
        self.assertEqual(pending.disposition, "pending")
        self.assertIn("task identity", pending.candidates[0].reasons.conflicting)
        self.assertEqual(self.memory.record(
            "ops", event, index=IndexInput(exact_keys=("task:1842",)),
        ).address, saved.address)

    def test_competing_matches_stay_pending(self):
        event = {"title": "repair missing metering"}
        one = IndexInput(exact_keys=("task:1",), signals={"gap": "partial"})
        two = IndexInput(exact_keys=("task:2",), signals={"gap": "partial"})
        self.memory.record("ops", event, index=one)
        self.memory.record("ops", event, index=two, create=True)
        ambiguous = self.memory.record("ops", event, index=IndexInput(signals={"gap": "partial"}))
        self.assertEqual(ambiguous.disposition, "pending")
        self.assertEqual(len(ambiguous.candidates), 2)
        self.assertEqual(self.memory.record("ops", event, index=IndexInput(
            exact_keys=("task:1", "task:2"),
        ), create=True).disposition, "pending")
        self.assertEqual(self.memory.recall("other", "repair missing metering"), [])

    def test_placeholder_keys_remain_readable_and_custom_keys_still_join(self):
        event = {"title": "repair missing metering"}
        legacy = PlaceholderKeys()
        self.memory.store.save("ops", "old", Container(key=legacy.key(event)).dumps())
        self.assertGreater(self.memory.recall("ops", "repair missing metering")[0].score, 0)
        old_mode = Memory(self.memory.store, model, keys=legacy)
        self.assertEqual(old_mode.record("ops", event).address, "old")
        self.assertEqual(self.memory.record("ops", event, address="old").address, "old")
        self.assertIsNotNone(self.memory.recall("ops", "repair")[0].index)

    def test_invalid_index_response_uses_source_title(self):
        def fields_only(prompt):
            if prompt.startswith("Generate two searchable descriptions"):
                return "{"
            return model(prompt)
        memory = Memory(InMemoryStore(), fields_only)
        memory.record("ops", {"task": {"title": "Recover February usage"}})
        self.assertEqual(memory.recall("ops", "February")[0].index.task_description,
                         "Recover February usage")
