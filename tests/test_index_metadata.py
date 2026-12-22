"""Regression coverage for hybrid routing metadata."""

import json
import unittest

from actmem import HybridKeys, IndexInput, InMemoryStore, Memory


def model(prompt):
    return json.dumps({
        "kind": "case",
        "status": "active",
        "fields": {"repair": {"status": "saved"}},
        "summary": "Saved repair.",
        # Only the integration should be able to set either of these.
        "exact_keys": ["task:invented"],
        "signals": {"gap": "partial"},
    })


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory(InMemoryStore(), model, embed=lambda texts: [[1.0] for _ in texts])

    def test_confirmed_update_changes_routing_and_preserves_address(self):
        event = {"title": "repair missing metering"}
        saved = self.memory.record(
            "ops", event, index=IndexInput(exact_keys=("task:1842",)),
        )
        partial = IndexInput(signals={"gap": "partial"})
        self.assertEqual(self.memory.record("ops", event, index=partial, create=False).disposition, "pending")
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
        self.assertEqual(self.memory.record("ops", event, create=False).disposition, "pending")
        near_match = IndexInput(signals={"gap": "full"})
        self.assertEqual(self.memory.record("ops", event, index=near_match, create=False).disposition, "pending")
        result = self.memory.recall("ops", "preserve existing billing rows")[0]
        self.assertEqual(result.index.evidence, (locator,))
        self.assertEqual(result.index.exact_keys, ("task:1842",))

    def test_different_identifiers_share_memory_when_the_score_qualifies(self):
        event = {"title": "repair missing metering"}
        saved = self.memory.record(
            "ops", event, index=IndexInput(
                exact_keys=("task:1842",), references=("incident:729",),
                signals={"gap": "partial"},
            ),
        )
        query = IndexInput(exact_keys=("task:9999",), references=("incident:729",),
                           signals={"gap": "partial"})
        self.assertEqual(self.memory.recall("ops", query)[0].score, 1.0)
        self.assertEqual(self.memory.record("ops", event, index=query).address, saved.address)
        self.assertEqual(self.memory.record(
            "ops", event, index=IndexInput(exact_keys=("task:1842",)),
        ).address, saved.address)

    def test_competing_matches_stay_pending(self):
        event = {"title": "repair missing metering"}
        one = IndexInput(exact_keys=("task:1",), signals={"gap": "partial"})
        two = IndexInput(exact_keys=("task:2",), signals={"gap": "partial"})
        self.memory.record("ops", event, index=one)
        self.memory.record("ops", event, index=two, create=True)
        ambiguous = self.memory.record(
            "ops", event, index=IndexInput(signals={"gap": "partial"}), create=False,
        )
        self.assertEqual(ambiguous.disposition, "pending")
        self.assertEqual(len(ambiguous.candidates), 2)
        self.assertEqual(self.memory.recall("other", "repair missing metering"), [])

    def test_default_hybrid_attachments_and_review_override(self):
        record = {"title": "repair missing usage"}
        opened = self.memory.record("ops", record)
        self.assertEqual(self.memory.record("ops", record).address, opened.address)
        self.assertEqual(self.memory.record("ops", record, create=False).disposition, "pending")

    def test_default_requires_embed_and_uses_hybrid(self):
        with self.assertRaisesRegex(ValueError, "embedding function"):
            Memory(InMemoryStore(), model)
        self.assertIsInstance(self.memory.keys, HybridKeys)

    def test_custom_workflow_id_and_applicability(self):
        supplied = IndexInput(
            exact_keys=("workflow:usage-repair",),
            applicability_description="fill gaps in billed usage",
        )
        result = self.memory.record("ops", {"title": "save repair workflow"}, index=supplied)
        match = self.memory.recall("ops", "workflow:usage-repair")[0]
        self.assertEqual(match.address, result.address)
        self.assertEqual(match.reasons.exact_keys, supplied.exact_keys)
        self.assertEqual(match.index.applicability_description, supplied.applicability_description)
