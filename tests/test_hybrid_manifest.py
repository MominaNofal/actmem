"""Regression tests for persisted vectors, manifest reads, and lifecycle writes."""

import json
import math
import unittest
from unittest.mock import Mock, patch

from actmem import Container, ContainerFormatError, HybridKeys, InMemoryStore, Memory, Settings
from actmem.store import INDEX_ADDRESS


class CountingStore(InMemoryStore):
    def __init__(self):
        super().__init__()
        self.loads = []
        self.lists = 0

    def load(self, user, address):
        self.loads.append(address)
        return super().load(user, address)

    def list(self, user):
        self.lists += 1
        return super().list(user)


class Model:
    def __init__(self):
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        payload = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
        record = payload.get("record", {})
        return json.dumps({
            "kind": record.get("kind", payload["current"]["kind"]),
            "status": "resolved" if payload.get("feedback") == "close it" else "active",
            "fields": {"saved": {"decision": "preserve the existing rows"}},
            "summary": "Retain the current rows",
        })


class Embed:
    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [[3.0, 4.0] for _ in texts]


class HybridAndManifestTests(unittest.TestCase):
    def test_skip_without_a_match_leaves_the_store_empty(self):
        store = CountingStore()
        llm = Mock(return_value='{"skip": true}')
        embed = Embed()
        memory = Memory(store, llm, embed=embed)

        result = memory.record("user", {"event": "heartbeat"})

        self.assertEqual(result.disposition, "skipped")
        self.assertIsNone(result.address)
        self.assertEqual(store.list("user"), [])
        self.assertEqual(embed.calls, [])
        llm.assert_called_once()
        self.assertIn('{"skip": true}', llm.call_args.args[0])

    def test_skip_with_a_match_leaves_the_container_and_index_intact(self):
        store = CountingStore()
        embed = Embed()
        memory = Memory(store, Model(), embed=embed)
        observation = {"task_id": "A", "status": "saved"}
        opened = memory.record("user", observation)
        original = store.load("user", opened.address)
        manifest = store.load("user", INDEX_ADDRESS)
        embed.calls.clear()
        memory.llm = Mock(return_value='{"skip": true}')

        with patch.object(store, "save", wraps=store.save) as save:
            result = memory.record("user", observation)

        self.assertEqual(result.disposition, "skipped")
        self.assertIsNone(result.address)
        self.assertEqual([candidate.address for candidate in result.candidates], [opened.address])
        save.assert_not_called()
        memory.llm.assert_called_once()
        self.assertEqual(len(embed.calls), 1)
        self.assertEqual(store.load("user", opened.address), original)
        self.assertEqual(store.load("user", INDEX_ADDRESS), manifest)
        self.assertEqual(Container.loads(original).write_count, 1)

    def test_builds_missing_manifest_and_then_reads_only_top_match(self):
        store = CountingStore()
        embed = Embed()
        keys = HybridKeys(embed)
        for loan in ("A", "B", "C"):
            store.save("user", loan, Container(key=keys.key({"loan_id": loan}), summary=loan).dumps())
        memory = Memory(store, Model(), keys=keys, settings=Settings(matches_returned=1))
        self.assertEqual(memory.recall("user", "loan:A")[0].address, "A")
        self.assertEqual(store.lists, 1)
        store.loads.clear()
        cold_embed = Embed()
        restarted = Memory(store, Model(), keys=HybridKeys(cold_embed), settings=Settings(matches_returned=1))
        self.assertEqual(restarted.recall("user", "loan:B")[0].address, "B")
        self.assertEqual(store.loads, [INDEX_ADDRESS, "B"])
        self.assertEqual(store.lists, 1)
        self.assertEqual(cold_embed.calls, [["loan:B"]])

    def test_container_round_trips_without_a_version_field(self):
        container = Container(kind="workflow", status="resolved", write_count=2)
        serialized = container.dumps()
        self.assertNotIn("version", json.loads(serialized))
        self.assertEqual(Container.loads(serialized), container)
        with self.assertRaises(ContainerFormatError):
            Container.loads('{"version": 1, "key": "", "fields": {}}')

    def test_record_uses_post_write_vector_and_groups_distinct_ids(self):
        embed = Embed()
        store = CountingStore()
        llm = Model()
        memory = Memory(store, llm, keys=HybridKeys(embed))
        first = memory.record("user", {"loan_id": "A", "memo": "working capital"})
        second = memory.record("user", {"loan_id": "B", "memo": "working capital"})
        self.assertEqual(first.address, second.address)
        self.assertEqual(llm.calls, 2)
        self.assertIn("Retain the current rows", embed.calls[-1][0])
        self.assertEqual(embed.calls[-1], ["Retain the current rows\nsaved"])
        stored = Container.loads(store.load("user", second.address))
        serialized_key = json.loads(stored.key)
        self.assertAlmostEqual(math.hypot(*serialized_key["vec"]), 1.0)
        self.assertEqual(serialized_key["ids"], ["loan:A", "loan:B"])
        store.loads.clear()
        embed.calls.clear()
        result = memory.record("user", {"loan_id": "A", "memo": "updated"}, note="loan note")
        self.assertEqual(result.address, first.address)
        self.assertEqual(store.loads, [INDEX_ADDRESS, first.address])
        self.assertEqual(store.lists, 1)
        self.assertEqual(len(embed.calls), 2)
        self.assertTrue(embed.calls[0][0].startswith("loan note\n"))

    def test_default_hybrid_vectors_and_ids_survive_restart(self):
        store = CountingStore()
        embed = Embed()
        llm = Model()
        memory = Memory(store, llm, embed=embed)
        result = memory.record("user", {"taskId": 17, "title": "Review working capital"})
        self.assertEqual(llm.calls, 1)
        self.assertEqual(json.loads(Container.loads(store.load("user", result.address)).key)["ids"], ["task:17"])
        self.assertEqual(memory.record("user", {"task_id": 17}).address, result.address)
        cold_embed = Embed()
        restarted = Memory(store, Model(), embed=cold_embed)
        match = restarted.recall("user", "assess financing")[0]
        self.assertEqual(match.address, result.address)
        self.assertEqual(cold_embed.calls, [["assess financing"]])

    def test_append_and_vote_sync_lifecycle_and_ranking(self):
        store = CountingStore()
        llm = Model()
        memory = Memory(store, llm, keys=HybridKeys(Embed()), settings=Settings(recall_min_score=0.1))
        first = memory.record("user", {"loan_id": "A", "kind": "workflow"})
        second = memory.record("user", {"loan_id": "B"}, create=True)
        original_key = Container.loads(store.load("user", first.address)).key
        memory.feedback("user", first.address, "append", content="close it")
        self.assertEqual(Container.loads(store.load("user", first.address)).key, original_key)
        memory.feedback("user", first.address, "+1")
        self.assertEqual(llm.calls, 3)
        stored = Container.loads(store.load("user", first.address))
        self.assertEqual((stored.kind, stored.status, stored.write_count), ("workflow", "resolved", 3))
        entry = json.loads(store.load("user", INDEX_ADDRESS))["entries"][first.address]
        self.assertEqual((entry["standing"], entry["status"], entry["kind"]), (1.0, "resolved", "workflow"))
        self.assertEqual(memory.recall("user", "working capital")[0].address, second.address)
        ranked = memory.recall("user", "loan:A")
        self.assertEqual([match.address for match in ranked], [second.address, first.address])
        self.assertGreater(ranked[1].score, ranked[0].score)
        embed = Embed()
        memory.keys = HybridKeys(embed)
        memory.feedback("user", first.address, "append", refresh_key=True)
        self.assertEqual(len(embed.calls), 1)

    def test_clean_manifest_leaves_unindexed_containers_out_of_matching(self):
        store = CountingStore()
        memory = Memory(store, Model(), embed=Embed(), settings=Settings(matches_returned=1))
        kept = memory.record("user", {"task_id": "kept"})
        orphan = Container(key=memory.keys.key({"task_id": "orphan"}), summary="Orphan")
        store.save("user", "orphan", orphan.dumps())
        store.loads.clear()
        self.assertEqual(memory.recall("user", "task:orphan")[0].address, kept.address)
        self.assertEqual(store.loads, [INDEX_ADDRESS, kept.address])
        store.loads.clear()
        self.assertEqual(memory.record("user", {"task_id": "orphan"}).address, kept.address)
        self.assertEqual(store.loads, [INDEX_ADDRESS, kept.address])
        self.assertEqual(store.lists, 1)
        self.assertNotIn("orphan", json.loads(store.load("user", INDEX_ADDRESS))["entries"])

    def test_an_exact_identifier_cannot_route_an_unrelated_record(self):
        def embed(texts):
            return [[0.0, 1.0] if "bank fee" in text else [1.0, 0.0] for text in texts]

        memory = Memory(InMemoryStore(), Model(), embed=embed)
        loan = memory.record("user", {"loan_id": "A", "memo": "loan setup"})
        fee = memory.record("user", {"loan_id": "A", "memo": "bank fee"})
        self.assertEqual(fee.disposition, "opened")
        self.assertNotEqual(loan.address, fee.address)

    def test_identifier_boost_and_bounded_standing(self):
        store = InMemoryStore()
        memory = Memory(store, Model(), embed=Embed())
        loan = memory.record("user", {"loan_id": "A"})
        record = Container.loads(store.load("user", loan.address))
        self.assertAlmostEqual(memory.keys.score("loan:A", record.key), 1.15)
        self.assertAlmostEqual(memory.keys.score("loan:B", record.key), 1.0)
        after = memory.recall("user", "loan:A")[0]
        after.standing = 1000000
        self.assertAlmostEqual(memory._rank(after), after.score + 0.15)
        after.standing = -1000000
        self.assertAlmostEqual(memory._rank(after), after.score - 0.15)

    def test_failed_manifest_commit_is_recovered(self):
        class FailingStore(CountingStore):
            fail_next_commit = False

            def save(self, user, address, value):
                if self.fail_next_commit and address == INDEX_ADDRESS and "entries" in value:
                    self.fail_next_commit = False
                    raise OSError("manifest write failed")
                super().save(user, address, value)

        store = FailingStore()
        memory = Memory(store, Model(), embed=Embed())
        memory.recall("user", "initialize")
        store.fail_next_commit = True
        with self.assertRaises(OSError):
            memory.record("user", {"task_id": "A"})
        restarted = Memory(store, Model(), embed=Embed())
        matches = restarted.recall("user", "task:A")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].index.exact_keys, ("task:A",))
        self.assertIn(matches[0].address, json.loads(store.load("user", INDEX_ADDRESS))["entries"])

    def test_invalid_write_is_retried_without_changing_memory(self):
        store = CountingStore()
        memory = Memory(store, Model(), embed=Embed())
        result = memory.record("user", {"task_id": "A"})
        original = store.load("user", result.address)
        calls = []

        def invalid_write(prompt):
            calls.append(prompt)
            return '{"kind":"unknown"}'

        memory.llm = invalid_write
        with self.assertLogs("actmem", level="WARNING"):
            self.assertEqual(memory.record("user", {"task_id": "A"}).disposition, "write_failed")
        self.assertEqual(len(calls), 2)
        self.assertEqual(store.load("user", result.address), original)
