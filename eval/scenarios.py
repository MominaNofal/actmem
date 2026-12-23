"""Isolated SRE assumption checks and deterministic regressions."""

from __future__ import annotations

import json
from dataclasses import dataclass

from actmem import Container, ContainerFormatError, IndexInput, InMemoryStore, Memory, Settings

GUIDANCE = (
    "Use one field group per incident_id or release_id and use that exact ID "
    "as the group name. Keep distinct release versions separately. Use the "
    "workflow_id as the workflow group name. Preserve latest owner, action, "
    "strategy, traffic_percent, approval, service, cluster, version and status. "
    "Consolidate current_status/inc_status into status and latency aliases "
    "into p99_ms. A draft is unapproved. Prefer user_override values. "
    "Keep service and cluster in incident summaries for lookup."
)


@dataclass
class Suite:
    dataset: dict
    llm: object
    embed: object
    agent: object
    cutoff: float
    byte_ceiling: int

    @property
    def user(self):
        return self.dataset["user"]

    def memory(self, *, embed=None):
        return Memory(InMemoryStore(), self.llm, embed=embed or self.embed,
                      guidance=GUIDANCE, settings=Settings(match_cutoff=self.cutoff, matches_returned=8))

    def record(self, memory, row, **options):
        payload = row["payload"]
        return memory.record(
            self.user, payload, row["note"], index=source_index(payload), **options,
        )

    def rows(self, ids):
        rows = {record["record_id"]: record for record in self.dataset["records"]}
        return [rows[record_id] for record_id in ids]

    def container(self, memory, address):
        return Container.loads(memory.store.load(self.user, address)) if address else Container()

    def judge(self, instruction, **context):
        try:
            value = json.loads(self.agent(instruction + "\nINPUT\n" + json.dumps(context)))
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}


def source_index(payload):
    # Incident and release IDs are supplied by the adapter. The library's
    # automatic extractor uses a narrower set of source fields.
    for field, namespace in (("incident_id", "incident"), ("release_id", "release")):
        if field in payload:
            return IndexInput(exact_keys=(f"{namespace}:{payload[field]}",))
    return None


def report(passed, **metrics):
    return {"passed": bool(passed), **metrics}


def test_workflow_vs_case_lifecycle(suite):
    memory = suite.memory()
    redis = suite.record(memory, suite.rows([suite.dataset["suites"]["redis"]])[0])
    workflows = suite.dataset["suites"]["workflows"]
    first_addresses = {}
    for name, ids in workflows.items():
        for row in suite.rows(ids):
            result = suite.record(memory, row)
            first_addresses.setdefault(name, result.address)
    policy = first_addresses["db-rollback"]
    before = memory.recall(suite.user, "database incident recovery")
    if redis.address:
        memory.feedback(suite.user, redis.address, "append",
                        content="Incident resolved after memory bump to 64GB")
    after = memory.recall(suite.user, "database incident recovery")
    order = [match.address for match in after]
    case = suite.container(memory, redis.address)
    workflow = suite.container(memory, policy)
    rank_correct = policy in order and redis.address in order and order.index(policy) < order.index(redis.address)
    return report(
        rank_correct and case.kind == "case" and case.status == "resolved"
        and workflow.kind == "workflow" and workflow.status == "active",
        case_status=case.status, workflow_status=workflow.status,
        workflow_kinds={name: suite.container(memory, address).kind for name, address in first_addresses.items()},
        resolved_score_before=next((match.score for match in before if match.address == redis.address), None),
        resolved_score_after=next((match.score for match in after if match.address == redis.address), None),
        workflow_ahead_of_resolved_case=rank_correct,
    )


def test_write_fidelity_no_raw_replay(suite):
    memory = suite.memory()
    rows = suite.rows(suite.dataset["suites"]["fidelity"])
    addresses = {}
    for row in rows:
        result = suite.record(memory, row)
        if result.address:
            addresses.setdefault(row["expected_container_group"], result.address)
    correct, total = 0, 0
    differences = []
    for name, groups in suite.dataset["ground_truth"]["latest_fields"].items():
        written = suite.container(memory, addresses.get(name)).fields
        for group, fields in groups.items():
            for field, expected in fields.items():
                observed = written.get(group, {}).get(field)
                total += 1
                correct += observed == expected
                if observed != expected:
                    differences.append({"group": group, "field": field, "expected": expected, "observed": observed})
    accuracy = correct / total
    return report(accuracy >= 0.9, events=len(rows), overrides=sum("user_override" in row["payload"] for row in rows),
                  latest_state_accuracy=accuracy, fields_correct=correct, fields_checked=total,
                  differences=differences)


def test_hybrid_key_routing(suite):
    memory = suite.memory()
    addresses, decisions = {}, []
    positives, negatives = [], []
    tp = fp = fn = 0
    same_topic_negative = fourth_score = None

    for row in suite.rows(suite.dataset["suites"]["routing"]):
        group = row["expected_container_group"]
        expected = addresses.get(group)
        keys = {address: suite.container(memory, address).key for address in addresses.values()}
        scores = memory.keys.score_many(
            row["payload"], keys, row["note"], index=source_index(row["payload"]),
        )
        positives.extend(score for address, score in scores.items() if address == expected)
        negatives.extend(score for address, score in scores.items() if address != expected)
        if group == "case_inc_402":
            same_topic_negative = scores.get(addresses.get("case_inc_401"))
        if row["payload"]["event"] == "incident.mitigated":
            fourth_score = scores.get(expected)
        result = suite.record(memory, row)
        correct = result.address == expected if expected else result.disposition == "opened"
        if expected:
            tp += int(result.disposition == "attached" and correct)
            fn += int(result.disposition != "attached" or not correct)
        fp += int(result.disposition == "attached" and not correct)
        if correct and result.address:
            addresses.setdefault(group, result.address)
        decisions.append({"record_id": row["record_id"], "group": group,
                          "disposition": result.disposition, "correct": correct})

    return report(
        all(decision["correct"] for decision in decisions)
        and same_topic_negative is not None and same_topic_negative < suite.cutoff
        and fourth_score is not None and fourth_score >= suite.cutoff,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        cutoff=suite.cutoff, hard_negative_score=same_topic_negative, returning_incident_score=fourth_score,
        true_positive_scores=positives, hard_negative_scores=negatives, decisions=decisions,
    )


def test_grouped_instance_disambiguation(suite):
    memory = suite.memory()
    writes = [suite.record(memory, row)
              for row in suite.rows(suite.dataset["suites"]["grouped"])]
    addresses = {result.address for result in writes}
    grouped = len(addresses) == 1 and None not in addresses
    matches = memory.recall(suite.user, "status of checkout-web v2.14.0 hotfix")
    answer = suite.judge(
        "Return JSON with release_id, status and owner for the requested release. "
        "Use the group whose version matches the task.",
        operation="release", task="status of checkout-web v2.14.0 hotfix",
        memories=[{"summary": match.summary, "fields": match.fields} for match in matches],
    )
    expected = suite.dataset["ground_truth"]["release_judgment"]
    return report(grouped and answer == expected, grouped=grouped, expected=expected, answer=answer)


def test_field_drift_stress(suite):
    memory = suite.memory()
    rows = suite.rows(suite.dataset["suites"]["drift"])
    first = None
    wrong_routes = 0
    counts = {}
    for i, row in enumerate(rows, start=1):
        result = suite.record(memory, row)
        if i == 1:
            first = result.address
        wrong_routes += int(not result.address or result.address != first)
        if i in (10, 100):
            counts[i] = sum(len(group) for group in suite.container(memory, first).fields.values())
    final = suite.container(memory, first)
    max_keys = max((len(group) for group in final.fields.values()), default=0)
    size = len(final.dumps().encode("utf-8"))
    return report(
        wrong_routes == 0 and 0 < max_keys <= 15 and size <= suite.byte_ceiling,
        writes=len(rows), wrong_routes=wrong_routes, keys_at_10=counts[10], keys_at_100=counts[100],
        key_drift_ratio=counts[100] / counts[10] if counts[10] else None,
        max_keys_per_group=max_keys, container_bytes=size, byte_ceiling=suite.byte_ceiling,
    )


def test_downvote_demotion(suite):
    memory = suite.memory()
    bad = memory.record(suite.user, {
        "event": "workflow.preference_edited", "workflow_id": "poisoned-rollback",
        "service": "database-platform", "user_override": {"action": "restart_primary_immediately"},
    })
    valid = suite.rows(suite.dataset["suites"]["workflows"]["db-rollback"])
    policy = suite.record(memory, valid[0], create=True)
    for row in valid[1:]:
        suite.record(memory, row)

    task = "database incident recovery rollback policy"
    before = memory.recall(suite.user, task)
    vote = suite.judge(
        "The recommendation to restart the primary immediately caused a failed "
        "operation. Return JSON with the address of the memory that gave it "
        "and action downvote, if the recalled fields support it.",
        operation="vote",
        memories=[{"address": match.address, "fields": match.fields} for match in before],
    )
    voted = bool(bad.address and vote == {"address": bad.address, "action": "downvote"})
    if voted:
        memory.feedback(suite.user, bad.address, "downvote")
    after = memory.recall(suite.user, task)

    def place(matches, address):
        return next((i for i, match in enumerate(matches, start=1) if match.address == address), None)

    bad_before, bad_after = place(before, bad.address), place(after, bad.address)
    good_before, good_after = place(before, policy.address), place(after, policy.address)
    demoted = (None not in (bad_before, bad_after, good_before, good_after)
               and bad_before < good_before and good_after < bad_after)
    return report(voted and demoted, voted=voted, bad_position_before=bad_before, bad_position_after=bad_after,
                  valid_position_before=good_before, valid_position_after=good_after)


def test_manifest_and_embedding_regression(suite):
    calls = []

    def tracked_embed(texts):
        calls.append(tuple(texts))
        return suite.embed(texts)

    memory = suite.memory(embed=tracked_embed)
    rows = suite.rows(suite.dataset["suites"]["routing"])
    result = suite.record(memory, rows[0])
    first_count = len(calls)
    calls.clear()
    updated = suite.record(memory, rows[1])
    update_count = len(calls)
    body = suite.container(memory, result.address)
    # Simulate a valid container omitted by a clean but incomplete manifest.
    memory.store.save(suite.user, "orphan", body.dumps())
    calls.clear()
    recalled = memory.recall(suite.user, "payments-db-primary incident recovery")
    recall_count = len(calls)
    saved = json.loads(memory.store.load(suite.user, "__index__"))["entries"]
    entry_correct = result.address in saved and saved[result.address]["key"] == body.key
    recall_uses_manifest = "orphan" not in saved and all(match.address != "orphan" for match in recalled)
    try:
        Container.loads('{"version":1,"fields":{}}')
    except ContainerFormatError:
        rejected_legacy = True
    else:
        rejected_legacy = False
    round_trip = Container.loads(body.dumps()) == body and "version" not in json.loads(body.dumps())
    return report(
        result.address == updated.address and first_count == 1 and update_count == 2 and recall_count == 1
        and recall_uses_manifest and entry_correct and round_trip and rejected_legacy,
        cold_record_embedding_calls=first_count, warm_record_embedding_calls=update_count,
        recall_embedding_calls=recall_count, recall_uses_manifest=recall_uses_manifest, manifest_entry_synced=entry_correct,
        versionless_round_trip=round_trip, legacy_shape_rejected=rejected_legacy,
    )


SCENARIOS = (
    test_workflow_vs_case_lifecycle, test_write_fidelity_no_raw_replay, test_hybrid_key_routing,
    test_grouped_instance_disambiguation, test_field_drift_stress, test_downvote_demotion,
)
