"""Generate the frozen SRE replay and its ground truth."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

DATASET = Path(__file__).with_name("datasets") / "sre_v1.json"
EPOCH = datetime(2026, 2, 12, 17, tzinfo=timezone.utc)


def generate() -> dict:
    records = []
    suites = {"fidelity": [], "routing": [], "grouped": [], "drift": []}

    def add(note, group, payload, *, use=()):
        record_id = f"rec_{len(records) + 1:03}"
        records.append({
            "record_id": record_id,
            "note": note,
            "expected_container_group": group,
            "payload": {
                "occurred_at": (EPOCH + timedelta(minutes=len(records))).isoformat(),
                **payload,
            },
        })
        for scenario in use:
            suites[scenario].append(record_id)
        return record_id

    workflow_seeds = {}
    for workflow_id, service, edits in (
        ("db-rollback", "database-platform", [
            {"prohibited_sql": ["DROP", "TRUNCATE"]},
            {"snapshot_required": True},
            {"approval_channel": "#db-ops"},
        ]),
        ("canary-gate", "payments-api", [
            {"traffic_percentages": [5, 25, 100]},
            {"soak_minutes": 15},
        ]),
        ("alert-triage", "checkout-web", [
            {"staging_silence": "18:00 PST for non-critical only"},
            {"p1_channel": "#checkout-war-room"},
        ]),
    ):
        workflow_seeds[workflow_id] = [
            add("slack.workflow.updated", f"workflow_{workflow_id}", {
                "event": "workflow.preference_edited", "workflow_id": workflow_id,
                "service": service, "user_override": override,
            })
            for override in edits
        ]

    redis = add("datadog.alert.triggered", "case_inc_390", {
        "event": "incident.opened", "incident_id": "INC-390", "service": "session-cache-01",
        "cluster": "us-east-1", "symptom": "Redis OOM crash", "status": "investigating",
    })
    incident_start = {
        "event": "incident.opened", "severity": "P1",
        "symptom": "High p99 latency on database read requests", "status": "investigating",
    }
    incident_401 = {
        "incident_id": "INC-401", "service": "payments-db-primary", "cluster": "us-east-1",
    }
    incident_history = [
        incident_start,
        {"event": "incident.action_drafted", "agent_draft": {"action": "restart_primary"}},
        {"event": "incident.action_edited", "user_override": {
            "action": "promote_read_replica", "reason": "Avoid 90s write downtime during peak traffic",
        }},
        {"event": "incident.mitigated", "status": "mitigated"},
        {"event": "incident.monitoring", "status": "monitoring", "owner": "db-primary-oncall"},
        {"event": "incident.metric_updated", "p99_ms": 460},
        {"event": "incident.metric_updated", "p99_ms": 290},
        {"event": "incident.note_added", "note": "Read-replica traffic stable"},
        {"event": "incident.metric_updated", "latency_p99_ms": 180},
        {"event": "incident.note_added", "note": "Continue monitoring through peak"},
    ]
    for i, event in enumerate(incident_history):
        if i == 3:
            add("pagerduty.incident.updated", "case_inc_402", {
                **incident_start, "incident_id": "INC-402",
                "service": "payments-db-analytics", "cluster": "us-west-2",
            }, use=("routing",))
        add("pagerduty.incident.updated", "case_inc_401", {
            **incident_401, **event,
        }, use=("fidelity", "routing") if i < 4 else ("fidelity",))

    release_history = [
        {"event": "release.created", "status": "queued", "owner": "release-bot"},
        {"event": "release.plan_drafted", "agent_draft": {"strategy": "full_rollout"}},
        {"event": "release.plan_edited", "user_override": {"strategy": "canary"}},
        {"event": "release.canary_started", "status": "soaking", "traffic_percent": 5},
        {"event": "release.metric_sampled", "error_rate": 0.002},
        {"event": "release.owner_edited", "user_override": {"owner": "checkout-oncall"}},
        {"event": "release.approved", "approval": "approved"},
        {"event": "release.traffic_shifted", "traffic_percent": 25},
        {"event": "release.metric_sampled", "error_rate": 0.001},
        {"event": "release.promoted", "status": "promoted", "traffic_percent": 100},
    ]
    for i, event in enumerate(release_history):
        if i == 2:
            add("github.deployment_status", "case_checkout_releases", {
                "event": "release.created", "release_id": "REL-89", "service": "checkout-web",
                "version": "v2.15.0", "release_type": "feature", "status": "soaking",
                "owner": "checkout-feature-team",
            }, use=("grouped",))
        add("github.deployment_status", "case_checkout_releases", {
            **event, "release_id": "REL-88", "service": "checkout-web",
            "version": "v2.14.0", "release_type": "hotfix",
        }, use=("fidelity", "grouped"))

    status_names = ("status", "current_status", "inc_status")
    latency_names = ("p99_ms", "latency_p99_ms", "latency_ms_p99")
    for i in range(100):
        add("datadog.incident.sampled", "case_inc_401", {
            "event": "incident.telemetry_updated", **incident_401,
            status_names[i % 3]: "monitoring" if i % 2 else "mitigated",
            latency_names[i % 3]: 150 + i % 20,
            "note": f"Monitoring sample {i + 1}",
        }, use=("drift",))

    return {
        "user": "sre-oncall-us",
        "records": records,
        "suites": {**suites, "workflows": workflow_seeds, "redis": redis},
        "ground_truth": {
            "latest_fields": {
                "case_inc_401": {"INC-401": {
                    "action": "promote_read_replica", "status": "monitoring", "p99_ms": "180",
                    "service": "payments-db-primary", "cluster": "us-east-1",
                    "owner": "db-primary-oncall",
                }},
                "case_checkout_releases": {"REL-88": {
                    "status": "promoted", "owner": "checkout-oncall", "strategy": "canary",
                    "traffic_percent": "100", "version": "v2.14.0", "approval": "approved",
                }},
            },
            "release_judgment": {"release_id": "REL-88", "status": "promoted", "owner": "checkout-oncall"},
        },
    }


if __name__ == "__main__":
    DATASET.write_text(json.dumps(generate(), indent=2) + "\n", encoding="utf-8")
    print(DATASET)
