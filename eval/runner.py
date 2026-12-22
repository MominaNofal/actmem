"""Run the SRE replay with deterministic fixtures or supplied model callables."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from eval.generator import DATASET, generate  # noqa: E402
from eval.scenarios import SCENARIOS, Suite, test_manifest_and_embedding_regression  # noqa: E402


def fixture_embed(texts):
    vectors = []
    for text in texts:
        text = text.lower()
        vector = [0.0] * 8
        # Service and region cues separate the two database incidents.
        # Incident and release identifiers are never used by this embedder.
        if "payments-db-primary" in text or ("us-east-1" in text and "high p99" in text):
            vector[0], vector[1] = 0.6, 0.8
        elif "payments-db-analytics" in text or "us-west-2" in text:
            vector[0], vector[2] = 0.6, 0.8
        elif "payments-api" in text or "canary-gate" in text:
            vector[4] = 1.0
        elif "alert-triage" in text or ("workflow.preference_edited" in text and "checkout-web" in text):
            vector[5] = 1.0
        elif "checkout-web" in text or "github.deployment_status" in text:
            vector[6] = 1.0
        elif "session-cache-01" in text or "redis oom" in text:
            vector[7] = 1.0
        elif text == "database incident recovery":
            vector[3] = vector[7] = 1.0
        else:
            vector[3] = 1.0
        vectors.append(vector)
    return vectors


def fixture_writer(prompt):
    data = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
    current = data["current"]
    fields, kind, status = current["fields"], current["kind"], current["status"]
    if "feedback" in data:
        if "resolved" in data["feedback"].lower():
            status = "resolved"
            for group in fields.values():
                group["status"] = "resolved"
                group["resolution"] = data["feedback"]
    else:
        record = data["record"]
        group_name = record.get("incident_id") or record.get("release_id") or record["workflow_id"]
        group = fields.setdefault(group_name, {})
        kind = "workflow" if "workflow_id" in record else "case"
        updates = dict(record)
        updates.update(record.get("user_override", {}))
        aliases = {
            "latency_p99_ms": "p99_ms", "latency_ms_p99": "p99_ms",
            "current_status": "status", "inc_status": "status",
        }
        for source_name, value in updates.items():
            name = aliases.get(source_name, source_name)
            if name in {
                "service", "cluster", "status", "p99_ms", "owner", "action", "strategy",
                "traffic_percent", "version", "approval", "snapshot_required", "prohibited_sql",
                "approval_channel", "traffic_percentages", "soak_minutes", "staging_silence", "p1_channel",
            }:
                group[name] = value if isinstance(value, str) else json.dumps(value)
    summary = "; ".join(
        f"{name} for {group.get('service', 'operations')} in {group.get('cluster', 'global')}"
        for name, group in fields.items()
    )
    return json.dumps({"kind": kind, "status": status, "fields": fields, "summary": summary})


def fixture_agent(prompt):
    data = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
    for memory in data["memories"]:
        for group, fields in memory["fields"].items():
            if data["operation"] == "release" and fields.get("version") in data["task"].split():
                return json.dumps({"release_id": group, "status": fields.get("status"), "owner": fields.get("owner")})
            if data["operation"] == "vote" and fields.get("action") == "restart_primary_immediately":
                return json.dumps({"address": memory["address"], "action": "downvote"})
    return "{}"


def percentile(values, fraction):
    values = sorted(values)
    position = fraction * (len(values) - 1)
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (position - low) * (values[high] - values[low])


def calibration(routing):
    positives = routing["true_positive_scores"]
    negatives = routing["hard_negative_scores"]
    if not positives or not negatives:
        return {"question": "More positive and negative comparisons are needed.", "recommended_match_cutoff": None}
    positive_p05 = percentile(positives, 0.05)
    negative_p95 = percentile(negatives, 0.95)
    return {
        "positive_p05": positive_p05, "negative_p95": negative_p95,
        "separable_at_tails": positive_p05 > negative_p95,
        "recommended_match_cutoff": (positive_p05 + negative_p95) / 2,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("deterministic", "live"), default="deterministic")
    parser.add_argument("--models", help="importable module exporting llm, embed, and optionally agent")
    parser.add_argument("--cutoff", type=float, default=0.72)
    parser.add_argument("--byte-ceiling", type=int, default=16384)
    parser.add_argument("--json", action="store_true", help="emit the complete report as JSON")
    args = parser.parse_args(argv)
    if args.byte_ceiling < 1 or args.cutoff < 0 or not math.isfinite(args.cutoff):
        parser.error("--byte-ceiling must be positive and --cutoff finite and nonnegative")
    if args.mode == "live" and not args.models:
        parser.error("--mode live requires --models MODULE")
    start = perf_counter()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    if args.mode == "live":
        models = importlib.import_module(args.models)
        llm, embed, agent = models.llm, models.embed, getattr(models, "agent", models.llm)
    else:
        llm, embed, agent = fixture_writer, fixture_embed, fixture_agent
    suite = Suite(dataset, llm, embed, agent, args.cutoff, args.byte_ceiling)
    results = {test.__name__: test(suite) for test in SCENARIOS}
    if args.mode == "deterministic":
        results["test_manifest_and_embedding_regression"] = test_manifest_and_embedding_regression(suite)
        results["test_frozen_dataset"] = {"passed": dataset == generate(), "records": len(dataset["records"])}

    routing = results["test_hybrid_key_routing"]
    recommendation = calibration(routing)
    elapsed = perf_counter() - start
    output = {"mode": args.mode, "elapsed_seconds": elapsed, "scenarios": results, "calibration": recommendation}
    if args.json:
        print(json.dumps(output, indent=2))
    else:
        print(f"SRE synthetic suite ({args.mode}, {elapsed:.3f}s)")
        for name, metrics in results.items():
            print(f"{'PASS' if metrics['passed'] else 'FAIL'}  {name}")
        print("\nMetric                     Value")
        print(f"Routing precision          {routing['precision']:.1%}")
        print(f"Routing recall             {routing['recall']:.1%}")
        accuracy = results["test_write_fidelity_no_raw_replay"]["latest_state_accuracy"]
        print(f"Latest-state accuracy      {accuracy:.1%}")
        print(f"Key drift ratio            {results['test_field_drift_stress']['key_drift_ratio']}")
        print(f"Recommended match cutoff   {recommendation['recommended_match_cutoff']}")
        print(f"Positive scores            {routing['true_positive_scores']}")
        print(f"Hard-negative scores       {routing['hard_negative_scores']}")
        if recommendation.get("separable_at_tails") is False:
            print("The score tails overlap. Review the errors before changing the cutoff.")
        for metrics in results.values():
            if not metrics["passed"]:
                print(json.dumps(metrics))
    return 0 if all(metrics["passed"] for metrics in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
