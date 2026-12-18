"""Replay a saved data-repair task with a stub model. Run from the repo root."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from actmem import IndexInput, InMemoryStore, Memory  # noqa: E402


def stub_llm(prompt: str) -> str:
    if prompt.startswith("Generate two searchable descriptions"):
        return json.dumps({
            "task_description": "February EU usage replay saved for Billing Ops review",
            "applicability_description": "Fill missing metering rows after a partial ingestion gap",
        })
    if prompt.endswith("UPDATED FIELDS\n"):
        return '{"usage replay": {"write mode": "insert missing only", "status": "saved for review"}}'
    return "Usage replay saved for review. Insert missing rows only."


def main() -> None:
    memory = Memory(store=InMemoryStore(), llm=stub_llm)
    saved_task = {
        "event": "task.saved",
        "event_id": "evt_7048",
        "task_id": "task_1842",
        "task": {
            "title": "Repair February usage after gateway outage",
            "status": "saved_for_review",
            "edits_from_agent_draft": [
                {"field": "write_mode", "from": "overwrite_partition", "to": "insert_missing_only"},
                {"field": "publish_approval", "from": "none", "to": "billing_ops"},
            ],
            "user_note": "Existing rows may already be on invoices. Fill only the missing slice.",
        },
    }
    locator = {"system": "task_editor", "locator": {"event_id": "evt_7048"}}
    opened = memory.record(
        "metering-ops", saved_task,
        index=IndexInput(exact_keys=("task:1842",), references=("incident:INC-729",), evidence=(locator,)),
    )
    assert opened.address
    vague = {"title": "Fill missing metering rows after the ingestion gap"}
    pending = memory.record("metering-ops", vague, create=False)
    print(f"Before review: {pending.disposition}")
    memory.feedback(
        "metering-ops", opened.address, "append",
        index=IndexInput(
            applicability_description="Repair a partial billing usage gap and preserve existing rows",
            signals={"gap": "partial", "destination": "billing"},
            evidence=(locator,),
        ),
    )
    result = memory.record(
        "metering-ops", {"title": "Recover invoice-bound usage lost during an outage"},
        index=IndexInput(signals={"gap": "partial", "destination": "billing"}), create=False,
    )
    assert result.address == opened.address
    print(f"After review: {result.disposition} to the same memory")
    matches = memory.recall("metering-ops", "repair a partial billing usage gap")
    print(matches[0].summary)
    assert matches[0].index
    print(json.dumps(matches[0].index.evidence, indent=2))


if __name__ == "__main__":
    main()
