"""Replay a saved data-repair task with a stub model. Run from the repo root."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from actmem import Container, HybridKeys, IndexInput, InMemoryStore, Memory  # noqa: E402


def stub_llm(prompt: str) -> str:
    update = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
    record = update.get("record", {})
    loan = record.get("loan_id")
    fields = update["current"]["fields"]
    if loan:
        fields[f"loan {loan}"] = {"id": loan}
    else:
        fields["usage replay"] = {"write mode": "insert missing only", "status": "saved for review"}
    return json.dumps({
        "kind": "case",
        "status": "active",
        "fields": fields,
        "summary": f"Acme Bank working capital loan {loan}" if loan else
        "Usage replay saved for review. Insert missing rows only.",
    })


def hybrid_demo() -> None:
    # Both loans deliberately have identical vectors to demonstrate grouping despite different IDs.
    def embed(texts):
        return [[1.0, 0.0] for _ in texts]

    store = InMemoryStore()
    keys = HybridKeys(embed=embed)
    first_loan = {"loan_id": "L-100", "description": "Acme Bank working capital loan"}
    # Seed a single container directly to simulate a store without a manifest.
    store.save("bookkeeping", "existing-loan", Container(
        key=keys.key(first_loan), summary="Acme Bank working capital loan L-100",
        fields={"loan L-100": {"id": "L-100"}},
    ).dumps())
    memory = Memory(store=store, llm=stub_llm, keys=keys)
    second = memory.record("bookkeeping", {**first_loan, "loan_id": "L-200"})
    assert second.disposition == "attached" and second.address == "existing-loan"
    assert memory.recall("bookkeeping", "loan:L-100")[0].address == "existing-loan"
    assert memory.recall("bookkeeping", "loan:L-200")[0].address == second.address
    assert len(json.loads(store.load("bookkeeping", "__index__"))["entries"]) == 1
    assert set(memory.recall("bookkeeping", "loan:L-200")[0].fields) == {"loan L-100", "loan L-200"}
    print("Hybrid lookup: both loans share one memory and keep separate field groups.")


def main() -> None:
    memory = Memory(store=InMemoryStore(), llm=stub_llm, embed=lambda texts: [[1.0] for _ in texts])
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
    hybrid_demo()
