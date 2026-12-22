"""Replay synthetic ledger records and report the PRD's six assumption checks.

Run with fixture models, or pass --models MODULE with llm, embed and agent callables.
All three callables receive the same inputs as the fixture functions below.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from actmem import InMemoryStore, Memory, Settings  # noqa: E402

USER = "synthetic-ledger"
GUIDANCE = (
    "Keep each loan in a separate field group named loan followed by its ID. "
    "Record loan payments under payment, even if the source calls them an "
    "installment or repayment. For prepaid edits use the prepaid workflow "
    "group, with recognition period as the field for its period. "
    "Call a reusable recognition preference a workflow. Include the topic "
    "Loan, Prepaid, or Bank fee in its summary."
)


@dataclass(frozen=True)
class Scenario:
    record: dict
    memory: str
    group: str
    field: str
    value: str


SCENARIOS = (
    Scenario({"topic": "loan", "loan_id": "L-1", "lender": "North", "payment": "1200"},
             "loans", "loan L-1", "payment", "1200"),
    Scenario({"topic": "loan", "loan_id": "L-2", "lender": "West", "payment": "900"},
             "loans", "loan L-2", "payment", "900"),
    Scenario({"topic": "prepaid", "vendor": "North", "period": "monthly"},
             "prepaid", "prepaid workflow", "recognition period", "monthly"),
    Scenario({"topic": "prepaid", "vendor": "West", "period": "quarterly"},
             "prepaid", "prepaid workflow", "recognition period", "quarterly"),
    Scenario({"topic": "bank fee", "loan_id": "L-1", "fee": "35"},
             "fees", "bank fee", "amount", "35"),
    Scenario({"topic": "loan", "loan_id": "L-2", "payment": "910"},
             "loans", "loan L-2", "payment", "910"),
)


def fixture_embed(texts: list[str]) -> list[list[float]]:
    embeddings = []
    for text in texts:
        text = text.lower()
        # A fee can mention a loan without belonging to the loan topic.
        if "bank fee" in text:
            embeddings.append([0.0, 0.0, 1.0])
        elif "prepaid" in text:
            embeddings.append([0.0, 1.0, 0.0])
        else:
            embeddings.append([1.0, 0.0, 0.0])
    return embeddings


def fixture_writer(prompt: str) -> str:
    payload = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
    record = payload["record"]
    fields = payload["current"]["fields"]
    topic = record["topic"]
    if topic == "loan":
        payment = next(record[name] for name in ("payment", "installment", "repayment") if name in record)
        fields.setdefault(f"loan {record['loan_id']}", {})["payment"] = payment
    elif topic == "prepaid":
        fields.setdefault("prepaid workflow", {})["recognition period"] = record["period"]
    else:
        fields.setdefault("bank fee", {})["amount"] = record["fee"]
    return json.dumps({
        "kind": "workflow" if topic == "prepaid" else "case",
        "status": "active",
        "fields": fields,
        "summary": f"{topic.title()} activity for {', '.join(fields)}",
    })


def fixture_agent(prompt: str) -> str:
    task = json.loads(prompt.rsplit("\nINPUT\n", 1)[1])
    if task["operation"] == "choose_group":
        group = f"loan {task['loan_id']}"
        groups = {group for match in task["matches"] for group in match["fields"]}
        return json.dumps({"group": group if group in groups else None})
    for match in task["matches"]:
        if any(fields.get("payment") == "0" for fields in match["fields"].values()):
            return json.dumps({"address": match["address"], "action": "downvote"})
    return "{}"


def ask_agent(agent, operation: str, matches, **context) -> dict:
    data = {
        "operation": operation,
        "matches": [
            {"address": match.address, "summary": match.summary, "fields": match.fields}
            for match in matches
        ],
        **context,
    }
    instruction = (
        "Return JSON. For choose_group, return the group for the specified loan_id. "
        "For vote, return address and action (+1 or downvote) if the recalled data "
        "supports a vote. The expected_payment is verified against the ledger."
    )
    try:
        result = json.loads(agent(instruction + "\nINPUT\n" + json.dumps(data)))
    except (TypeError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def evaluate(llm, embed, agent, *, writes: int = 100, cutoff: float = 0.72) -> dict:
    memory = Memory(InMemoryStore(), llm, embed=embed, guidance=GUIDANCE,
                    settings=Settings(match_cutoff=cutoff))
    addresses = {}
    wrong_routes = missed_facts = wrong_groups = 0
    positive_scores, negative_scores = [], []
    for scenario in SCENARIOS:
        expected = addresses.get(scenario.memory)
        existing = set(addresses.values())
        if existing:
            # Use the persisted keys to report raw score distributions even
            # when they fall below the cutoff and are absent from candidates.
            known = memory.recall(USER, scenario.record["topic"])
            keys = {
                match.address: json.loads(memory.store.load(USER, match.address))["key"]
                for match in known
            }
            for address, score in memory.keys.score_many(scenario.record, keys).items():
                (positive_scores if address == expected else negative_scores).append(score)
        result = memory.record(USER, scenario.record)
        if not result.address or (result.address != expected if expected else result.address in existing):
            wrong_routes += 1
        if result.address:
            addresses.setdefault(scenario.memory, result.address)
        match = next((item for item in memory.recall(USER, scenario.record["topic"])
                      if item.address == result.address), None)
        fields = match.fields if match else {}
        if fields.get(scenario.group, {}).get(scenario.field) != scenario.value:
            misplaced = any(group != scenario.group and fields_by_name.get(scenario.field) == scenario.value
                            for group, fields_by_name in fields.items())
            wrong_groups += int(misplaced)
            missed_facts += int(not misplaced)

    before = memory.recall(USER, "loan:L-2 payment")
    selection = ask_agent(agent, "choose_group", before, loan_id="L-2")
    kinds = {match.kind for match in memory.recall(USER, "ledger activity")}
    drift_routes = 0
    for number in range(writes):
        field = ("payment", "installment", "repayment")[number % 3]
        result = memory.record(USER, {"topic": "loan", "loan_id": "L-2", field: str(920 + number)})
        drift_routes += int(result.address != addresses.get("loans"))
    loan = next((match for match in memory.recall(USER, "loan:L-2")
                 if match.address == addresses.get("loans")), None)
    loan_fields = loan.fields if loan else {}
    field_names = sorted(loan_fields.get("loan L-2", {}))

    bad_record = {"topic": "loan", "loan_id": "L-1", "payment": "0"}
    bad = memory.record(USER, bad_record, create=True)
    bad_results = memory.recall(USER, "loan:L-1 payment")
    vote = ask_agent(agent, "vote", bad_results, loan_id="L-1", expected_payment="1200")
    voted = bool(bad.address and vote == {"address": bad.address, "action": "downvote"})
    if voted:
        memory.feedback(USER, bad.address, "downvote")
    after_vote = memory.recall(USER, "loan:L-1 payment")

    return {
        "shared_container_model": {"kinds_observed": sorted(kinds), "kind_checks_in_replay": 0},
        "write_judgment": {"facts_checked": len(SCENARIOS), "missed_facts": missed_facts,
                           "facts_in_wrong_group": wrong_groups},
        "grouping": {"records_checked": len(SCENARIOS), "wrong_routes": wrong_routes,
                     "cutoff": cutoff, "positive_scores": positive_scores, "negative_scores": negative_scores},
        "instance_selection": {"expected": "loan L-2", "selected": selection.get("group")},
        "field_drift": {"writes": writes, "wrong_routes": drift_routes, "field_names": field_names,
                        "final_value_correct": bool(writes and loan_fields.get("loan L-2", {}).get("payment")
                                                    == str(919 + writes))},
        "agent_votes": {"downvoted_seeded_bad_memory": voted, "bad_memory_still_searchable":
                        any(match.address == bad.address for match in after_vote)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", help="module exporting llm, embed and agent")
    parser.add_argument("--cutoff", type=float, default=0.72)
    parser.add_argument("--writes", type=int, default=100)
    args = parser.parse_args()
    if args.writes < 1:
        parser.error("--writes must be at least 1")
    if args.models:
        models = importlib.import_module(args.models)
        results = evaluate(models.llm, models.embed, models.agent, writes=args.writes, cutoff=args.cutoff)
    else:
        results = evaluate(fixture_writer, fixture_embed, fixture_agent, writes=args.writes, cutoff=args.cutoff)
    print(json.dumps({"models": args.models or "deterministic fixtures", **results}, indent=2))


if __name__ == "__main__":
    main()
