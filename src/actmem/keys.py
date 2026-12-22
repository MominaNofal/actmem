"""Hybrid vector and identifier matching, with a protocol for custom keys."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, replace
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

from .index import IndexInput, IndexMatch

Query = Union[str, Mapping[str, Any]]
EmbedFn = Callable[[list[str]], Sequence[Sequence[float]]]


@runtime_checkable
class KeyBoundary(Protocol):
    def key(self, record: Mapping[str, Any], current: Optional[str] = None) -> str:
        """Return the new key for a container, as a string."""
        ...

    def score(self, query: Query, key: str) -> float:
        """Compare a record or a task with a key. Higher means closer."""
        ...


def as_text(query: Query) -> str:
    """Render a record or a task as text."""
    if isinstance(query, str):
        return query
    def leaves(value: Any, path: str) -> Iterable[str]:
        if isinstance(value, Mapping):
            for name in sorted(value):
                yield from leaves(value[name], f"{path}.{name}" if path else str(name))
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from leaves(item, path)
        elif value is not None and value != "":
            yield f"{path}: {value}"

    return "; ".join(leaves(query, ""))


# Only named entity identifiers are inferred. Event, user and incident IDs
# usually group observations at a different level from a memory.
_IDENTIFIER_FIELDS = {
    "taskid": "task", "workflowid": "workflow", "caseid": "case", "loanid": "loan", "loannumber": "loan",
    "issueid": "issue", "ticketid": "ticket", "invoiceid": "invoice",
    "transactionid": "transaction", "txnid": "transaction",
}
_IDENTIFIER_TEXT = re.compile(
    r"(?<![\w:])(task|workflow|case|loan|issue|ticket|invoice|transaction):([\w.-]+)",
    re.IGNORECASE,
)


def _extract_identifiers(query: Query) -> tuple[str, ...]:
    """Extract identifiers from explicit text tokens or recognized JSON fields."""
    if isinstance(query, str):
        return tuple(dict.fromkeys(
            f"{match[1].lower()}:{match[2].rstrip('.')}" for match in _IDENTIFIER_TEXT.finditer(query)
        ))

    def visit(value: Any) -> Iterable[str]:
        if isinstance(value, Mapping):
            for name, child in value.items():
                namespace = _IDENTIFIER_FIELDS.get(re.sub(r"[^a-z0-9]", "", str(name).lower()))
                if namespace and (isinstance(child, str) or type(child) is int):
                    identifier = str(child).strip()
                    if identifier:
                        yield f"{namespace}:{identifier}"
                if isinstance(child, (Mapping, list, tuple)):
                    yield from visit(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from visit(child)

    return tuple(dict.fromkeys(visit(query)))


def _unit_vector(values: Sequence[float]) -> tuple[float, ...]:
    vector = tuple(float(value) for value in values)
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm or not math.isfinite(norm):
        return ()
    return tuple(value / norm for value in vector)


def _unit_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return 0.0
    return max(0.0, min(1.0, sum(a * b for a, b in zip(left, right))))


class HybridKeys:
    """Combine persisted semantic vectors with identifiers from source records."""

    def __init__(self, embed: EmbedFn, beta: float = 0.15, max_identifiers: int = 64) -> None:
        if not math.isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and >= 0")
        if max_identifiers < 1:
            raise ValueError("max_identifiers must be at least 1")
        self._embed = embed
        self._beta = beta
        self._max_identifiers = max_identifiers

    @staticmethod
    def _state(key: Optional[str]) -> dict[str, Any]:
        try:
            data = json.loads(key or "{}")
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _index(state: Mapping[str, Any]) -> IndexInput:
        metadata = state.get("index", {})
        return IndexInput(
            task_description=metadata.get("task_description", ""),
            applicability_description=metadata.get("applicability_description", ""),
            exact_keys=tuple(state.get("ids", ())),
            references=tuple(metadata.get("references", ())),
            signals=metadata.get("signals", {}),
            evidence=tuple(metadata.get("evidence", ())),
            aliases=tuple(metadata.get("aliases", ())),
        )

    @classmethod
    def load(cls, key: str) -> Optional[IndexInput]:
        state = cls._state(key)
        return cls._index(state) if state.get("kind") == "hybrid" else None

    @classmethod
    def identifiers(cls, key: str) -> tuple[str, ...]:
        index = cls.load(key)
        return index.exact_keys if index else ()

    def _key(
        self, text: str, record: Query, current: Optional[str],
        index: Optional[IndexInput] = None, *, confirmed: bool = False,
    ) -> str:
        incoming = index or IndexInput()
        previous = self.load(current or "")
        metadata = incoming
        if previous is not None:
            evidence = list(previous.evidence)
            for locator in incoming.evidence:
                if locator not in evidence:
                    evidence.append(locator)
            metadata = replace(previous, evidence=tuple(evidence))
            if confirmed:
                metadata = replace(
                    metadata,
                    task_description=incoming.task_description or previous.task_description,
                    applicability_description=incoming.applicability_description or previous.applicability_description,
                    references=tuple(dict.fromkeys((*previous.references, *incoming.references))),
                    signals={**previous.signals, **incoming.signals},
                    aliases=tuple(dict.fromkeys((*incoming.aliases, *previous.aliases)))[:12],
                )
        identifiers = tuple(dict.fromkeys((
            *(previous.exact_keys if previous else ()),
            *(incoming.exact_keys or _extract_identifiers(record)),
        )))
        text = "\n".join(filter(None, (text, *metadata.search_texts())))
        vector = _unit_vector(self._embed([text])[0]) if text else ()
        metadata_json = asdict(metadata)
        del metadata_json["exact_keys"]
        return json.dumps({
            "kind": "hybrid", "v": 1, "vec": vector,
            "ids": identifiers[:self._max_identifiers], "index": metadata_json,
        })

    def key(self, record: Mapping[str, Any], current: Optional[str] = None) -> str:
        return self._key(as_text(record), record, current)

    def key_from_container(
        self, summary: str, fields: Mapping[str, Any],
        record: Query, current: Optional[str] = None,
        *, index: Optional[IndexInput] = None, confirmed: bool = False,
    ) -> str:
        text = "\n".join(filter(None, (summary.strip(), ", ".join(sorted(fields)))))
        return self._key(text, record, current, index, confirmed=confirmed)

    def score_many(
        self, query: Query | IndexInput, keys_by_address: Mapping[str, str],
        note: Optional[str] = None, *, index: Optional[IndexInput] = None,
    ) -> dict[str, float]:
        if not keys_by_address:
            return {}
        if isinstance(query, IndexInput):
            index, query = query, ""
        incoming = index or IndexInput()
        text = "\n".join(filter(None, (note, as_text(query), *incoming.search_texts())))
        vector = _unit_vector(self._embed([text])[0]) if text else ()
        query_ids = set(incoming.exact_keys or _extract_identifiers(query))
        scores = {}
        for address, key in keys_by_address.items():
            state = self._state(key)
            if state.get("kind") != "hybrid":
                scores[address] = 0.0
                continue
            score = _unit_similarity(vector, state.get("vec", ()))
            if query_ids:
                overlap = len(query_ids.intersection(state.get("ids", ()))) / len(query_ids)
                score += self._beta * overlap
            scores[address] = score
        return scores

    def match_many(
        self, query: Query | IndexInput, keys_by_address: Mapping[str, str],
        note: Optional[str] = None, *, index: Optional[IndexInput] = None,
    ) -> dict[str, IndexMatch]:
        scores = self.score_many(query, keys_by_address, note, index=index)
        if isinstance(query, IndexInput):
            index, query = query, ""
        incoming = index or IndexInput()
        query_ids = set(incoming.exact_keys or _extract_identifiers(query))
        matches = {}
        for address, key in keys_by_address.items():
            stored = self.load(key)
            if stored is None:
                matches[address] = IndexMatch(scores[address])
                continue
            exact = tuple(identifier for identifier in stored.exact_keys if identifier in query_ids)
            supporting, conflicting, missing = [], [], []
            for name, expected in stored.signals.items():
                if name not in incoming.signals:
                    missing.append(name)
                elif incoming.signals[name] == expected:
                    supporting.append(name)
                else:
                    conflicting.append(name)
            matches[address] = IndexMatch(
                scores[address], exact, tuple(supporting), tuple(conflicting), tuple(missing),
            )
        return matches

    def score(self, query: Query, key: str, note: Optional[str] = None) -> float:
        return self.score_many(query, {"key": key}, note)["key"]
