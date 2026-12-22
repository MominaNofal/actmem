"""Key boundaries for lexical, semantic, and identifier-based retrieval."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

Query = Union[str, Mapping[str, Any]]
EmbedFn = Callable[[List[str]], Sequence[Sequence[float]]]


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
    return json.dumps(query, sort_keys=True, ensure_ascii=False, default=str)


_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    # Split camelCase / snake_case JSON keys so they can meet words in a task.
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1]


def _cosine(a: Mapping[Any, float] | Sequence[float], b: Mapping[Any, float] | Sequence[float]) -> float:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
    else:
        dot = sum(x * y for x, y in zip(a, b))  # type: ignore[arg-type]
        na = math.sqrt(sum(x * x for x in a))  # type: ignore[union-attr]
        nb = math.sqrt(sum(y * y for y in b))  # type: ignore[union-attr]
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class PlaceholderKeys:
    """An opt-in key boundary using word counts or a running mean embedding.

    With an embedding model, the key is the running mean of the embeddings of
    the records that joined the container, and scoring is cosine similarity.
    Without one, the key is a bag of word counts and scoring is cosine
    similarity over words. Neither is the intended design; both only let the
    three calls run.

    Key string shapes (private to this class)::

        {"kind": "vector", "n": 3, "v": [...]}
        {"kind": "bag", "n": 3, "w": {"loan": 4, ...}}
    """

    def __init__(self, embed: Optional[EmbedFn] = None, max_terms: int = 200) -> None:
        self._embed = embed
        self._max_terms = max_terms
        # Cache embeddings by text: recall scores one task against many keys.
        self._embed_one = lru_cache(maxsize=1024)(self._embed_uncached)

    def _embed_uncached(self, text: str) -> tuple:
        assert self._embed is not None
        return tuple(float(x) for x in self._embed([text])[0])

    def key(self, record: Mapping[str, Any], current: Optional[str] = None) -> str:
        text = as_text(record)
        state: Dict[str, Any] = json.loads(current) if current else {}
        n = int(state.get("n", 0))

        if self._embed is not None:
            vec = list(self._embed_one(text))
            old = state.get("v") if state.get("kind") == "vector" else None
            if old and len(old) == len(vec):
                vec = [(o * n + x) / (n + 1) for o, x in zip(old, vec)]
            else:
                n = 0
            return json.dumps({"kind": "vector", "n": n + 1, "v": vec})

        bag: Counter = Counter(state.get("w", {}) if state.get("kind") == "bag" else {})
        bag.update(_tokens(text))
        top = dict(bag.most_common(self._max_terms))
        return json.dumps({"kind": "bag", "n": n + 1, "w": top}, sort_keys=True)

    def score(self, query: Query, key: str) -> float:
        if not key:
            return 0.0
        state = json.loads(key)
        text = as_text(query)
        if state.get("kind") == "vector":
            if self._embed is None:
                return 0.0
            return _cosine(self._embed_one(text), state["v"])
        if state.get("kind") == "bag":
            return _cosine(Counter(_tokens(text)), state["w"])
        return 0.0


# Only named entity identifiers are inferred. Event, user and incident IDs
# usually group observations at a different level from a memory.
_IDENTIFIER_FIELDS = {
    "taskid": "task", "caseid": "case", "loanid": "loan", "loannumber": "loan",
    "issueid": "issue", "ticketid": "ticket", "invoiceid": "invoice",
    "transactionid": "transaction", "txnid": "transaction",
}
_IDENTIFIER_TEXT = re.compile(
    r"(?<![\w:])(task|case|loan|issue|ticket|invoice|transaction):([\w.-]+)",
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


def _identity_conflicts(incoming: Sequence[str], stored: Sequence[str]) -> tuple[str, ...]:
    def by_namespace(identifiers: Sequence[str]) -> dict[str, set[str]]:
        groups: dict[str, set[str]] = {}
        for identifier in identifiers:
            namespace, separator, _ = identifier.partition(":")
            if separator:
                groups.setdefault(namespace, set()).add(identifier)
        return groups

    query, known = by_namespace(incoming), by_namespace(stored)
    return tuple(
        namespace for namespace in sorted(query.keys() & known.keys())
        if query[namespace].isdisjoint(known[namespace])
    )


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

    def __init__(self, embed: EmbedFn, alpha: float = 0.70, max_identifiers: int = 64) -> None:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if max_identifiers < 1:
            raise ValueError("max_identifiers must be at least 1")
        self._embed = embed
        self._alpha = alpha
        self._max_identifiers = max_identifiers

    @staticmethod
    def _state(key: Optional[str]) -> dict[str, Any]:
        try:
            data = json.loads(key or "{}")
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    @classmethod
    def identifiers(cls, key: str) -> tuple[str, ...]:
        state = cls._state(key)
        if state.get("kind") == "hybrid":
            return tuple(state.get("ids", ()))
        if state.get("kind") == "semantic":
            return tuple(state.get("exact_keys", ()))
        return ()

    def _key(self, text: str, record: Query, current: Optional[str]) -> str:
        vector = _unit_vector(self._embed([text])[0]) if text else ()
        previous = self.identifiers(current or "")
        identifiers = tuple(dict.fromkeys((*previous, *_extract_identifiers(record))))
        return json.dumps({
            "kind": "hybrid", "v": 1, "vec": vector, "ids": identifiers[:self._max_identifiers],
        })

    def key(self, record: Mapping[str, Any], current: Optional[str] = None) -> str:
        return self._key(as_text(record), record, current)

    def key_from_container(
        self, summary: str, fields: Mapping[str, Any],
        record: Query, current: Optional[str] = None,
    ) -> str:
        text = "\n".join(part for part in (summary.strip(), as_text(fields) if fields else "") if part)
        return self._key(text, record, current)

    def score_many(
        self, query: Query, keys_by_address: Mapping[str, str], note: Optional[str] = None,
    ) -> Dict[str, float]:
        if not keys_by_address:
            return {}
        text = "\n".join(filter(None, (note, as_text(query))))
        vector = _unit_vector(self._embed([text])[0]) if text else ()
        query_ids = set(_extract_identifiers(query))
        scores = {}
        for address, key in keys_by_address.items():
            state = self._state(key)
            kind = state.get("kind")
            stored_ids = tuple(state.get("ids", state.get("exact_keys", ())))
            if _identity_conflicts(tuple(query_ids), stored_ids):
                scores[address] = 0.0
                continue
            if kind == "semantic" and not state.get("vec"):
                description = " ".join((state.get("task_description", ""), state.get("applicability_description", "")))
                similarity = _cosine(Counter(_tokens(text)), Counter(_tokens(description)))
            else:
                similarity = _unit_similarity(vector, state.get("vec", ()))
            if query_ids and stored_ids:
                overlap = len(query_ids.intersection(stored_ids)) / len(query_ids)
                similarity = self._alpha * similarity + (1 - self._alpha) * overlap
            scores[address] = similarity
        return scores

    def score(self, query: Query, key: str) -> float:
        return self.score_many(query, {"key": key})["key"]
