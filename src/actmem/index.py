"""An evolving search index stored behind a memory's stable address."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Mapping, Optional

from .keys import (
    EmbedFn, Query, _cosine, _extract_identifiers,
    _identity_conflicts, _tokens, _unit_similarity, _unit_vector,
)


@dataclass(frozen=True)
class IndexInput:
    """Source facts and optional descriptions supplied by the integration.

    Exact keys should identify one memory, such as "task:1842". References may
    recur, such as "incident:729". Signal values are canonical strings chosen
    by the integration. Evidence locators should be JSON-serializable.
    """

    task_description: str = ""
    applicability_description: str = ""
    exact_keys: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    signals: Mapping[str, str] = field(default_factory=dict)
    evidence: tuple[Mapping[str, Any], ...] = ()
    aliases: tuple[str, ...] = ()

    def search_texts(self) -> tuple[str, ...]:
        return tuple(filter(None, (
            self.task_description, self.applicability_description,
            *self.aliases, *self.references, *self.exact_keys,
        )))


@dataclass(frozen=True)
class IndexMatch:
    score: float
    exact_keys: tuple[str, ...] = ()
    supporting: tuple[str, ...] = ()
    conflicting: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()

    @property
    def qualifies(self) -> bool:
        return bool(self.supporting) and not (self.conflicting or self.missing)


class SemanticKeys:
    """Match descriptions for recall and use adapter facts for routing."""

    def __init__(self, embed: Optional[EmbedFn] = None) -> None:
        self._embed = embed
        self._vector = lru_cache(maxsize=1024)(self._embed_one)

    def _embed_one(self, text: str) -> tuple[float, ...]:
        assert self._embed is not None
        return _unit_vector(self._embed([text])[0])

    @staticmethod
    def _description(index: IndexInput) -> str:
        return "\n".join(filter(None, (index.task_description, index.applicability_description)))

    @staticmethod
    def load(key: str) -> Optional[IndexInput]:
        try:
            data = json.loads(key)
        except ValueError:
            return None
        if not isinstance(data, dict) or data.get("kind") != "semantic":
            return None
        return IndexInput(
            task_description=data["task_description"],
            applicability_description=data["applicability_description"],
            exact_keys=tuple(data["exact_keys"]),
            references=tuple(data["references"]),
            signals=data["signals"],
            evidence=tuple(data["evidence"]),
            aliases=tuple(data["aliases"]),
        )

    def update(self, index: IndexInput, current: Optional[str] = None, *, confirmed: bool = False) -> str:
        previous = self.load(current or "")
        if previous is not None:
            task = previous.task_description
            applicability = previous.applicability_description
            aliases = previous.aliases
            signals = previous.signals
            references = previous.references
            if confirmed:
                task = index.task_description or task
                applicability = index.applicability_description or applicability
                aliases = _unique((*index.aliases, *aliases))[:12]
                signals = {**signals, **index.signals}
                references = _unique((*references, *index.references))
            evidence = list(previous.evidence)
            for locator in index.evidence:
                if locator not in evidence:
                    evidence.append(locator)
            index = IndexInput(
                task_description=task,
                applicability_description=applicability,
                aliases=aliases,
                signals=signals,
                exact_keys=_unique((*previous.exact_keys, *index.exact_keys))
                if confirmed else previous.exact_keys,
                references=references,
                evidence=tuple(evidence),
            )
        description = self._description(index)
        vector = json.loads(current).get("vec", ()) if previous and current else ()
        if previous is None or description != self._description(previous):
            vector = ()
        if description and self._embed is not None and not vector:
            vector = self._vector(description)
        return json.dumps(
            {"kind": "semantic", **asdict(index), "vec": vector},
            ensure_ascii=False, sort_keys=True,
        )

    def match(self, query: IndexInput, key: str) -> IndexMatch:
        index = self.load(key)
        if index is None:
            return IndexMatch(0.0)
        exact = tuple(k for k in index.exact_keys if k in query.exact_keys)
        supporting, conflicting, missing = [], [], []
        conflicting.extend(
            f"{namespace} identity" for namespace in _identity_conflicts(query.exact_keys, index.exact_keys)
        )
        for name, expected in index.signals.items():
            if name not in query.signals:
                missing.append(name)
            elif query.signals[name] == expected:
                supporting.append(name)
            else:
                conflicting.append(name)
        texts = query.search_texts()
        query_terms = [Counter(_tokens(text)) for text in texts]
        stored_terms = [Counter(_tokens(text)) for text in index.search_texts()]
        score = max((_cosine(q, t) for q in query_terms for t in stored_terms), default=0.0)
        description = self._description(query)
        vector = json.loads(key).get("vec", ())
        if not exact and description and vector and self._embed is not None:
            score = max(score, _unit_similarity(self._vector(description), vector))
        if set(query.references).intersection(index.references):
            score = max(score, 0.9)
        if supporting:
            score = max(score, len(supporting) / len(index.signals))
        if exact:
            score = 1.0
        return IndexMatch(score, exact, tuple(supporting), tuple(conflicting), tuple(missing))

    def key(self, record: Mapping[str, Any], current: Optional[str] = None) -> str:
        return self.update(fallback_index(record), current)

    def score(self, query: Query, key: str) -> float:
        index = IndexInput(task_description=query, exact_keys=_extract_identifiers(query)) \
            if isinstance(query, str) else fallback_index(query)
        return self.match(index, key).score


def fallback_index(record: Mapping[str, Any], note: Optional[str] = None) -> IndexInput:
    """Use common display fields when a model description is unavailable."""
    task = record.get("task")
    sources = (record, task) if isinstance(task, Mapping) else (record,)
    labels = (
        value.strip() for source in sources
        for name in ("title", "subject", "description", "memo", "name", "category")
        if isinstance(value := source.get(name), str) and value.strip()
    )
    if isinstance(event := record.get("event"), str):
        note = " ".join(filter(None, (note, event.replace(".", " ").replace("_", " "))))
    title = " ".join(filter(None, (next(labels, ""), note)))
    return IndexInput(task_description=title[:500], exact_keys=_extract_identifiers(record))


def _unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))
