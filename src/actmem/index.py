"""An evolving search index stored behind a memory's stable address."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class IndexInput:
    """Source facts and optional descriptions supplied by the integration.

    Exact keys identify source entities, such as "task:1842". Related entities
    can share a memory. References such as "incident:729" provide searchable
    context. Signal values are canonical strings chosen by the integration.
    Evidence locators should be JSON-serializable.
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
            *self.aliases, *self.references,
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
