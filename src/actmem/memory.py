"""The three calls: ``record``, ``recall`` and ``feedback``."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Literal, Mapping, Optional, Tuple

from . import prompts
from .container import Container, Fields, new_address, normalize_fields
from .index import (
    IndexInput,
    IndexMatch,
    SemanticKeys,
    fallback_index,
    generation_prompt,
    parse_descriptions,
)
from .keys import EmbedFn, KeyBoundary
from .store import Store

log = logging.getLogger("actmem")

LLM = Callable[[str], str]
Action = Literal["+1", "downvote", "append"]


@dataclass
class Settings:
    """Defaults the implementer sets. All are configurable."""

    #: Minimum text score to show a candidate on write. Custom key boundaries
    #: use this threshold for automatic joins.
    match_cutoff: float = 0.5
    #: How many containers ``recall`` returns.
    matches_returned: int = 3
    #: How far a ``+1`` raises standing and a ``downvote`` lowers it.
    vote_size: float = 1.0
    #: Ranking is ``score + standing_weight * standing``. Must be >= 0 so that
    #: lower standing never ranks a container higher.
    standing_weight: float = 0.05
    #: Extra attempts when the write model's output cannot be read. After the
    #: last attempt the stored container is left unchanged.
    write_retries: int = 1

    def __post_init__(self) -> None:
        if self.standing_weight < 0:
            raise ValueError("standing_weight must be >= 0")
        if self.vote_size <= 0:
            raise ValueError("vote_size must be > 0")
        if self.matches_returned < 1:
            raise ValueError("matches_returned must be >= 1")
        if self.write_retries < 0:
            raise ValueError("write_retries must be >= 0")


@dataclass
class Match:
    """One result of ``recall``."""

    address: str
    summary: str
    fields: Fields
    score: float
    standing: float
    index: Optional[IndexInput] = None
    reasons: Optional[IndexMatch] = None


@dataclass(frozen=True)
class RecordResult:
    """The outcome of trying to record an observation."""

    disposition: Literal["opened", "attached", "pending", "write_failed"]
    address: Optional[str] = None
    candidates: tuple[Match, ...] = ()


class WriteModelError(RuntimeError):
    """The write model's output could not be read."""


@dataclass
class Memory:
    """A memory layer for one application.

    Args:
        store: The storage adapter (``save``, ``load``, ``list``).
        llm: The language model, text in and text out. Used as the write model.
        embed: Optional embedding model, a list of texts in and a list of
            vectors out. Used only inside the key boundary.
        keys: The key boundary. Defaults to ``SemanticKeys(embed)``.
        guidance: Optional guidance for the write model, appended to the
            library's instructions.
        settings: Tunable defaults.
    """

    store: Store
    llm: LLM
    embed: Optional[EmbedFn] = None
    keys: Optional[KeyBoundary] = None
    guidance: Optional[str] = None
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self) -> None:
        if self.keys is None:
            self.keys = SemanticKeys(self.embed)

    # ------------------------------------------------------------------ record

    def record(
        self,
        user: str,
        record: Mapping[str, Any],
        note: Optional[str] = None,
        *,
        index: Optional[IndexInput] = None,
        address: Optional[str] = None,
        create: Optional[bool] = None,
    ) -> RecordResult:
        """Record an observation, or return its candidates for review.

        A pending observation can be submitted again with a reviewed address.
        Set create=True to open a distinct memory despite fuzzy candidates, or
        create=False to require an existing match even when no candidates appear.
        """
        if not isinstance(record, Mapping):
            raise TypeError("record must be a JSON object (a mapping)")
        assert self.keys is not None
        containers = dict(self._load_all(user))
        candidates: tuple[Match, ...] = ()
        if isinstance(self.keys, SemanticKeys):
            proposed = self._describe_index(record, note, index or IndexInput())
            ranked = self._semantic_matches(containers, proposed)
            exact = [m for m in ranked if m.reasons and m.reasons.exact_keys]
            eligible = [m for m in ranked if m.reasons and m.reasons.qualifies]
            candidates = tuple(
                m for m in ranked if m.score >= self.settings.match_cutoff
                or (m.reasons and (m.reasons.exact_keys or m.reasons.supporting))
            )
            if len(exact) > 1 or (address is not None and exact and exact[0].address != address):
                return RecordResult("pending", candidates=candidates)
            if address is not None and address not in containers:
                raise KeyError(address)
            if address is None:
                if exact:
                    address = exact[0].address
                elif create is not True and len(eligible) == 1:
                    address = eligible[0].address
                elif create is False or (candidates and create is not True):
                    return RecordResult("pending", candidates=candidates)
            container = containers[address] if address is not None else Container()
            new_key = self.keys.update(proposed, container.key or None)
        else:
            if index is not None or address is not None or create is not None:
                raise ValueError("index routing options require SemanticKeys")
            best = max(
                ((self.keys.score(record, saved.key), addr) for addr, saved in containers.items()),
                key=lambda item: item[0],
                default=None,
            )
            address = best[1] if best and best[0] >= self.settings.match_cutoff else None
            container = containers[address] if address is not None else Container()
            new_key = self.keys.key(record, container.key if address is not None else None)

        try:
            fields = self._write_fields(
                prompts.fields_prompt_for_record(record, note, container.fields, self.guidance)
            )
            summary = self._write_summary(fields)
        except WriteModelError as exc:
            log.warning("record for user %s skipped: %s", user, exc)
            return RecordResult("write_failed", candidates=candidates)

        container.fields = fields
        container.summary = summary
        container.key = new_key
        target = address if address is not None else new_address()
        self.store.save(user, target, container.dumps())
        return RecordResult("attached" if address is not None else "opened", target, candidates)

    # ------------------------------------------------------------------ recall

    def recall(self, user: str, task: str | IndexInput) -> List[Match]:
        """Return ranked memories for a text or structured query."""
        assert self.keys is not None
        containers = dict(self._load_all(user))
        if isinstance(self.keys, SemanticKeys):
            query = task if isinstance(task, IndexInput) else IndexInput(task_description=task)
            return self._semantic_matches(containers, query)[:self.settings.matches_returned]
        if isinstance(task, IndexInput):
            raise ValueError("structured recall requires SemanticKeys")
        ranked = [
            Match(address, saved.summary, saved.fields, self.keys.score(task, saved.key), saved.standing)
            for address, saved in containers.items()
        ]
        ranked.sort(key=self._rank, reverse=True)
        return ranked[:self.settings.matches_returned]

    def _rank(self, match: Match) -> float:
        return match.score + self.settings.standing_weight * match.standing

    def _semantic_matches(self, containers: Dict[str, Container], query: IndexInput) -> List[Match]:
        assert isinstance(self.keys, SemanticKeys)
        ranked = []
        for address, saved in containers.items():
            reasons = self.keys.match(query, saved.key)
            ranked.append(Match(
                address, saved.summary, saved.fields, reasons.score, saved.standing,
                self.keys.load(saved.key), reasons,
            ))
        ranked.sort(key=lambda m: (
            bool(m.reasons and m.reasons.exact_keys),
            not bool(m.reasons and m.reasons.conflicting),
            self._rank(m),
        ), reverse=True)
        return ranked

    def _describe_index(
        self, record: Mapping[str, Any], note: Optional[str], index: IndexInput
    ) -> IndexInput:
        if index.task_description and index.applicability_description:
            return index
        try:
            described = self._call(
                generation_prompt(record, index, note),
                lambda text: parse_descriptions(_parse_object(text), index),
            )
        except WriteModelError:
            described = index
        return replace(
            described,
            task_description=described.task_description or fallback_index(record, note).task_description,
        )

    # ---------------------------------------------------------------- feedback

    def feedback(
        self,
        user: str,
        addresses: Iterable[str],
        action: Action,
        content: Optional[str] = None,
        *,
        index: Optional[IndexInput] = None,
    ) -> None:
        """The agent finished. Vote on, or append to, the containers it used."""
        if isinstance(addresses, str):
            addresses = [addresses]
        addresses = list(addresses)
        if index is not None:
            if action != "append" or not isinstance(self.keys, SemanticKeys) or len(addresses) != 1:
                raise ValueError("a confirmed index update requires one address and semantic append")
            for other_address, other in self._load_all(user):
                if other_address != addresses[0] and self.keys.match(
                    IndexInput(exact_keys=index.exact_keys), other.key
                ).exact_keys:
                    raise ValueError("an exact key already belongs to another memory")

        if action in ("+1", "downvote"):
            delta = self.settings.vote_size if action == "+1" else -self.settings.vote_size
            for address in addresses:
                container = Container.loads(self.store.load(user, address))
                container.standing += delta
                self.store.save(user, address, container.dumps())
            return

        if action == "append":
            if not content and index is None:
                raise ValueError("append needs content or an index update")
            for address in addresses:
                container = Container.loads(self.store.load(user, address))
                try:
                    if content:
                        container.fields = self._write_fields(
                            prompts.fields_prompt_for_append(content, container.fields, self.guidance)
                        )
                        container.summary = self._write_summary(container.fields)
                except WriteModelError as exc:
                    log.warning("append to %s for user %s skipped: %s", address, user, exc)
                    continue
                if index is not None:
                    assert isinstance(self.keys, SemanticKeys)
                    container.key = self.keys.update(index, container.key, confirmed=True)
                self.store.save(user, address, container.dumps())
            return

        raise ValueError(f"unknown action {action!r}; use '+1', 'downvote' or 'append'")

    # ---------------------------------------------------------------- internals

    def _load_all(self, user: str) -> List[Tuple[str, Container]]:
        out = []
        for address in self.store.list(user):
            try:
                out.append((address, Container.loads(self.store.load(user, address))))
            except (KeyError, ValueError) as exc:
                log.warning("skipping unreadable container %s for user %s: %s", address, user, exc)
        return out

    def _call(self, prompt: str, parse: Callable[[str], Any]) -> Any:
        last: Optional[Exception] = None
        for _ in range(self.settings.write_retries + 1):
            try:
                return parse(self.llm(prompt))
            except Exception as exc:  # model or parse failure
                last = exc
        raise WriteModelError(str(last)) from last

    def _write_fields(self, prompt: str) -> Fields:
        return self._call(prompt, _parse_fields)

    def _write_summary(self, fields: Fields) -> str:
        return self._call(prompts.summary_prompt(fields, self.guidance), _parse_summary)


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _parse_object(text: str) -> Any:
    m = _FENCE.match(text)
    if m:
        text = m.group(1)
    else:
        # Tolerate a stray sentence around the object.
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def _parse_fields(text: str) -> Fields:
    return normalize_fields(_parse_object(text))


def _parse_summary(text: str) -> str:
    text = text.strip()
    if not text:
        raise ValueError("empty summary")
    return text
