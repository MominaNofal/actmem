"""The three calls: ``record``, ``recall`` and ``feedback``."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Literal, Mapping, Optional

from . import prompts
from .container import Container, Fields, Kind, Status, new_address, normalize_fields
from .index import IndexInput, IndexMatch, SemanticKeys, fallback_index
from .keys import EmbedFn, HybridKeys, KeyBoundary, Query, _extract_identifiers, _identity_conflicts
from .store import INDEX_ADDRESS, Store

log = logging.getLogger("actmem")
_INDEX_LOCK = threading.RLock()

LLM = Callable[[str], str]
Action = Literal["+1", "downvote", "append"]


@dataclass
class Settings:
    """Defaults the implementer sets. All are configurable."""

    # None selects 0.72 for HybridKeys and 0.5 for other keys.
    match_cutoff: Optional[float] = None
    matches_returned: int = 3
    vote_size: float = 1.0
    standing_weight: float = 0.05
    write_retries: int = 1
    recall_min_score: float = 0.0
    resolved_penalty: float = 0.25

    def __post_init__(self) -> None:
        if self.standing_weight < 0:
            raise ValueError("standing_weight must be >= 0")
        if self.vote_size <= 0:
            raise ValueError("vote_size must be > 0")
        if self.matches_returned < 1:
            raise ValueError("matches_returned must be >= 1")
        if self.write_retries < 0:
            raise ValueError("write_retries must be >= 0")
        if not 0 <= self.recall_min_score <= 1:
            raise ValueError("recall_min_score must be between 0 and 1")
        if self.resolved_penalty < 0:
            raise ValueError("resolved_penalty must be >= 0")


@dataclass
class Match:
    """A recalled memory, or lightweight candidate metadata returned by record."""

    address: str
    summary: str
    fields: Fields
    score: float
    standing: float
    index: Optional[IndexInput] = None
    reasons: Optional[IndexMatch] = None
    kind: Kind = "case"
    status: Status = "active"


@dataclass(frozen=True)
class RecordResult:
    disposition: Literal["opened", "attached", "pending", "write_failed"]
    address: Optional[str] = None
    candidates: tuple[Match, ...] = ()


@dataclass(frozen=True)
class IndexEntry:
    key: str
    standing: float
    kind: Kind
    status: Status

    @classmethod
    def from_container(cls, container: Container) -> IndexEntry:
        return cls(container.key, container.standing, container.kind, container.status)


@dataclass(frozen=True)
class WriteResult:
    kind: Kind
    status: Status
    fields: Fields
    summary: str
    task_description: str = ""
    applicability_description: str = ""


class WriteModelError(RuntimeError):
    """The write model's output could not be read."""


@dataclass
class Memory:
    """Store and recall memories using a text-in/text-out write model."""

    store: Store
    llm: LLM
    embed: Optional[EmbedFn] = None
    keys: Optional[KeyBoundary] = None
    guidance: Optional[str] = None
    settings: Settings = field(default_factory=Settings)

    def __post_init__(self) -> None:
        if self.keys is None:
            self.keys = SemanticKeys(self.embed)
        if self.settings.match_cutoff is None:
            cutoff = 0.72 if isinstance(self.keys, HybridKeys) else 0.5
            self.settings = replace(self.settings, match_cutoff=cutoff)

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
        """Record an observation or return its candidate addresses for review."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a JSON object (a mapping)")
        assert self.keys is not None and self.settings.match_cutoff is not None
        semantic = isinstance(self.keys, SemanticKeys)
        if not semantic and any(value is not None for value in (index, address, create)):
            raise ValueError("index routing options require SemanticKeys")
        entries = self._load_index(user)
        if address is not None and address not in entries:
            raise KeyError(address)
        proposed = self._record_index(record, note, index) if semantic else None
        matches = self._match_entries(entries, proposed if proposed is not None else record, note)
        exact = [m for m in matches if m.reasons and m.reasons.exact_keys]
        candidates = tuple(sorted(
            (m for m in matches if m.score >= self.settings.match_cutoff
             or (m.reasons and (m.reasons.exact_keys or m.reasons.supporting))),
            key=self._rank, reverse=True,
        ))

        if len(exact) > 1 or (address is not None and exact and exact[0].address != address):
            return RecordResult("pending", candidates=candidates)
        if exact:
            address = exact[0].address
        elif semantic and address is None and create is not True:
            eligible = [m for m in candidates if m.reasons and m.reasons.qualifies]
            if len(eligible) == 1:
                address = eligible[0].address
            elif create is False or candidates:
                return RecordResult("pending", candidates=candidates)
        elif not semantic:
            compatible = [m for m in candidates if not (m.reasons and m.reasons.conflicting)]
            best = max(compatible, key=lambda m: m.score, default=None)
            address = best.address if best is not None else None

        container = self._load_container(user, address) if address is not None else Container()
        current = container.key if address is not None else None
        describe = semantic and (
            current is None or SemanticKeys.load(current) is None
        ) and not (index and index.task_description and index.applicability_description)
        prompt = prompts.write_prompt_for_record(
            record, note, container.fields, container.kind, container.status, self.guidance,
            describe_index=describe,
        )
        try:
            result = self._write_container(prompt)
            self._apply_write(container, result)
        except WriteModelError as exc:
            log.warning("record for user %s skipped: %s", user, exc)
            return RecordResult("write_failed", candidates=candidates)

        if isinstance(self.keys, SemanticKeys):
            assert proposed is not None
            if describe:
                proposed = replace(
                    proposed,
                    task_description=(index.task_description if index else "")
                    or result.task_description or proposed.task_description,
                    applicability_description=proposed.applicability_description
                    or result.applicability_description,
                )
            container.key = self.keys.update(proposed, current)
        elif isinstance(self.keys, HybridKeys):
            container.key = self.keys.key_from_container(container.summary, container.fields, record, current)
        else:
            container.key = self.keys.key(record, current)

        target = address if address is not None else new_address()
        self._save_container(user, target, container)
        return RecordResult("attached" if address is not None else "opened", target, candidates)

    def recall(self, user: str, task: str | IndexInput) -> list[Match]:
        """Rank the index and load the top matching memories."""
        if isinstance(task, IndexInput) and not isinstance(self.keys, SemanticKeys):
            raise ValueError("structured recall requires SemanticKeys")
        matches = self._match_entries(self._load_index(user), task)
        matches = [
            m for m in matches if m.score >= self.settings.recall_min_score
            or (m.reasons and m.reasons.exact_keys)
        ]
        matches.sort(key=self._rank, reverse=True)
        result = []
        for match in matches:
            try:
                container = self._load_container(user, match.address)
            except (KeyError, ValueError) as exc:
                log.warning("skipping unreadable container %s for user %s: %s", match.address, user, exc)
                continue
            result.append(replace(match, summary=container.summary, fields=container.fields))
            if len(result) == self.settings.matches_returned:
                break
        return result

    def feedback(
        self,
        user: str,
        addresses: Iterable[str],
        action: Action,
        content: Optional[str] = None,
        *,
        index: Optional[IndexInput] = None,
    ) -> None:
        """Vote on a memory or update its contents and confirmed index."""
        addresses = [addresses] if isinstance(addresses, str) else list(addresses)
        if action not in ("+1", "downvote", "append"):
            raise ValueError(f"unknown action {action!r}; use '+1', 'downvote' or 'append'")
        if index is not None:
            if action != "append" or not isinstance(self.keys, SemanticKeys) or len(addresses) != 1:
                raise ValueError("a confirmed index update requires one address and semantic append")
        if action == "append" and not content and index is None:
            raise ValueError("append needs content or an index update")

        for address in addresses:
            container = self._load_container(user, address)
            if action == "append":
                if content:
                    prompt = prompts.write_prompt_for_append(
                        content, container.fields, container.kind, container.status, self.guidance,
                    )
                    try:
                        self._apply_write(container, self._write_container(prompt))
                    except WriteModelError as exc:
                        log.warning("append to %s for user %s skipped: %s", address, user, exc)
                        continue
                if index is not None:
                    assert isinstance(self.keys, SemanticKeys)
                    container.key = self.keys.update(index, container.key, confirmed=True)
                elif isinstance(self.keys, HybridKeys):
                    container.key = self.keys.key_from_container(
                        container.summary, container.fields, {}, container.key,
                    )
            else:
                delta = self.settings.vote_size if action == "+1" else -self.settings.vote_size
                container.standing += delta
            self._save_container(user, address, container, index.exact_keys if index else ())

    @staticmethod
    def _record_index(
        record: Mapping[str, Any], note: Optional[str], index: Optional[IndexInput],
    ) -> IndexInput:
        fallback = fallback_index(record, note)
        if index is None:
            return fallback
        return replace(index, task_description=index.task_description or fallback.task_description)

    def _rank(self, match: Match) -> tuple[bool, bool, float]:
        score = match.score + self.settings.standing_weight * match.standing
        if match.status == "resolved":
            score -= self.settings.resolved_penalty
        return (
            bool(match.reasons and match.reasons.exact_keys),
            not bool(match.reasons and match.reasons.conflicting),
            score,
        )

    def _match_entries(
        self, entries: Mapping[str, IndexEntry], query: Query | IndexInput,
        note: Optional[str] = None,
    ) -> list[Match]:
        assert self.keys is not None
        if isinstance(self.keys, SemanticKeys):
            if isinstance(query, str):
                query = IndexInput(task_description=query, exact_keys=_extract_identifiers(query))
            assert isinstance(query, IndexInput)
            reasons = {address: self.keys.match(query, entry.key) for address, entry in entries.items()}
        elif isinstance(self.keys, HybridKeys):
            assert not isinstance(query, IndexInput)
            incoming = _extract_identifiers(query)
            scores = self.keys.score_many(query, {addr: entry.key for addr, entry in entries.items()}, note)
            reasons = {}
            for address, entry in entries.items():
                stored = self.keys.identifiers(entry.key)
                conflicts = _identity_conflicts(incoming, stored)
                exact = tuple(key for key in incoming if key in stored) if not conflicts else ()
                reasons[address] = IndexMatch(scores[address], exact, conflicting=conflicts)
        else:
            assert not isinstance(query, IndexInput)
            reasons = {addr: IndexMatch(self.keys.score(query, entry.key)) for addr, entry in entries.items()}
        matches = []
        for address, entry in entries.items():
            indexed = self.keys.load(entry.key) if isinstance(self.keys, SemanticKeys) else None
            matches.append(Match(
                address, indexed.task_description if indexed else "", {}, reasons[address].score,
                entry.standing, indexed, reasons[address], entry.kind, entry.status,
            ))
        return matches

    def _load_container(self, user: str, address: str) -> Container:
        if address == INDEX_ADDRESS:
            raise KeyError(address)
        return Container.loads(self.store.load(user, address))

    def _load_all(self, user: str) -> Iterable[tuple[str, Container]]:
        for address in self.store.list(user):
            if address == INDEX_ADDRESS:
                continue
            try:
                yield address, self._load_container(user, address)
            except (KeyError, ValueError) as exc:
                log.warning("skipping unreadable container %s for user %s: %s", address, user, exc)

    def _load_index(self, user: str) -> dict[str, IndexEntry]:
        with _INDEX_LOCK:
            try:
                raw = json.loads(self.store.load(user, INDEX_ADDRESS))
                if raw["version"] == 1 and not raw.get("dirty"):
                    return {address: IndexEntry(**entry) for address, entry in raw["entries"].items()}
            except (KeyError, ValueError, TypeError, AttributeError):
                pass
            entries = {
                address: IndexEntry.from_container(container)
                for address, container in self._load_all(user)
            }
            self._save_index(user, entries)
            return entries

    def _save_index(self, user: str, entries: Mapping[str, IndexEntry]) -> None:
        self.store.save(user, INDEX_ADDRESS, json.dumps({
            "version": 1, "entries": {address: asdict(entry) for address, entry in entries.items()},
        }))

    def _update_index_entry(
        self, user: str, address: str, container: Container, entries: dict[str, IndexEntry],
    ) -> None:
        entries[address] = IndexEntry.from_container(container)
        self._save_index(user, entries)

    def _save_container(
        self, user: str, address: str, container: Container, new_exact_keys: tuple[str, ...] = (),
    ) -> None:
        with _INDEX_LOCK:
            entries = self._load_index(user)
            if new_exact_keys:
                for other_address, entry in entries.items():
                    other = SemanticKeys.load(entry.key)
                    if other_address != address and other and set(new_exact_keys).intersection(other.exact_keys):
                        raise ValueError("an exact key already belongs to another memory")
            container.write_count += 1
            serialized = container.dumps()
            # Mark the manifest before the two-address write so a restart can
            # rebuild it if the adapter fails after saving the container.
            self.store.save(user, INDEX_ADDRESS, '{"version": 1, "dirty": true}')
            self.store.save(user, address, serialized)
            self._update_index_entry(user, address, container, entries)

    @staticmethod
    def _apply_write(container: Container, result: WriteResult) -> None:
        container.fields = result.fields
        container.summary = result.summary
        container.kind = result.kind
        container.status = result.status

    def _write_container(self, prompt: str) -> WriteResult:
        last: Optional[Exception] = None
        for _ in range(self.settings.write_retries + 1):
            try:
                return _parse_write(self.llm(prompt))
            except Exception as exc:  # model or parse failure
                last = exc
        raise WriteModelError(str(last)) from last


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _parse_object(text: str) -> Any:
    fence = _FENCE.match(text)
    if fence:
        text = fence.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start:end + 1]
    return json.loads(text)


def _parse_write(text: str) -> WriteResult:
    value = _parse_object(text)
    if not isinstance(value, dict):
        raise ValueError("write response must be a JSON object")
    kind, status = value.get("kind"), value.get("status")
    if kind not in ("case", "workflow") or status not in ("active", "resolved"):
        raise ValueError("invalid kind or status in write response")
    summary = value.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("write response must contain a summary")

    def description(name: str) -> str:
        raw = value.get(name)
        return raw.strip()[:500] if isinstance(raw, str) else ""

    return WriteResult(
        kind, status, normalize_fields(value.get("fields")), summary.strip(),
        description("task_description"), description("applicability_description"),
    )
