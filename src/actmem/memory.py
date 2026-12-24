"""The three calls: ``record``, ``recall`` and ``feedback``."""

from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Literal, Mapping, Optional

from . import prompts
from .container import Container, Fields, Kind, Status, new_address, normalize_fields
from .index import IndexInput, IndexMatch
from .keys import EmbedFn, HybridKeys, KeyBoundary, Query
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
    standing_max: float = 0.15
    standing_scale: float = 5.0
    write_retries: int = 1
    recall_min_score: float = 0.0
    resolved_penalty: float = 0.25

    def __post_init__(self) -> None:
        if not math.isfinite(self.standing_max) or self.standing_max < 0:
            raise ValueError("standing_max must be finite and >= 0")
        if not math.isfinite(self.standing_scale) or self.standing_scale <= 0:
            raise ValueError("standing_scale must be finite and > 0")
        if self.vote_size <= 0:
            raise ValueError("vote_size must be > 0")
        if self.matches_returned < 1:
            raise ValueError("matches_returned must be >= 1")
        if self.write_retries < 0:
            raise ValueError("write_retries must be >= 0")
        if not math.isfinite(self.recall_min_score) or self.recall_min_score < 0:
            raise ValueError("recall_min_score must be finite and >= 0")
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
    disposition: Literal["opened", "attached", "pending", "skipped", "write_failed"]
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
            if self.embed is None:
                raise ValueError("Memory requires an embedding function for HybridKeys")
            self.keys = HybridKeys(self.embed)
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
        """Record an observation, skip it, or return its candidates for review."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a JSON object (a mapping)")
        assert self.keys is not None and self.settings.match_cutoff is not None
        hybrid = isinstance(self.keys, HybridKeys)
        if not hybrid and any(value is not None for value in (index, address, create)):
            raise ValueError("index routing options require HybridKeys")
        entries = self._load_index(user, persist_rebuild=False)
        if address is not None and address not in entries:
            raise KeyError(address)
        matches = self._match_entries(entries, record, note, index=index)
        candidates = tuple(sorted(
            (match for match in matches if match.score >= self.settings.match_cutoff),
            key=lambda match: match.score, reverse=True,
        ))
        if address is None and create is not True:
            if create is False:
                reviewed = [
                    match for match in candidates
                    if match.reasons and (match.reasons.exact_keys or match.reasons.qualifies)
                ]
                if len(reviewed) != 1:
                    return RecordResult("pending", candidates=candidates)
                address = reviewed[0].address
            elif candidates:
                address = candidates[0].address

        container = self._load_container(user, address) if address is not None else Container()
        current = container.key if address is not None else None
        prompt = prompts.write_prompt_for_record(
            record, note, container.fields, container.kind, container.status, self.guidance,
        )
        try:
            result = self._write_container(prompt, allow_skip=True)
        except WriteModelError as exc:
            log.warning("record for user %s failed: %s", user, exc)
            return RecordResult("write_failed", candidates=candidates)
        if result is None:
            return RecordResult("skipped", candidates=candidates)
        self._apply_write(container, result)

        if isinstance(self.keys, HybridKeys):
            container.key = self.keys.key_from_container(
                container.summary, container.fields, record, current, index=index,
            )
        else:
            container.key = self.keys.key(record, current)

        target = address if address is not None else new_address()
        self._save_container(user, target, container, entries)
        return RecordResult("attached" if address is not None else "opened", target, candidates)

    def recall(self, user: str, task: str | IndexInput) -> list[Match]:
        """Rank the index and load the top matching memories."""
        if isinstance(task, IndexInput) and not isinstance(self.keys, HybridKeys):
            raise ValueError("structured recall requires HybridKeys")
        matches = self._match_entries(self._load_index(user), task)
        matches = [
            m for m in matches if m.score >= self.settings.recall_min_score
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
        refresh_key: bool = False,
    ) -> None:
        """Vote on a memory or update its contents and confirmed index."""
        addresses = [addresses] if isinstance(addresses, str) else list(addresses)
        if action not in ("+1", "downvote", "append"):
            raise ValueError(f"unknown action {action!r}; use '+1', 'downvote' or 'append'")
        if index is not None:
            if action != "append" or not isinstance(self.keys, HybridKeys) or len(addresses) != 1:
                raise ValueError("a confirmed index update requires one address and HybridKeys")
        if refresh_key and (action != "append" or not isinstance(self.keys, HybridKeys)):
            raise ValueError("refresh_key requires append with HybridKeys")
        if action == "append" and not content and index is None and not refresh_key:
            raise ValueError("append needs content, an index update, or a key refresh")

        for address in addresses:
            container = self._load_container(user, address)
            if action == "append":
                if content:
                    prompt = prompts.write_prompt_for_append(
                        content, container.fields, container.kind, container.status, self.guidance,
                    )
                    try:
                        result = self._write_container(prompt)
                    except WriteModelError as exc:
                        log.warning("append to %s for user %s skipped: %s", address, user, exc)
                        continue
                    assert result is not None
                    self._apply_write(container, result)
                if isinstance(self.keys, HybridKeys) and (refresh_key or index is not None):
                    container.key = self.keys.key_from_container(
                        container.summary, container.fields, {}, container.key, index=index, confirmed=True,
                    )
            else:
                delta = self.settings.vote_size if action == "+1" else -self.settings.vote_size
                container.standing += delta
            self._save_container(user, address, container)

    def _rank(self, match: Match) -> float:
        adjustment = self.settings.standing_max * math.tanh(match.standing / self.settings.standing_scale)
        penalty = self.settings.resolved_penalty if match.status == "resolved" else 0.0
        return match.score + adjustment - penalty

    def _match_entries(
        self, entries: Mapping[str, IndexEntry], query: Query | IndexInput,
        note: Optional[str] = None, *, index: Optional[IndexInput] = None,
    ) -> list[Match]:
        assert self.keys is not None
        if isinstance(self.keys, HybridKeys):
            reasons = self.keys.match_many(
                query, {addr: entry.key for addr, entry in entries.items()}, note, index=index,
            )
        else:
            assert not isinstance(query, IndexInput)
            reasons = {addr: IndexMatch(self.keys.score(query, entry.key)) for addr, entry in entries.items()}
        matches = []
        for address, entry in entries.items():
            indexed = self.keys.load(entry.key) if isinstance(self.keys, HybridKeys) else None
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

    def _load_index(self, user: str, *, persist_rebuild: bool = True) -> dict[str, IndexEntry]:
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
            if persist_rebuild:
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
        self, user: str, address: str, container: Container,
        entries: Optional[dict[str, IndexEntry]] = None,
    ) -> None:
        with _INDEX_LOCK:
            if entries is None:
                entries = self._load_index(user)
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

    def _write_container(self, prompt: str, *, allow_skip: bool = False) -> Optional[WriteResult]:
        last: Optional[Exception] = None
        for _ in range(self.settings.write_retries + 1):
            try:
                return _parse_write(self.llm(prompt), allow_skip=allow_skip)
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


def _parse_write(text: str, *, allow_skip: bool = False) -> Optional[WriteResult]:
    value = _parse_object(text)
    if not isinstance(value, dict):
        raise ValueError("write response must be a JSON object")
    skip = value.get("skip", False)
    if not isinstance(skip, bool):
        raise ValueError("skip must be a JSON boolean")
    if skip:
        if not allow_skip:
            raise ValueError("skip is only supported for record writes")
        return None
    kind, status = value.get("kind"), value.get("status")
    if kind not in ("case", "workflow") or status not in ("active", "resolved"):
        raise ValueError("invalid kind or status in write response")
    summary = value.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("write response must contain a summary")

    return WriteResult(kind, status, normalize_fields(value.get("fields")), summary.strip())
