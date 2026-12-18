"""Custom key protocol and compatibility with the original placeholder keys.

The default implementation is SemanticKeys in index.py. The original key
format is retained for existing data and explicitly configured integrations.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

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
    """A stand-in key boundary.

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
