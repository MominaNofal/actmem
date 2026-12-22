"""Storage adapter.

The user implements three methods; the library calls nothing else on the store.

* Containers and the reserved per-user index each occupy one string.
* There is no delete: a container, once created, stays.
* When two writes collide, the last one wins.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Protocol, runtime_checkable

INDEX_ADDRESS = "__index__"


@runtime_checkable
class Store(Protocol):
    """The storage adapter interface."""

    def save(self, user: str, address: str, value: str) -> None:
        """Store one string under a user and an address, replacing any earlier value."""
        ...

    def load(self, user: str, address: str) -> str:
        """Return the string stored there. Raise ``KeyError`` if there is none."""
        ...

    def list(self, user: str) -> List[str]:
        """Return all of the user's addresses."""
        ...


class InMemoryStore:
    """Example store that keeps containers in a dict. Useful for development."""

    def __init__(self) -> None:
        self._data: Dict[str, Dict[str, str]] = {}
        self._lock = threading.Lock()

    def save(self, user: str, address: str, value: str) -> None:
        with self._lock:
            self._data.setdefault(user, {})[address] = value

    def load(self, user: str, address: str) -> str:
        with self._lock:
            return self._data[user][address]

    def list(self, user: str) -> List[str]:
        with self._lock:
            return list(self._data.get(user, {}))


class JSONFileStore:
    """Example store that keeps one JSON file per user in a directory.

    Each file maps address -> container string. Writes go to a temp file and
    are renamed into place, so a crash never leaves a half-written file.
    """

    def __init__(self, directory: str | os.PathLike) -> None:
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, user: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in user)
        return self._dir / f"{safe}.json"

    def _read(self, user: str) -> Dict[str, str]:
        path = self._path(user)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, user: str, address: str, value: str) -> None:
        with self._lock:
            data = self._read(user)
            data[address] = value
            path = self._path(user)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            os.replace(tmp, path)

    def load(self, user: str, address: str) -> str:
        with self._lock:
            return self._read(user)[address]

    def list(self, user: str) -> List[str]:
        with self._lock:
            return list(self._read(user))
