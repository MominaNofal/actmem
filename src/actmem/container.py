"""Container format.

The library owns this format. A container is stored as one JSON string::

    {
      "version": 1,
      "key": "<output of key()>",
      "standing": 0,
      "summary": "Two loans. Loan A is paid monthly. Loan B is paid off.",
      "fields": {
        "loan A": {"payment": "1200", "status": "open"},
        "loan B": {"payment": "450", "status": "paid off"}
      }
    }

The outer shape is fixed. Group names and field names inside ``fields`` are
free-form and written by the write model.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict

FORMAT_VERSION = 1

Fields = Dict[str, Dict[str, str]]


class ContainerFormatError(ValueError):
    """A stored string is not a container this library can read."""


def new_address() -> str:
    """Generate a unique, permanent address for a new container."""
    return uuid.uuid4().hex


@dataclass
class Container:
    key: str = ""
    standing: float = 0
    summary: str = ""
    fields: Fields = field(default_factory=dict)
    version: int = FORMAT_VERSION

    def dumps(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "key": self.key,
                "standing": self.standing,
                "summary": self.summary,
                "fields": self.fields,
            },
            ensure_ascii=False,
        )

    @classmethod
    def loads(cls, value: str) -> "Container":
        try:
            data: Any = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ContainerFormatError(f"container is not JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ContainerFormatError("container must be a JSON object")
        version = data.get("version")
        if version != FORMAT_VERSION:
            raise ContainerFormatError(f"unsupported container version: {version!r}")
        fields = data.get("fields", {})
        if not isinstance(fields, dict):
            raise ContainerFormatError("container 'fields' must be an object")
        return cls(
            key=str(data.get("key", "")),
            standing=data.get("standing", 0),
            summary=str(data.get("summary", "")),
            fields=normalize_fields(fields),
            version=version,
        )


def normalize_fields(raw: Any) -> Fields:
    """Coerce a fields object into ``{group: {name: str}}``.

    Raises ``ValueError`` if the shape is wrong, so a bad model output is
    rejected rather than stored.
    """
    if not isinstance(raw, dict):
        raise ValueError("fields must be an object of groups")
    out: Fields = {}
    for group, values in raw.items():
        if not isinstance(values, dict):
            raise ValueError(f"group {group!r} must be an object of fields")
        out[str(group)] = {
            str(name): value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            for name, value in values.items()
        }
    return out
