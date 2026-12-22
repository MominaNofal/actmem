"""Container format.

The library owns this format. A container is stored as one JSON string::

    {
      "kind": "case",
      "status": "active",
      "write_count": 1,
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
from typing import Any, Dict, Literal

Fields = Dict[str, Dict[str, str]]
Kind = Literal["case", "workflow"]
Status = Literal["active", "resolved"]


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
    kind: Kind = "case"
    status: Status = "active"
    write_count: int = 0

    def dumps(self) -> str:
        return json.dumps(
            {
                "key": self.key,
                "standing": self.standing,
                "summary": self.summary,
                "fields": self.fields,
                "kind": self.kind,
                "status": self.status,
                "write_count": self.write_count,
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
        kind = data.get("kind")
        status = data.get("status")
        write_count = data.get("write_count")
        if kind not in ("case", "workflow") or status not in ("active", "resolved"):
            raise ContainerFormatError("invalid container kind or status")
        if type(write_count) is not int or write_count < 0:
            raise ContainerFormatError("write_count must be a nonnegative integer")
        fields = data.get("fields", {})
        if not isinstance(fields, dict):
            raise ContainerFormatError("container 'fields' must be an object")
        return cls(
            key=str(data.get("key", "")),
            standing=data.get("standing", 0),
            summary=str(data.get("summary", "")),
            fields=normalize_fields(fields),
            kind=kind,
            status=status,
            write_count=write_count,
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
