"""Readings that remember where they came from.

Every value orinscope reports is wrapped in a :class:`Reading`. A reading is
either *measured* (read from the device), *computed* (derived from other
numbers or from a model description), or *unknown* (the read failed, with the
reason kept next to the source). Nothing is silently defaulted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Status = Literal["measured", "computed", "unknown"]


@dataclass(frozen=True)
class Reading:
    value: Any
    source: str
    status: Status
    reason: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def known(self) -> bool:
        return self.status != "unknown"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"value": self.value, "source": self.source, "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        out.update(_plain(self.detail))
        return out


def measured(value: Any, source: str, **detail: Any) -> Reading:
    return Reading(value, source, "measured", None, detail)


def computed(value: Any, source: str, **detail: Any) -> Reading:
    return Reading(value, source, "computed", None, detail)


def unknown(source: str, reason: str, **detail: Any) -> Reading:
    return Reading(None, source, "unknown", reason, detail)


def _plain(obj: Any) -> Any:
    """Convert nested readings, tuples and dataclass-like objects to JSON-ready values."""
    if isinstance(obj, Reading):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):  # numpy scalars
        try:
            return obj.item()
        except (TypeError, ValueError):
            return obj
    return obj


def plain(obj: Any) -> Any:
    return _plain(obj)
