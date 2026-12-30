"""Writing reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orinscope.core.provenance import plain


def to_json(report: Any) -> str:
    return json.dumps(plain(report), indent=2, sort_keys=False)


def write_json(report: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_json(report) + "\n")
    return p
