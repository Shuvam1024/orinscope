"""A thin, swappable view of the filesystem and command line.

Probes never touch `/` or `subprocess` directly. They go through a
:class:`System`, so tests can point them at a fake root and canned command
output, and a run on a laptop reports unknowns instead of crashing.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

Runner = Callable[[list[str]], "str | None"]


def run_command(argv: list[str], timeout: float = 5.0) -> str | None:
    if shutil.which(argv[0]) is None:
        return None
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return done.stdout


@dataclass
class System:
    root: Path = Path("/")
    runner: Runner = field(default=run_command)

    def path(self, rel: str) -> Path:
        return self.root / rel.lstrip("/")

    def read(self, rel: str) -> str | None:
        try:
            return self.path(rel).read_text(errors="replace").replace("\x00", "").strip()
        except OSError:
            return None

    def glob(self, pattern: str) -> list[Path]:
        return sorted(self.root.glob(pattern.lstrip("/")))

    def run(self, argv: list[str]) -> str | None:
        return self.runner(argv)
