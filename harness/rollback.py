"""LIFO stack of Agent-executed path changes for manual rollback (FR-9)."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from shn.candidates import CandidatePath


@dataclass(frozen=True)
class RollbackEntry:
    demand_index: int
    demand_id: str
    previous_path: CandidatePath
    new_path: CandidatePath
    executed_at: float


class RollbackStack:
    def __init__(self, depth: int = 10) -> None:
        self.depth = max(1, int(depth))
        self._entries: deque[RollbackEntry] = deque(maxlen=self.depth)
        self._lock = threading.RLock()

    def push(self, entry: RollbackEntry) -> None:
        with self._lock:
            self._entries.append(entry)

    def pop(self) -> RollbackEntry | None:
        with self._lock:
            if not self._entries:
                return None
            return self._entries.pop()

    def peek(self) -> RollbackEntry | None:
        with self._lock:
            return self._entries[-1] if self._entries else None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def describe(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "demand": entry.demand_id,
                    "from_path": entry.previous_path.index,
                    "to_path": entry.new_path.index,
                    "executed_at": entry.executed_at,
                }
                for entry in reversed(self._entries)
            ]