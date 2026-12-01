"""Inference-time guardrails: kill-switch, protected assets, anti-flapping.

These are deliberately pure (injected clock, no Mininet/ODL imports) so they can
be unit tested without the emulator.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from shn.candidates import CandidatePath

ALLOWED = "ALLOWED"
BLOCKED_KILL_SWITCH = "BLOCKED_KILL_SWITCH"
BLOCKED_PROTECTED_NODE = "BLOCKED_PROTECTED_NODE"
BLOCKED_RATE_LIMIT = "BLOCKED_RATE_LIMIT"
BLOCKED_UNSAFE_STATE = "BLOCKED_UNSAFE_STATE"


@dataclass(frozen=True)
class GuardrailResult:
    code: str
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.code == ALLOWED


@dataclass
class Guardrails:
    rate_limit_max: int = 3
    rate_limit_window_s: float = 10.0
    clock: callable = time.monotonic
    _enabled: bool = True
    _unsafe: bool = False
    _protected_switches: set[str] = field(default_factory=set)
    _protected_links: set[frozenset[str]] = field(default_factory=set)
    _history: dict[str, deque[float]] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_unsafe(self, unsafe: bool) -> None:
        with self._lock:
            self._unsafe = bool(unsafe)

    @property
    def unsafe(self) -> bool:
        with self._lock:
            return self._unsafe

    def set_protected(self, switches: list[str], links: list[list[str] | tuple[str, str]]) -> None:
        with self._lock:
            self._protected_switches = {str(switch) for switch in switches}
            self._protected_links = {frozenset((str(link[0]), str(link[1]))) for link in links}

    @property
    def protected_switches(self) -> list[str]:
        with self._lock:
            return sorted(self._protected_switches)

    @property
    def protected_links(self) -> list[list[str]]:
        with self._lock:
            return [sorted(link) for link in self._protected_links]

    def path_touches_protected(self, path: CandidatePath) -> tuple[bool, str]:
        with self._lock:
            for switch in path.switches:
                if switch in self._protected_switches:
                    return True, f"switch {switch} is protected"
            for a, b in path.links:
                if frozenset((a, b)) in self._protected_links:
                    return True, f"link {a}-{b} is protected"
        return False, ""

    def check(self, demand_id: str, path: CandidatePath | None, automated: bool = True) -> GuardrailResult:
        """Evaluate precedence: unsafe > kill-switch > protected > rate limit."""

        with self._lock:
            if self._unsafe:
                return GuardrailResult(BLOCKED_UNSAFE_STATE, "controller is in an unsafe state")
            if automated and not self._enabled:
                return GuardrailResult(BLOCKED_KILL_SWITCH, "kill-switch is active")
        if path is None:
            return GuardrailResult(ALLOWED)
        protected, reason = self.path_touches_protected(path)
        if protected:
            return GuardrailResult(BLOCKED_PROTECTED_NODE, reason)
        if automated and self._rate_limited(demand_id):
            return GuardrailResult(
                BLOCKED_RATE_LIMIT,
                f"more than {self.rate_limit_max} changes within {self.rate_limit_window_s:.0f}s",
            )
        return GuardrailResult(ALLOWED)

    def _rate_limited(self, demand_id: str) -> bool:
        now = self.clock()
        history = self._history.setdefault(demand_id, deque())
        cutoff = now - self.rate_limit_window_s
        while history and history[0] < cutoff:
            history.popleft()
        return len(history) >= self.rate_limit_max

    def record_change(self, demand_id: str) -> None:
        with self._lock:
            self._history.setdefault(demand_id, deque()).append(self.clock())

    def recent_changes(self) -> dict[str, int]:
        with self._lock:
            now = self.clock()
            cutoff = now - self.rate_limit_window_s
            return {
                demand_id: sum(1 for stamp in history if stamp >= cutoff)
                for demand_id, history in self._history.items()
            }