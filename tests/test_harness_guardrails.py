from harness.guardrails import (
    ALLOWED,
    BLOCKED_KILL_SWITCH,
    BLOCKED_PROTECTED_NODE,
    BLOCKED_RATE_LIMIT,
    Guardrails,
)
from shn.candidates import CandidatePath


def make_path(index=0, switches=("s1", "s2"), links=(("s1", "s2"),)):
    return CandidatePath("d1", index, switches, links, len(links), 3.0)


def test_kill_switch_blocks_automated_only():
    guard = Guardrails()
    guard.set_enabled(False)
    assert guard.check("d1", make_path(), automated=True).code == BLOCKED_KILL_SWITCH
    assert guard.check("d1", make_path(), automated=False).code == ALLOWED


def test_protected_switch_and_link():
    guard = Guardrails()
    guard.set_protected(["s2"], [])
    assert guard.check("d1", make_path(), automated=True).code == BLOCKED_PROTECTED_NODE
    guard.set_protected([], [["s1", "s2"]])
    assert guard.check("d1", make_path(), automated=True).code == BLOCKED_PROTECTED_NODE
    guard.set_protected([], [["s3", "s4"]])
    assert guard.check("d1", make_path(), automated=True).code == ALLOWED


def test_rate_limit_counts_executed_changes_only():
    now = [0.0]
    guard = Guardrails(rate_limit_max=2, rate_limit_window_s=10.0, clock=lambda: now[0])
    path = make_path()
    guard.record_change("d1")
    guard.record_change("d1")
    assert guard.check("d1", path, automated=True).code == BLOCKED_RATE_LIMIT
    now[0] = 11.0
    assert guard.check("d1", path, automated=True).code == ALLOWED
    guard.record_change("d1")
    assert guard.check("d1", path, automated=True).code == ALLOWED


def test_precedence_unsafe_over_kill_over_protected():
    guard = Guardrails()
    guard.set_enabled(False)
    guard.set_protected(["s1"], [])
    guard.set_unsafe(True)
    from harness.guardrails import BLOCKED_UNSAFE_STATE

    assert guard.check("d1", make_path(), automated=True).code == BLOCKED_UNSAFE_STATE
    guard.set_unsafe(False)
    assert guard.check("d1", make_path(), automated=True).code == BLOCKED_KILL_SWITCH