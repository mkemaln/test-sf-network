import pytest

from harness.guardrails import Guardrails
from harness.programmer import FlowProgrammer, WriteBlocked
from shn.env.odl_adapter import FlowRule


class RecordingAdapter:
    def __init__(self, disable_after_put=False):
        self.calls = []
        self.installed = set()
        self.disable_after_put = disable_after_put
        self.guardrails = None

    def _request(self, method, path, body=None):
        flow_id = path.split("/flow=")[-1]
        self.calls.append((method, flow_id))
        if method == "PUT":
            self.installed.add(flow_id)
            if self.disable_after_put:
                self.guardrails.set_enabled(False)
        elif method == "DELETE":
            self.installed.discard(flow_id)

        class Response:
            status_code = 200

        return Response()

    def _verify_installed(self, rules, timeout_s):
        pass


def test_kill_switch_blocks_before_any_put():
    guard = Guardrails()
    adapter = RecordingAdapter()
    programmer = FlowProgrammer(adapter, guard)
    guard.set_enabled(False)
    with pytest.raises(WriteBlocked):
        programmer.install_rules([FlowRule("openflow:1", "a", {})], [], False, 1.0)
    assert adapter.calls == []


def test_kill_switch_during_install_rolls_back_cleanly():
    guard = Guardrails()
    adapter = RecordingAdapter(disable_after_put=True)
    adapter.guardrails = guard
    programmer = FlowProgrammer(adapter, guard)
    rules = [FlowRule("openflow:1", "a", {}), FlowRule("openflow:1", "b", {})]
    with pytest.raises(WriteBlocked):
        programmer.install_rules(rules, [], False, 1.0)
    # First PUT happened, then the guard halted the second; cleanup DELETE must
    # still run even though the kill-switch is active.
    assert adapter.calls == [("PUT", "a"), ("DELETE", "a")]
    assert adapter.installed == set()


def test_manual_writes_bypass_kill_switch_but_not_unsafe():
    guard = Guardrails()
    adapter = RecordingAdapter()
    programmer = FlowProgrammer(adapter, guard)
    guard.set_enabled(False)
    programmer.install_rules([FlowRule("openflow:1", "a", {})], [], False, 1.0, automated=False)
    assert ("PUT", "a") in adapter.calls
    guard.set_unsafe(True)
    with pytest.raises(WriteBlocked):
        programmer.delete_rules([FlowRule("openflow:1", "a", {})], automated=False)