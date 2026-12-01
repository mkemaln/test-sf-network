import sys
import types

import pytest

from harness.runtime import MininetRuntime
from shn.config import load_topology, load_training


def make_runtime():
    return MininetRuntime(load_topology(), load_training(), "password")


def test_diagnostics_without_build_does_not_raise():
    runtime = make_runtime()
    diagnostics = runtime.telemetry_diagnostics()
    assert diagnostics["built"] is False
    assert "did not reach telemetry" in diagnostics["reason"]


def test_build_cleans_before_and_after_a_failed_start(monkeypatch):
    events = []

    class FailingNetwork:
        def start(self):
            events.append("start")
            raise RuntimeError("RTNETLINK answers: File exists")

        def stop(self):
            events.append("stop")

    fake = types.ModuleType("shn.env.mininet_topo")

    def cleanup_network():
        events.append("cleanup")

    def make_network(topology):
        events.append("make")
        return FailingNetwork()

    fake.cleanup_network = cleanup_network
    fake.make_network = make_network
    monkeypatch.setitem(sys.modules, "shn.env.mininet_topo", fake)

    runtime = make_runtime()
    with pytest.raises(RuntimeError, match="File exists"):
        runtime.build()

    assert events == ["cleanup", "make", "start", "stop", "cleanup"]
    assert runtime.network is None
    assert runtime.telemetry is None


def test_stop_cleans_even_when_network_is_none(monkeypatch):
    events = []
    fake = types.ModuleType("shn.env.mininet_topo")
    fake.cleanup_network = lambda: events.append("cleanup")
    fake.make_network = lambda topology: None
    monkeypatch.setitem(sys.modules, "shn.env.mininet_topo", fake)

    runtime = make_runtime()
    runtime.stop()
    assert events == ["cleanup"]