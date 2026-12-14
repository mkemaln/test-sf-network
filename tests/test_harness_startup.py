import pytest

from harness.audit import AuditLog, RotatingJSONLWriter
from harness.engine import ERROR, READY, SessionEngine, SessionError
from harness.guardrails import Guardrails
from harness.programmer import FlowProgrammer
from shn.config import load_topology, load_training
from tests.harness_fakes import FakeModel, FakeRuntime, NullRuntimeConfig


def build_engine(tmp_path):
    topology = load_topology()
    training = load_training()
    runtime = FakeRuntime(topology, training)
    runtime.build()
    config = NullRuntimeConfig(tmp_path)
    audit = AuditLog(RotatingJSONLWriter(config.log_dir / "audit.jsonl", 100_000, 3), "s-test")
    model = FakeModel([0])
    guardrails = Guardrails(3, 10.0)
    engine = SessionEngine(
        topology,
        training,
        config,
        runtime,
        audit,
        model_provider=lambda: model,
        model_provenance={"verified": True},
        guardrails=guardrails,
        programmer=FlowProgrammer(runtime.adapter, guardrails),
    )
    engine.runtime_config.calibration_intervals = 1
    return engine, runtime, audit


def test_session_start_waits_for_datapath(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    runtime.datapath_ready = False
    with pytest.raises(SessionError):
        engine.start_session()
    assert engine.state == ERROR
    record = [r for r in audit.filter() if r["event"] == "SESSION_START_FAILED"][-1]
    assert "datapath not ready" in record["detail"]
    assert "diagnostics" in record


def test_calibration_failure_records_diagnostics(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    runtime.force_invalid = True
    engine.runtime_config.calibration_timeout_s = 0.1
    with pytest.raises(SessionError):
        engine.start_session()
    assert engine.state == ERROR
    record = [r for r in audit.filter() if r["event"] == "SESSION_START_FAILED"][-1]
    assert "collected" in record["detail"]
    assert record["diagnostics"]["diagnostics"] == "fake"


def test_happy_path_reaches_ready(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    engine.start_session()
    assert engine.state == READY


def test_build_failure_is_logged_with_diagnostics(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)

    def fail():
        raise RuntimeError("RTNETLINK answers: File exists")

    runtime.build = fail
    with pytest.raises(RuntimeError, match="File exists"):
        engine.start_session()
    assert engine.state == ERROR
    record = [r for r in audit.filter() if r["event"] == "SESSION_START_FAILED"][-1]
    assert "File exists" in record["detail"]
    assert record["diagnostics"]["diagnostics"] == "fake"
    assert runtime.stops >= 1


def test_injected_link_is_red_even_when_odl_still_reports_up(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    engine.start_session()
    # FakeRuntime keeps reporting every link as up; the harness still knows it
    # brought the link down, so the display must be red immediately.
    link = ("s1", "s2")
    engine.failure_injected = True
    engine.failure_restored = False
    engine.failure_link = link
    health = {item["id"]: item for item in engine.link_health()}
    assert health["s1-s2"]["health"] == "red"
    assert health["s1-s2"]["up"] == 0
    assert health["s1-s6"]["health"] == "green"

    engine.failure_restored = True
    health = {item["id"]: item for item in engine.link_health()}
    assert health["s1-s2"]["health"] == "green"


def test_manual_reroute_reports_route_and_down_link_warning(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    engine.start_session()
    # D1's initial path p0 is s1->s6->s5; fail that link.
    engine.failure_injected = True
    engine.failure_restored = False
    engine.failure_link = ("s6", "s5")

    noop = engine.manual_reroute(0, 0)
    assert noop["execution"] == "SKIPPED_NOOP"
    assert noop["already_active"] is True
    assert noop["switches"] == ["s1", "s6", "s5"]
    assert "s6-s5" in noop["warning"]

    reroute = engine.manual_reroute(0, 1)
    assert reroute["execution"] == "EXECUTED"
    assert reroute["switches"] == ["s1", "s3", "s5"]
    assert reroute["warning"] is None
    assert "s1→s3→s5" in reroute["message"]

    events = audit.filter(event="MANUAL_REROUTE")
    assert events and "s1→s3→s5" in events[-1]["detail"]

    snapshot = engine.snapshot()
    assert snapshot["paths"]["d1"][1]["links"] == [["s1", "s3"], ["s3", "s5"]]


def test_shutdown_stops_runtime_and_sets_idle(tmp_path):
    engine, runtime, audit = build_engine(tmp_path)
    engine.start_session()
    engine.shutdown()
    assert engine.state == "IDLE"
    assert any(r["event"] == "HARNESS_SHUTDOWN" for r in audit.filter())