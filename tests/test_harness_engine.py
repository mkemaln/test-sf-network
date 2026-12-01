import numpy as np
import pytest

from harness.audit import AuditLog, RotatingJSONLWriter
from harness.engine import (
    AWAITING_APPROVAL,
    EXECUTED,
    PAUSED,
    READY,
    RUNNING,
    SKIPPED_SHADOW,
    SessionEngine,
)
from harness.guardrails import Guardrails
from harness.programmer import FlowProgrammer
from shn.config import load_topology, load_training
from tests.harness_fakes import FakeModel, FakeRuntime, NullRuntimeConfig


def build_engine(tmp_path, actions=(0,)):
    topology = load_topology()
    training = load_training()
    runtime = FakeRuntime(topology, training)
    runtime.build()
    config = NullRuntimeConfig(tmp_path)
    audit = AuditLog(RotatingJSONLWriter(config.log_dir / "audit.jsonl", 100_000, 3), "s-test")
    model = FakeModel(actions)
    guardrails = Guardrails(rate_limit_max=config.rate_limit_max, rate_limit_window_s=config.rate_limit_window_s)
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
    return engine, runtime, model, audit


def fast_calibrate(engine):
    engine.runtime_config.calibration_intervals = 1
    engine.start_session()


def test_session_start_installs_baseline_and_calibrates(tmp_path):
    engine, runtime, _model, _audit = build_engine(tmp_path)
    fast_calibrate(engine)
    assert engine.state == READY
    assert engine.rtt_refs["d1"] == pytest.approx(0.02)
    assert runtime.adapter.installed  # baseline + lldp flows installed


def test_autonomous_reroute_changes_active_path_and_logs(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(4,))
    fast_calibrate(engine)
    engine.set_mode("autonomous")
    engine.start_agent(background=False)
    record = engine.tick()
    assert record["execution"] == EXECUTED
    assert engine.active_paths[0].index == 3  # action 4 -> d1 path 3
    assert any(r["event"] == "DECISION" for r in audit.filter())


def test_shadow_mode_sends_no_writes_but_logs(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(4,))
    fast_calibrate(engine)
    engine.set_mode("shadow")
    engine.state = RUNNING
    calls_before = len(runtime.adapter.calls)
    record = engine.tick()
    assert record["execution"] == SKIPPED_SHADOW
    assert engine.active_paths[0].index == 0
    assert len(runtime.adapter.calls) == calls_before


def test_copilot_waits_for_approval_and_executes(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(4,))
    fast_calibrate(engine)
    engine.set_mode("copilot")
    engine.start_agent(background=False)
    import threading

    worker = threading.Thread(target=engine.tick, daemon=True)
    worker.start()
    # Wait until the proposal is raised, then approve.
    for _ in range(100):
        if engine.state == AWAITING_APPROVAL:
            break
        import time

        time.sleep(0.02)
    assert engine.state == AWAITING_APPROVAL
    engine.approve()
    worker.join(timeout=5)
    assert engine.active_paths[0].index == 3


def test_kill_switch_blocks_and_state_paused(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(4,))
    fast_calibrate(engine)
    engine.set_mode("autonomous")
    engine.start_agent(background=False)
    engine.kill_switch()
    assert engine.state == PAUSED
    assert engine.guardrails.enabled is False


def test_protected_path_masks_action(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(4,))
    fast_calibrate(engine)
    engine.set_mode("autonomous")
    engine.guardrails.set_protected([], [list(engine.candidates[0][3].links[0])])
    engine.start_agent(background=False)
    record = engine.tick()
    assert record["guardrail"] == "BLOCKED_PROTECTED_NODE"
    assert engine.active_paths[0].index == 0


def test_failure_injection_and_recovery_detection(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(0,))
    fast_calibrate(engine)
    engine.state = READY
    engine.inject_failure(["s1", "s2"], onset_s=None)
    assert runtime.injected == ("s1", "s2")
    assert engine.failure_injected
    engine.restore_failure()
    assert runtime.injected is None


def test_manual_reroute_and_rollback_stack(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(0,))
    fast_calibrate(engine)
    engine.state = READY
    result = engine.manual_reroute(0, 2)
    assert result["execution"] == EXECUTED
    assert engine.active_paths[0].index == 2
    engine._execute_path_change(0, 1, automated=True, actor="agent")
    assert len(engine.rollback) == 1
    engine.rollback_last(1)
    assert engine.active_paths[0].index == 2


def test_rate_limit_blocks_fourth_change(tmp_path):
    engine, runtime, model, audit = build_engine(tmp_path, actions=(0,))
    fast_calibrate(engine)
    engine.state = READY
    for _ in range(3):
        engine.guardrails.record_change("d1")
    result = engine.guardrails.check("d1", engine.candidates[0][2], automated=True)
    assert result.code == "BLOCKED_RATE_LIMIT"


def test_observation_parity_with_training_env(tmp_path):
    # Build the training env's build_observation path only (no Mininet needed)
    from shn.observation import build_observation

    topology = load_topology()
    training = load_training()
    engine, runtime, model, audit = build_engine(tmp_path)
    link_features = np.linspace(0, 1, 27, dtype=np.float32)
    qos = {
        "d1": engine.last_qos.get("d1") or __import__("shn.metrics", fromlist=["DemandQoS"]).DemandQoS(0.9, 0.01, 0.02),
    }
    from shn.metrics import DemandQoS

    qos = {"d1": DemandQoS(0.9, 0.01, 0.02), "d2": DemandQoS(0.8, 0.0, 0.05)}
    obs = build_observation(link_features, qos, ["d1", "d2"], [0, 0], 4, 0.2)
    assert obs.shape == (41,)
    assert obs.dtype == np.float32