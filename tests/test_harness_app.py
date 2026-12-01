import sys
import types

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    fake = types.ModuleType("harness.runtime")

    class MininetRuntime:
        def __init__(self, topology, training, password):
            self.topology = topology
            self.training = training
            self.password = password
            self.adapter = None
            self.candidates = []

        def build(self):
            pass

        def stop(self):
            pass

        def path_rules(self, demand, path, priority):
            return []

    fake.MininetRuntime = MininetRuntime
    monkeypatch.setitem(sys.modules, "harness.runtime", fake)

    from harness.settings import RuntimeConfig

    config = RuntimeConfig(
        session_duration_s=60,
        topology_discovery_s=1,
        datapath_timeout_s=1,
        calibration_intervals=1,
        calibration_timeout_s=5,
        refresh_hz=1.0,
        rate_limit_max=3,
        rate_limit_window_s=10.0,
        rollback_depth=10,
        allow_random_failure=True,
        log_dir=tmp_path,
        log_max_bytes=100_000,
        log_backup_count=3,
        poll_timeout_s=2.0,
        poll_failures_before_pause=3,
        allow_upload=False,
        default_model="results/dqn_seed0/model.zip",
    )

    import harness.app as app_module

    monkeypatch.setattr(app_module, "load_runtime", lambda path=None: config)
    return TestClient(app_module.create_app())


def test_health_and_state(client):
    assert client.get("/health").json()["status"] == "ok"
    state = client.get("/api/state").json()
    assert state["state"] == "IDLE"
    assert state["mode"] == "shadow"


def test_models_listing(client):
    body = client.get("/api/models").json()
    assert "available" in body
    assert isinstance(body["available"], list)


def test_guardrails_protect_roundtrip(client):
    response = client.post("/api/guardrails/protect", json={"switches": ["s2"], "links": [["s1", "s2"]]})
    assert response.status_code == 200
    body = response.json()
    assert body["protected_switches"] == ["s2"]
    assert body["protected_links"] == [["s1", "s2"]]


def test_agent_start_without_session_is_rejected(client):
    response = client.post("/api/agent/start", json={})
    assert response.status_code == 409


def test_index_served(client):
    assert client.get("/").status_code == 200