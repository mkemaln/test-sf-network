"""Fakes shared by harness tests: in-memory runtime, model, and adapter."""

from __future__ import annotations

import numpy as np

from shn.metrics import DemandQoS


class FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.installed: set[str] = set()

    def _request(self, method, path, body=None):
        flow_id = path.split("/flow=")[-1]
        self.calls.append((method, flow_id))
        if method == "PUT":
            self.installed.add(flow_id)
        elif method == "DELETE":
            self.installed.discard(flow_id)

        class Response:
            status_code = 200

        return Response()

    def _verify_installed(self, rules, timeout_s):
        missing = {rule.flow_id for rule in rules} - self.installed
        if missing:
            raise RuntimeError(f"missing flows: {missing}")

    def get_installed_flow_ids(self, node):
        return set(self.installed)

    def get_topology_links(self):
        return set()

    def get_port_stats(self):
        return {}


class FakeRuntime:
    def __init__(self, topology, training) -> None:
        from shn.candidates import compute_candidates

        self.topology = topology
        self.training = training
        self.candidates = compute_candidates(topology, int(training["candidates"]["k"]))
        self.adapter = FakeAdapter()
        self.mac_map = {host["name"]: f"00:00:00:00:00:{index:02d}" for index, host in enumerate(topology["hosts"])}
        self.dpid_map = {switch: f"openflow:{index + 1}" for index, switch in enumerate(topology["switches"])}
        self.injected: tuple[str, str] | None = None
        self.healthy = True
        self.datapath_ready = True
        self.force_invalid = False
        self.builds = 0
        self.stops = 0
        self.reset_calls = 0
        self.ports = {}
        for switch in topology["switches"]:
            for peer in topology["switches"]:
                self.ports[(switch, peer)] = abs(hash((switch, peer))) % 90 + 1

    # build/lifecycle -------------------------------------------------------
    def build(self) -> None:
        self.builds += 1

    def stop(self) -> None:
        self.stops += 1

    def wait_for_topology(self, timeout_s):
        expected = {frozenset((self.dpid_map[l["a"]], self.dpid_map[l["b"]])) for l in self.topology["links"]}
        return len(expected), len(expected)

    def topology_links(self):
        return set()

    def get_port_stats(self):
        return {}

    def start_servers(self):
        self.servers_started = getattr(self, "servers_started", 0) + 1

    def wait_for_datapath(self, timeout_s):
        total = len(self.topology["demands"])
        return (total, total) if self.datapath_ready else (0, total)

    def start_clients(self, duration_s):
        pass

    def stop_clients(self):
        pass

    def telemetry_diagnostics(self):
        return {"diagnostics": "fake", "listening": False}

    def set_baseline_stats(self, stats):
        pass

    # telemetry -------------------------------------------------------------
    def sample(self, delta_s):
        n_links = len(self.topology["links"])
        features = np.zeros(3 * n_links, dtype=np.float32)
        for index in range(n_links):
            features[index * 3] = 0.0 if self.injected else 1.0
            features[index * 3 + 1] = 0.2
            features[index * 3 + 2] = 0.5 if self.injected else 0.0
        qos = {}
        for demand in self.topology["demands"]:
            if self.force_invalid:
                qos[demand["id"]] = DemandQoS(delivered_ratio=0.0, loss=0.0, rtt_s=0.2, valid=False)
            elif self.injected:
                qos[demand["id"]] = DemandQoS(delivered_ratio=0.0, loss=0.8, rtt_s=0.2)
            else:
                qos[demand["id"]] = DemandQoS(delivered_ratio=0.98, loss=0.001, rtt_s=0.02)
        return features, qos

    # failure ---------------------------------------------------------------
    def inject(self, link):
        self.injected = (link[0], link[1])

    def restore(self):
        self.injected = None

    @property
    def injected_link(self):
        return self.injected

    # flow rules ------------------------------------------------------------
    def port_lookup(self, switch, neighbor):
        return self.ports.get((switch, neighbor), 1)

    def path_rules(self, demand, path, priority):
        from shn.flows import path_rules

        return path_rules(demand, path, priority, self.mac_map, self.dpid_map, self.port_lookup)


class FakeModel:
    def __init__(self, actions, path="fake/model.zip") -> None:
        from pathlib import Path

        self.actions = list(actions)
        self._index = 0
        self.path = Path(path)
        self.algorithm = "dqn"
        self.observation_shape = (41,)
        self.n_actions = 9
        self.predictions = 0

    def predict(self, observation):
        action = self.actions[self._index % len(self.actions)]
        self._index += 1
        self.predictions += 1
        return action


class NullRuntimeConfig:
    session_duration_s = 3600
    topology_discovery_s = 1
    datapath_timeout_s = 1
    calibration_intervals = 1
    calibration_timeout_s = 5
    refresh_hz = 1.0
    rate_limit_max = 3
    rate_limit_window_s = 10.0
    rollback_depth = 10
    allow_random_failure = True
    poll_timeout_s = 2.0
    poll_failures_before_pause = 3
    allow_upload = False
    default_model = "results/dqn_seed0/model.zip"

    def __init__(self, log_dir):
        from pathlib import Path

        self.log_dir = Path(log_dir)
        self.log_max_bytes = 1_000_000
        self.log_backup_count = 3