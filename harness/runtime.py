"""Mininet ownership behind a small interface so the session engine is testable.

The harness process must build the emulated network itself to inject link
failures and run host-level probes. ``MininetRuntime`` wraps that; tests inject
a fake runtime exposing the same read/telemetry methods. Flow writes are issued
by the session engine through ``FlowProgrammer``, not here.
"""

from __future__ import annotations

import time

from shn.candidates import compute_candidates
from shn.env.failure_injector import FailureInjector
from shn.env.odl_adapter import ODLAdapter
from shn.env.telemetry import Telemetry
from shn.flows import lldp_rules, path_rules


class MininetRuntime:
    def __init__(self, topology: dict, training: dict, password: str) -> None:
        self.topology = topology
        self.training = training
        self.password = password
        self.network = None
        self.adapter: ODLAdapter | None = None
        self.telemetry: Telemetry | None = None
        self.injector: FailureInjector | None = None
        self.dpid_map: dict[str, str] = {}
        self.mac_map: dict[str, str] = {}
        self.link_specs: list[tuple] = []
        self.candidates: list = []
        self._odl = training["odl"]

    def build(self) -> None:
        from shn.env.mininet_topo import cleanup_network, make_network

        # A hard kill or a previous failed start leaves interfaces (e.g. h1-eth0)
        # and OVS bridges behind; the next start then fails with
        # "RTNETLINK answers: File exists". Recover before every build.
        cleanup_network()
        self.network = make_network(self.topology)
        try:
            self.network.start()
            self.dpid_map = {
                switch: f"openflow:{int(self.network.get(switch).dpid, 16)}"
                for switch in self.topology["switches"]
            }
            self.mac_map = {
                host["name"]: self.network.get(host["name"]).MAC()
                for host in self.topology["hosts"]
            }
            self.adapter = ODLAdapter(
                self._odl["base_url"],
                self._odl["username"],
                self.password,
                float(self._odl["timeout_s"]),
                int(self._odl["retries"]),
            )
            self.link_specs = []
            for link in self.topology["links"]:
                port_a, port_b = self.network.topo.port(link["a"], link["b"])
                self.link_specs.append(
                    (self.dpid_map[link["a"]], port_a, self.dpid_map[link["b"]], port_b, float(link["bw_mbps"]))
                )
            self.candidates = compute_candidates(self.topology, int(self.training["candidates"]["k"]))
            self.telemetry = Telemetry(self.network, self.topology, self.training, self.adapter, self.link_specs)
            self.telemetry.start_servers()  # raises if a server never binds on the configured port
            self.injector = FailureInjector(self.network)
            rules = lldp_rules([self.dpid_map[switch] for switch in self.topology["switches"]])
            self.adapter.install_rules(rules, [], False, 0)
        except Exception:
            self._teardown_network(cleanup=True)
            raise

    def _teardown_network(self, *, cleanup: bool) -> None:
        if self.telemetry is not None:
            try:
                self.telemetry.stop_clients()
            except Exception:  # noqa: BLE001 - best-effort teardown
                pass
        if self.injector is not None:
            try:
                self.injector.restore()
            except Exception:  # noqa: BLE001
                pass
        if self.network is not None:
            try:
                self.network.stop()
            except Exception:  # noqa: BLE001 - still clear the handle
                pass
            finally:
                self.network = None
        self.telemetry = None
        self.injector = None
        if cleanup:
            try:
                from shn.env.mininet_topo import cleanup_network

                cleanup_network()
            except Exception:  # noqa: BLE001 - teardown must not mask the real error
                pass

    def stop(self) -> None:
        self._teardown_network(cleanup=True)

    def port_lookup(self, switch: str, neighbor: str) -> int:
        return self.network.topo.port(switch, neighbor)[0]

    def path_rules(self, demand: dict, path, priority: int):
        return path_rules(demand, path, priority, self.mac_map, self.dpid_map, self.port_lookup)

    def wait_for_topology(self, timeout_s: float) -> tuple[int, int]:
        expected = {
            frozenset((self.dpid_map[link["a"]], self.dpid_map[link["b"]]))
            for link in self.topology["links"]
        }
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            discovered = expected.intersection(self.adapter.get_topology_links())
            if discovered == expected:
                return len(discovered), len(expected)
            time.sleep(2.0)
        discovered = expected.intersection(self.adapter.get_topology_links())
        return len(discovered), len(expected)

    def topology_links(self) -> set[frozenset[str]]:
        return self.adapter.get_topology_links()

    def get_port_stats(self) -> dict:
        return self.adapter.get_port_stats()

    def wait_for_datapath(self, timeout_s: float) -> tuple[int, int]:
        """Return (demands that can ping their destination, total demands)."""

        deadline = time.monotonic() + timeout_s
        total = len(self.topology["demands"])
        reachable = 0
        while time.monotonic() < deadline:
            reachable = 0
            for demand in self.topology["demands"]:
                source = self.network.get(demand["src"])
                destination_ip = self.network.get(demand["dst"]).IP()
                output = source.cmd(f"ping -c 1 -W 1 {destination_ip} 2>/dev/null")
                if " 0% packet loss" in output:
                    reachable += 1
            if reachable == total:
                return reachable, total
            time.sleep(0.5)
        return reachable, total

    def start_servers(self) -> None:
        self.telemetry.start_servers()

    def start_clients(self, duration_s: float) -> None:
        self.telemetry.start_clients(duration_s)

    def telemetry_diagnostics(self) -> dict:
        if self.telemetry is None:
            return {
                "built": self.network is not None,
                "reason": "network build did not reach telemetry initialisation",
            }
        try:
            diagnostics = self.telemetry.diagnostics()
        except Exception as error:  # noqa: BLE001 - diagnostics must never raise
            return {"built": self.network is not None, "error": str(error)}
        diagnostics["built"] = self.network is not None
        return diagnostics

    def stop_clients(self) -> None:
        self.telemetry.stop_clients()

    def set_baseline_stats(self, stats: dict) -> None:
        self.telemetry.set_baseline_stats(stats)

    def sample(self, delta_s: float):
        return self.telemetry.sample(delta_s)

    def inject(self, link: tuple[str, str]) -> None:
        self.injector.inject(link)

    def restore(self) -> None:
        self.injector.restore()

    @property
    def injected_link(self) -> tuple[str, str] | None:
        return self.injector.active if self.injector is not None else None