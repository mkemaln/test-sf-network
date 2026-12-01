import re
import subprocess
import time

import numpy as np

from shn.metrics import DemandQoS


class Telemetry:
    def __init__(self, network, topology: dict, training: dict, adapter, link_specs: list[tuple]) -> None:
        self.network = network
        self.demands = topology["demands"]
        self.training = training
        self.adapter = adapter
        self.link_specs = link_specs
        self.hosts = {host.name: host for host in network.hosts}
        self.previous_stats: dict | None = None

        telemetry_config = training.get("telemetry", {})
        self.server_port = int(telemetry_config.get("server_port", 5201))
        self.server_ready_timeout_s = float(telemetry_config.get("server_ready_timeout_s", 10.0))
        self.client_start_timeout_s = float(telemetry_config.get("client_start_timeout_s", 4.0))
        self.client_connect_retries = int(telemetry_config.get("client_connect_retries", 1))
        self.client_connect_backoff_s = float(telemetry_config.get("client_connect_backoff_s", 1.0))
        self.force_flush = bool(telemetry_config.get("force_flush", True))
        self.qos_fallback = str(telemetry_config.get("qos_fallback", "ping")).lower()
        self.server_offsets: dict[str, int] = {}
        self.last_iperf_end: dict[str, float] = {}

    @property
    def _flush_flag(self) -> str:
        # iperf3 block-buffers stdout when redirected to a file; --forceflush
        # emits each interval line immediately so readiness checks and sampling
        # see data without waiting for process exit.
        return " --forceflush" if self.force_flush else ""

    @staticmethod
    def _server_log_path(host: str) -> str:
        return f"/tmp/shn_iperf_server_{host}.log"

    @staticmethod
    def _server_pid_path(host: str) -> str:
        return f"/tmp/shn_iperf_server_{host}.pid"

    @staticmethod
    def _client_log_path(demand_id: str) -> str:
        return f"/tmp/shn_{demand_id}.log"

    @staticmethod
    def _client_pid_path(demand_id: str) -> str:
        return f"/tmp/shn_{demand_id}.pid"

    def _server_is_listening(self, destination: str) -> bool:
        """True when the iperf3 server is bound on ``server_port`` in the host namespace."""

        host = self.hosts[destination]
        listening = host.cmd(f"ss -ltn 2>/dev/null | grep -E ':{self.server_port}([^0-9]|$)' || true")
        if listening.strip():
            return True
        # Fallback for hosts without ``ss``: iperf3 prints this only after binding.
        log = host.cmd(f"cat {self._server_log_path(destination)} 2>/dev/null")
        return f"Server listening on {self.server_port}" in log

    def _wait_for_server(self, destination: str) -> None:
        deadline = time.monotonic() + self.server_ready_timeout_s
        while time.monotonic() < deadline:
            if self._server_is_listening(destination):
                return
            time.sleep(0.25)
        host = self.hosts[destination]
        log_tail = host.cmd(f"tail -n 20 {self._server_log_path(destination)} 2>/dev/null").strip()
        raise RuntimeError(
            f"iperf3 server on {destination} ({self.server_port}) did not start listening "
            f"within {self.server_ready_timeout_s:.0f}s; log: {log_tail or '(empty)'}"
        )

    def start_servers(self) -> None:
        for destination in sorted({demand["dst"] for demand in self.demands}):
            host = self.hosts[destination]
            log_path = self._server_log_path(destination)
            pid_path = self._server_pid_path(destination)
            if self._server_is_listening(destination):
                # Reuse an existing listener on the shared port instead of
                # restarting (this also lets a manually started server survive).
                # Never use ``pkill -x iperf3`` here: it is unsafe in Mininet
                # because it can signal iperf3 processes outside this host's
                # namespace. Kill only the PID we recorded ourselves.
                continue
            host.cmd(f"kill $(cat {pid_path} 2>/dev/null) 2>/dev/null; rm -f {pid_path}; true")
            host.cmd(f"rm -f {log_path}")
            host.cmd(
                f"nohup iperf3 -s -p {self.server_port}{self._flush_flag} "
                f"> {log_path} 2>&1 & echo $! > {pid_path}"
            )
            self._wait_for_server(destination)

    def _client_command(self, demand: dict, duration_s: float, interval: float) -> str:
        destination_ip = self.hosts[demand["dst"]].IP()
        return (
            f"iperf3 -c {destination_ip} -u -b {demand['rate_mbps']}M -p {self.server_port}"
            f"{self._flush_flag} -t {int(duration_s)} -i {interval}"
        )

    def _client_connected(self, demand: dict, source) -> bool:
        """True when the source has an established TCP control connection to the server."""

        destination_ip = self.hosts[demand["dst"]].IP()
        output = source.cmd(
            f"ss -tn 2>/dev/null | grep -F '{destination_ip}:{self.server_port}' "
            f"| grep -E 'ESTAB' || true"
        )
        return bool(output.strip())

    def _read_server_output(self, destination: str) -> str:
        """Read server-side output produced since clients started.

        Server logs append across tests, so only bytes after the captured offset
        belong to the current run.
        """

        log_path = self._server_log_path(destination)
        offset = self.server_offsets.get(destination, 0)
        host = self.hosts[destination]
        if offset > 0:
            return host.cmd(f"tail -c +{offset + 1} {log_path} 2>/dev/null | tail -n 20")
        return host.cmd(f"tail -n 20 {log_path} 2>/dev/null")

    def _capture_server_offsets(self) -> None:
        self.server_offsets = {}
        for destination in {demand["dst"] for demand in self.demands}:
            host = self.hosts[destination]
            size = host.cmd(f"wc -c < {self._server_log_path(destination)} 2>/dev/null").strip()
            self.server_offsets[destination] = int(size) if size.isdigit() else 0

    def _wait_for_client_report(self, demand: dict, source, timeout_s: float) -> tuple[bool, str]:
        """Wait until the client emits an interval line, or report a connection error."""

        deadline = time.monotonic() + timeout_s
        output = ""
        while time.monotonic() < deadline:
            output = source.cmd(f"tail -n 20 {self._client_log_path(demand['id'])} 2>/dev/null")
            if Telemetry._parse_client_interval(output):
                return True, output
            if Telemetry._parse_iperf_interval(output) is not None:
                return True, output
            # Buffered output can lag even on a healthy connection: an
            # established TCP control channel means the client is connected.
            if self._client_connected(demand, source):
                return True, output
            lowered = output.lower()
            if "unable to connect" in lowered or "connection refused" in lowered:
                return False, output
            if "error -" in lowered:
                return False, output
            time.sleep(0.25)
        return False, output

    def _kill_client(self, demand: dict) -> None:
        source = self.hosts[demand["src"]]
        pid_path = self._client_pid_path(demand["id"])
        source.cmd(f"kill $(cat {pid_path} 2>/dev/null) 2>/dev/null; rm -f {pid_path}; true")

    def _launch_client(self, demand: dict, duration_s: float, interval: float) -> None:
        source = self.hosts[demand["src"]]
        log_path = self._client_log_path(demand["id"])
        command = self._client_command(demand, duration_s, interval)
        attempts = 1 + max(0, self.client_connect_retries)
        last_output = ""
        for attempt in range(attempts):
            self._kill_client(demand)
            source.cmd(f"rm -f {log_path}")
            source.cmd(f"{command} > {log_path} 2>&1 & echo $! > {self._client_pid_path(demand['id'])}")
            started, last_output = self._wait_for_client_report(demand, source, self.client_start_timeout_s)
            if started:
                return
            if attempt + 1 < attempts:
                time.sleep(self.client_connect_backoff_s)
        # Never leave an orphaned client behind on a failed start.
        self._kill_client(demand)
        raise RuntimeError(
            f"iperf3 client {demand['id']} ({demand['src']}->{demand['dst']}) could not connect "
            f"after {attempts} attempt(s): {last_output.strip() or '(no output)'}"
        )

    def start_clients(self, duration_s: float) -> None:
        self.stop_clients()
        self._capture_server_offsets()
        self.last_iperf_end = {}
        interval = float(self.training["telemetry"].get("iperf_interval_s", 1.0))
        failures: list[str] = []
        for demand in self.demands:
            try:
                self._launch_client(demand, duration_s, interval)
            except RuntimeError as error:
                failures.append(str(error))
        if failures:
            raise RuntimeError("; ".join(failures))

    def stop_clients(self) -> None:
        for demand in self.demands:
            self._kill_client(demand)

    def diagnostics(self) -> dict:
        """Snapshot of server/client health, used when calibration fails."""

        result: dict = {"server_port": self.server_port, "servers": {}, "clients": {}, "processes": ""}
        for destination in sorted({demand["dst"] for demand in self.demands}):
            host = self.hosts[destination]
            result["servers"][destination] = {
                "listening": self._server_is_listening(destination),
                "pid": host.cmd(f"cat {self._server_pid_path(destination)} 2>/dev/null").strip(),
                "log_offset": self.server_offsets.get(destination, 0),
                "log_tail": host.cmd(f"tail -n 20 {self._server_log_path(destination)} 2>/dev/null").strip(),
            }
        for demand in self.demands:
            source = self.hosts[demand["src"]]
            result["clients"][demand["id"]] = {
                "src": demand["src"],
                "dst": demand["dst"],
                "pid": source.cmd(f"cat {self._client_pid_path(demand['id'])} 2>/dev/null").strip(),
                "log_tail": source.cmd(f"tail -n 20 {self._client_log_path(demand['id'])} 2>/dev/null").strip(),
            }
        probe_host = self.hosts[self.demands[0]["src"]]
        result["processes"] = probe_host.cmd("pgrep -af iperf3 2>/dev/null | head -20").strip()
        return result

    def set_baseline_stats(self, stats: dict) -> None:
        self.previous_stats = stats

    def sample(self, duration_s: float) -> tuple[np.ndarray, dict[str, DemandQoS]]:
        before = self.previous_stats or self.adapter.get_port_stats()
        started = time.monotonic()
        telemetry_config = self.training["telemetry"]
        ping_processes = []
        for demand in self.demands:
            source = self.hosts[demand["src"]]
            destination_ip = self.hosts[demand["dst"]].IP()
            ping = f"ping -c {int(telemetry_config['ping_count'])} -i {telemetry_config['ping_interval']} -W 1 {destination_ip}"
            ping_processes.append((demand, source.popen(ping, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)))

        ping_outputs: dict[str, str] = {}
        deadline = time.monotonic() + duration_s + float(telemetry_config.get("probe_grace_s", 5))
        for demand, process in ping_processes:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            ping_outputs[demand["id"]] = process.stdout.read().decode("utf-8", "replace") if process.stdout else ""

        client_outputs: dict[str, str] = {}
        server_outputs: dict[str, str] = {}
        for demand in self.demands:
            source = self.hosts[demand["src"]]
            client_outputs[demand["id"]] = source.cmd(
                f"tail -n 20 {self._client_log_path(demand['id'])} 2>/dev/null"
            )
            server_outputs[demand["id"]] = self._read_server_output(demand["dst"])

        after = self.adapter.get_port_stats()
        elapsed = max(time.monotonic() - started, duration_s)
        topology_links = self.adapter.get_topology_links()
        self.previous_stats = after
        return self._link_features(before, after, topology_links, elapsed), self._demand_qos(
            ping_outputs, client_outputs, server_outputs
        )

    def _link_features(self, before: dict, after: dict, topology_links: set, elapsed: float) -> np.ndarray:
        features = np.zeros(3 * len(self.link_specs), dtype=np.float32)
        for index, (node_a, port_a, node_b, port_b, bandwidth) in enumerate(self.link_specs):
            up = float(frozenset((node_a, node_b)) in topology_links)
            previous_a = before.get((node_a, port_a), {})
            previous_b = before.get((node_b, port_b), {})
            current_a = after.get((node_a, port_a), {})
            current_b = after.get((node_b, port_b), {})
            byte_delta = max(0, current_a.get("bytes", 0) - previous_a.get("bytes", 0)) + max(0, current_b.get("bytes", 0) - previous_b.get("bytes", 0))
            packet_delta = max(0, current_a.get("packets", 0) - previous_a.get("packets", 0)) + max(0, current_b.get("packets", 0) - previous_b.get("packets", 0))
            drop_delta = max(0, current_a.get("drops", 0) - previous_a.get("drops", 0)) + max(0, current_b.get("drops", 0) - previous_b.get("drops", 0))
            utilization = min(1.0, (byte_delta / 2) * 8 / max(1.0, elapsed * bandwidth * 1_000_000))
            loss = min(1.0, drop_delta / packet_delta) if packet_delta else 0.0
            features[index * 3:index * 3 + 3] = (up, utilization, loss)
        return features

    def _demand_qos(
        self,
        ping_outputs: dict[str, str],
        client_outputs: dict[str, str],
        server_outputs: dict[str, str],
    ) -> dict[str, DemandQoS]:
        """Build Demand QoS from the receiver side where possible.

        iperf3 prints UDP loss/jitter on the **server** (receiver); the client
        (sender) only prints transfer/bitrate. Parsing the client log therefore
        never yields a loss figure on most versions, so prefer the server
        output, then the client (for versions that do print loss), then an
        explicit ping fallback.
        """

        result = {}
        cap = float(self.training["telemetry"]["rtt_cap_s"])
        for demand in self.demands:
            ping_loss, rtt_s, ping_valid = self._parse_ping_ex(ping_outputs.get(demand["id"], ""), cap)
            server = self._fresh_interval(
                f"server:{demand['id']}", server_outputs.get(demand["id"], "")
            )
            client = self._fresh_interval(
                f"client:{demand['id']}", client_outputs.get(demand["id"], "")
            )
            iperf = server or client
            if iperf is not None:
                delivered_ratio, loss = iperf
                source = "server" if server is not None else "client"
                result[demand["id"]] = DemandQoS(
                    delivered_ratio=delivered_ratio,
                    loss=max(loss, ping_loss),
                    rtt_s=rtt_s,
                    valid=True,
                    source=source,
                )
            elif self.qos_fallback == "ping" and ping_valid:
                # Last resort for demo robustness: ping still observes loss and
                # RTT, so treat delivered ratio as 1 - ping loss.
                result[demand["id"]] = DemandQoS(
                    delivered_ratio=max(0.0, 1.0 - ping_loss),
                    loss=ping_loss,
                    rtt_s=rtt_s,
                    valid=True,
                    source="ping",
                )
            else:
                result[demand["id"]] = DemandQoS(
                    delivered_ratio=0.0, loss=0.0, rtt_s=rtt_s, valid=False, source="none"
                )
        return result

    @staticmethod
    def _parse_ping_ex(output: str, cap: float) -> tuple[float, float, bool]:
        loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", output)
        rtt_match = re.search(r"= [\d.]+/([\d.]+)/", output)
        valid = loss_match is not None
        loss = float(loss_match.group(1)) / 100 if loss_match else 1.0
        rtt = float(rtt_match.group(1)) / 1000 if rtt_match else cap
        return min(1.0, loss), min(cap, rtt), valid

    @staticmethod
    def _parse_ping(output: str, cap: float) -> tuple[float, float]:
        loss, rtt, _valid = Telemetry._parse_ping_ex(output, cap)
        return loss, rtt

    @staticmethod
    def _parse_iperf_interval_ex(output: str) -> tuple[float, float, float] | None:
        """Return ``(delivered_ratio, loss, interval_end_s)`` from an output segment."""

        matches = re.findall(
            r"\[\s*\d+\]\s+[\d.]+-([\d.]+)\s+sec[^\n]*?(\d+)\s*/\s*(\d+)\s+\(\s*([\d.]+)\s*%\)",
            output,
        )
        if not matches:
            return None
        end_s, lost, total, _percent = matches[-1]
        total_int = int(total)
        if total_int == 0:
            return None
        loss = int(lost) / total_int
        return max(0.0, 1.0 - loss), min(1.0, loss), float(end_s)

    @staticmethod
    def _parse_iperf_interval(output: str) -> tuple[float, float] | None:
        """Parse ``lost/total (%)`` from UDP receiver (or sender) output."""

        parsed = Telemetry._parse_iperf_interval_ex(output)
        if parsed is None:
            return None
        delivered, loss, _end = parsed
        return delivered, loss

    def _fresh_interval(self, key: str, output: str) -> tuple[float, float] | None:
        """Parse an interval only if it is newer than the last one seen for ``key``.

        When a link fails the receiver stops emitting new intervals; without this
        guard the last pre-failure "0% loss" line would keep masquerading as
        healthy telemetry.
        """

        parsed = self._parse_iperf_interval_ex(output)
        if parsed is None:
            return None
        delivered, loss, end_s = parsed
        last = self.last_iperf_end.get(key)
        if last is not None and end_s <= last:
            return None
        self.last_iperf_end[key] = end_s
        return delivered, loss

    @staticmethod
    def _parse_client_interval(output: str) -> bool:
        """True if the output contains an iperf3 interval line (loss column optional)."""

        return re.search(
            r"\[\s*\d+\]\s+[\d.]+-[\d.]+\s+sec\s+[\d.]+\s+[KMG]?Bytes\s+[\d.]+\s+[KMG]?bits/sec",
            output,
        ) is not None
