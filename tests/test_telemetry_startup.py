import pytest

from shn.env.telemetry import Telemetry


class FakeHost:
    def __init__(self, name, ip, listening=False):
        self.name = name
        self._ip = ip
        self.listening = listening
        self.calls = []
        self.log = ""
        self.launches = 0
        self.client_always_refuses = False

    def IP(self):
        return self._ip

    def cmd(self, command):
        self.calls.append(command)
        if "iperf3 -s -p" in command:
            self.listening = True
            return ""
        if "ss -ltn" in command:
            return f"LISTEN 0 128 0.0.0.0:5201 0.0.0.0:*" if self.listening else ""
        if "tail -n 20" in command:
            if self.client_always_refuses:
                return "iperf3: error - unable to connect to server: Connection refused"
            return self.log if self.launches >= 2 else "iperf3: error - unable to connect to server: Connection refused"
        if "iperf3 -c" in command and "echo $!" in command:
            self.launches += 1
            return ""
        return ""


class FakeNetwork:
    def __init__(self, hosts):
        self.hosts = hosts


def make_telemetry(tmp_path, h1, h2, **overrides):
    config = {
        "server_port": 5201,
        "server_ready_timeout_s": 0.5,
        "client_start_timeout_s": 0.3,
        "client_connect_retries": 1,
        "client_connect_backoff_s": 0.0,
        **overrides,
    }
    topology = {"demands": [{"id": "d1", "src": "h1", "dst": "h2", "rate_mbps": 5}]}
    return Telemetry(
        FakeNetwork([h1, h2]),
        topology,
        {"telemetry": {**config, "iperf_interval_s": 1.0}},
        adapter=None,
        link_specs=[],
    )


class NeverListeningHost(FakeHost):
    def cmd(self, command):
        if "iperf3 -s -p" in command:
            self.calls.append(command)
            return ""
        return super().cmd(command)


def test_start_servers_requires_listening_port():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = NeverListeningHost("h2", "10.0.0.2", listening=False)
    telemetry = make_telemetry(None, h1, h2, server_ready_timeout_s=0.1)
    with pytest.raises(RuntimeError, match="did not start listening"):
        telemetry.start_servers()


def test_start_servers_reuses_existing_listener_without_pkill():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2, server_ready_timeout_s=0.1)
    telemetry.start_servers()
    assert not any("pkill" in call for call in h2.calls)
    assert not any("iperf3 -s -p" in call for call in h2.calls)


def test_start_servers_starts_and_verifies_when_not_listening():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=False)
    telemetry = make_telemetry(None, h1, h2, server_ready_timeout_s=0.5)
    telemetry.start_servers()
    assert any("iperf3 -s -p 5201" in call for call in h2.calls)
    assert any("ss -ltn" in call for call in h2.calls)
    assert not any("pkill" in call for call in h2.calls)


def test_client_retries_once_after_connection_refused():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    h1.log = "[  5]   0.00-1.00   sec   596 KBytes  4.88 Mbits/sec   0.012 ms  0/416 (0%)"
    telemetry = make_telemetry(None, h1, h2)
    telemetry.start_clients(60)
    assert h1.launches == 2


def test_client_failure_raises_with_last_output():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    h1.client_always_refuses = True
    telemetry = make_telemetry(None, h1, h2)
    with pytest.raises(RuntimeError, match="could not connect"):
        telemetry.start_clients(60)
    assert h1.launches == 2


def test_client_command_uses_shared_server_port():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2, server_port=5301)
    command = telemetry._client_command({"id": "d1", "src": "h1", "dst": "h2", "rate_mbps": 5}, 60, 1.0)
    assert "-p 5301" in command


def test_diagnostics_lists_server_and_client_state():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=False)
    telemetry = make_telemetry(None, h1, h2)
    diagnostic = telemetry.diagnostics()
    assert diagnostic["servers"]["h2"]["listening"] is False
    assert diagnostic["clients"]["d1"]["dst"] == "h2"
    assert diagnostic["server_port"] == 5201