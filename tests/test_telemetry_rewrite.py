import pytest

from shn.env.telemetry import Telemetry
from tests.test_telemetry_startup import FakeHost, make_telemetry

PING_OK = (
    "4 packets transmitted, 4 received, 0% packet loss, time 603ms\n"
    "rtt min/avg/max/mdev = 1.0/2.0/3.0/0.5 ms"
)
PING_LOSS = "4 packets transmitted, 3 received, 25% packet loss, time 1303ms"
SERVER_LOSS = (
    "[  5]   0.00-1.00   sec   601 KBytes  4.92 Mbits/sec  1.050 ms  10/425 (2.35%)"
)
SERVER_OK = "[  5]   0.00-1.00   sec   601 KBytes  4.92 Mbits/sec  1.050 ms  0/425 (0%)"
CLIENT_NO_LOSS = (
    "[  5]   0.00-1.00   sec   596 KBytes  4.88 Mbits/sec  416"
)
CLIENT_WITH_LOSS = (
    "[  5]   0.00-1.00   sec   596 KBytes  4.88 Mbits/sec  0.012 ms  42/426 (9.86%)"
)


def test_server_loss_is_preferred_over_client_progress():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    qos = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_NO_LOSS}, {"d1": SERVER_LOSS})
    demand = qos["d1"]
    assert demand.valid is True
    assert demand.source == "server"
    assert demand.loss == pytest.approx(10 / 425)


def test_client_loss_is_used_when_server_has_no_parseable_line():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    qos = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_WITH_LOSS}, {"d1": ""})
    demand = qos["d1"]
    assert demand.valid is True
    assert demand.source == "client"
    assert demand.loss == pytest.approx(42 / 426)


def test_ping_fallback_when_iperf_output_is_missing():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    qos = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_NO_LOSS}, {"d1": ""})
    demand = qos["d1"]
    assert demand.valid is True
    assert demand.source == "ping"
    assert demand.delivered_ratio == pytest.approx(1.0)


def test_invalid_when_no_iperf_and_no_ping():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    qos = telemetry._demand_qos({"d1": ""}, {"d1": ""}, {"d1": ""})
    demand = qos["d1"]
    assert demand.valid is False
    assert demand.delivered_ratio == 0.0
    assert demand.source == "none"


def test_ping_loss_drives_fallback_delivery_ratio():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    qos = telemetry._demand_qos({"d1": PING_LOSS}, {"d1": CLIENT_NO_LOSS}, {"d1": ""})
    demand = qos["d1"]
    assert demand.source == "ping"
    assert demand.loss == pytest.approx(0.25)
    assert demand.delivered_ratio == pytest.approx(0.75)


def test_stale_server_line_is_not_reused_after_failure():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    first = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_NO_LOSS}, {"d1": SERVER_OK})
    assert first["d1"].source == "server"
    # The same line reappears because the receiver stopped emitting: stale, so
    # fall back to the (still fresh) ping series instead of claiming health.
    second = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_NO_LOSS}, {"d1": SERVER_OK})
    assert second["d1"].source == "ping"
    newer = "[  5]   1.00-2.00   sec   601 KBytes  4.92 Mbits/sec  1.050 ms  0/425 (0%)"
    third = telemetry._demand_qos({"d1": PING_OK}, {"d1": CLIENT_NO_LOSS}, {"d1": newer})
    assert third["d1"].source == "server"


def test_client_interval_detection_does_not_require_loss_column():
    assert Telemetry._parse_client_interval(CLIENT_NO_LOSS) is True
    assert Telemetry._parse_client_interval(SERVER_LOSS) is True
    assert Telemetry._parse_client_interval("iperf3: error - unable to connect") is False


def test_server_offsets_isolate_previous_tests():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    telemetry = make_telemetry(None, h1, h2)
    h2.log_size = 512
    telemetry._capture_server_offsets()
    assert telemetry.server_offsets["h2"] == 512
    telemetry._read_server_output("h2")
    assert any("tail -c +513" in call for call in h2.calls)


def test_client_readiness_accepts_interval_without_loss():
    h1 = FakeHost("h1", "10.0.0.1")
    h2 = FakeHost("h2", "10.0.0.2", listening=True)
    h1.always_reports = True
    h1.log = CLIENT_NO_LOSS
    telemetry = make_telemetry(None, h1, h2)
    telemetry.start_clients(60)
    assert h1.launches == 1