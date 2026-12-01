import json

from harness.audit import AuditLog, RotatingJSONLWriter
from harness.rollback import RollbackEntry, RollbackStack
from shn.candidates import CandidatePath


def test_audit_append_and_filter(tmp_path):
    writer = RotatingJSONLWriter(tmp_path / "audit.jsonl", max_bytes=10_000, backup_count=3)
    log = AuditLog(writer, "s-test")
    log.log("DECISION", mode="autonomous", guardrail="ALLOWED", execution="EXECUTED")
    log.log("DECISION", mode="autonomous", guardrail="BLOCKED_RATE_LIMIT", execution="SKIPPED_NOOP")
    log.log("FAILURE_INJECTED", mode="autonomous", scenario={"link": ["s1", "s2"]})

    decisions = log.filter(event="DECISION")
    assert len(decisions) == 2
    assert log.filter(guardrail="BLOCKED_RATE_LIMIT")[0]["execution"] == "SKIPPED_NOOP"
    assert log.filter(event="FAILURE_INJECTED")[0]["scenario"]["link"] == ["s1", "s2"]


def test_audit_rotates_and_reads_backups(tmp_path):
    writer = RotatingJSONLWriter(tmp_path / "audit.jsonl", max_bytes=500, backup_count=30)
    log = AuditLog(writer, "s-test")
    for index in range(40):
        log.log("DECISION", mode="autonomous", index=index, payload="x" * 50)
    assert (tmp_path / "audit.jsonl.1").exists()
    records = writer.read_all()
    assert len(records) == 40
    assert records[-1]["index"] == 39


def test_audit_export_csv_and_json(tmp_path):
    writer = RotatingJSONLWriter(tmp_path / "audit.jsonl", max_bytes=10_000, backup_count=2)
    log = AuditLog(writer, "s-test")
    log.log("DECISION", mode="autonomous", guardrail="ALLOWED", execution="EXECUTED", action={"demand": "d1", "path": 2})
    csv_text = log.export("csv", writer.read_all())
    assert "ALLOWED" in csv_text and "d1" in csv_text
    parsed = json.loads(log.export("json", writer.read_all()))
    assert parsed[0]["action"]["demand"] == "d1"


def test_rollback_is_lifo_and_bounded():
    stack = RollbackStack(depth=2)
    p0 = CandidatePath("d1", 0, ("s1",), (), 0, 1.0)
    p1 = CandidatePath("d1", 1, ("s1", "s2"), (("s1", "s2"),), 1, 2.0)
    for index in range(3):
        stack.push(RollbackEntry(0, "d1", p0, p1, float(index)))
    assert len(stack) == 2
    assert stack.peek().executed_at == 2.0
    assert stack.pop().executed_at == 2.0
    assert stack.pop().executed_at == 1.0
    assert stack.pop() is None