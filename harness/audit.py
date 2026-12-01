"""Rotating JSONL audit log (FR-10). File-based only; no DBMS."""

from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path


class RotatingJSONLWriter:
    def __init__(self, path: Path, max_bytes: int, backup_count: int) -> None:
        self.path = Path(path)
        self.max_bytes = max(1024, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _rotate(self) -> None:
        if not self.path.exists() or self.path.stat().st_size < self.max_bytes:
            return
        oldest = self.path.with_name(f"{self.path.name}.{self.backup_count}")
        if oldest.exists():
            oldest.unlink()
        for index in range(self.backup_count - 1, 0, -1):
            source = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                source.replace(self.path.with_name(f"{self.path.name}.{index + 1}"))
        self.path.replace(self.path.with_name(f"{self.path.name}.1"))

    def write(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":"), default=str)
        with self._lock:
            self._rotate()
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def read_all(self) -> list[dict]:
        records: list[dict] = []
        with self._lock:
            files = [self.path.with_name(f"{self.path.name}.{index}") for index in range(self.backup_count, 0, -1)]
            files.append(self.path)
            for file in files:
                if not file.exists():
                    continue
                for line in file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records


class AuditLog:
    """Thin facade that stamps an envelope on every record."""

    def __init__(self, writer: RotatingJSONLWriter, session_id: str) -> None:
        self.writer = writer
        self.session_id = session_id

    def log(self, event: str, *, mode: str | None = None, **fields) -> dict:
        record = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "event": event,
        }
        if mode is not None:
            record["mode"] = mode
        record.update(fields)
        self.writer.write(record)
        return record

    def filter(
        self,
        *,
        event: str | None = None,
        guardrail: str | None = None,
        execution: str | None = None,
        demand: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = 500,
    ) -> list[dict]:
        records = self.writer.read_all()
        result = []
        for record in records:
            if event and record.get("event") != event:
                continue
            if guardrail and record.get("guardrail") != guardrail:
                continue
            if execution and record.get("execution") != execution:
                continue
            if demand and (record.get("action") or {}).get("demand") != demand:
                continue
            ts = record.get("ts", "")
            if since and ts < since:
                continue
            if until and ts > until:
                continue
            result.append(record)
        if limit is not None:
            result = result[-limit:]
        return result

    def export(self, fmt: str, records: list[dict]) -> str:
        fmt = fmt.lower()
        if fmt == "json":
            return json.dumps(records, indent=2)
        if fmt == "csv":
            return _to_csv(records)
        raise ValueError(f"unsupported export format: {fmt}")


_CSV_COLUMNS = ["ts", "session_id", "event", "mode", "guardrail", "execution", "latency_ms", "reward"]


def _to_csv(records: list[dict]) -> str:
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(_CSV_COLUMNS)
    for record in records:
        action = record.get("action") or {}
        row = [
            record.get("ts", ""),
            record.get("session_id", ""),
            record.get("event", ""),
            record.get("mode", ""),
            record.get("guardrail", ""),
            record.get("execution", ""),
            record.get("latency_ms", ""),
            record.get("reward", ""),
        ]
        if action:
            row[2] = f"{row[2]} ({action.get('demand')}->{action.get('path')})"
        writer.writerow(row)
    return buffer.getvalue()