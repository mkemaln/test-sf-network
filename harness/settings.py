"""Harness configuration loading and topology/model compatibility checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from shn.candidates import compute_candidates
from shn.config import ROOT


class CompatibilityError(RuntimeError):
    """Raised when the live topology or model cannot host the trained Agent."""


@dataclass(frozen=True)
class RuntimeConfig:
    session_duration_s: float
    topology_discovery_s: float
    datapath_timeout_s: float
    calibration_intervals: int
    calibration_timeout_s: float
    refresh_hz: float
    rate_limit_max: int
    rate_limit_window_s: float
    rollback_depth: int
    allow_random_failure: bool
    log_dir: Path
    log_max_bytes: int
    log_backup_count: int
    poll_timeout_s: float
    poll_failures_before_pause: int
    allow_upload: bool
    default_model: str


def load_runtime(path: str | Path | None = None) -> RuntimeConfig:
    data = yaml.safe_load((Path(path) if path else ROOT / "configs" / "runtime.yaml").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("runtime config must be a mapping")
    return RuntimeConfig(
        session_duration_s=float(data["session"]["duration_s"]),
        topology_discovery_s=float(data["session"]["topology_discovery_s"]),
        datapath_timeout_s=float(data["session"].get("datapath_timeout_s", 20.0)),
        calibration_intervals=int(data["session"]["calibration_intervals"]),
        calibration_timeout_s=float(data["session"]["calibration_timeout_s"]),
        refresh_hz=float(data["ui"]["refresh_hz"]),
        rate_limit_max=int(data["guardrails"]["rate_limit_max"]),
        rate_limit_window_s=float(data["guardrails"]["rate_limit_window_s"]),
        rollback_depth=int(data["guardrails"]["rollback_depth"]),
        allow_random_failure=bool(data["failure"]["allow_random"]),
        log_dir=ROOT / str(data["logging"]["dir"]),
        log_max_bytes=int(data["logging"]["max_bytes"]),
        log_backup_count=int(data["logging"]["backup_count"]),
        poll_timeout_s=float(data["health"]["poll_timeout_s"]),
        poll_failures_before_pause=int(data["health"]["poll_failures_before_pause"]),
        allow_upload=bool(data["model"]["allow_upload"]),
        default_model=str(data["model"]["default"]),
    )


def expected_observation_size(topology: dict, k: int) -> int:
    return len(topology["links"]) * 3 + len(topology["demands"]) * (3 + k)


def expected_action_size(topology: dict, k: int) -> int:
    return len(topology["demands"]) * k + 1


def check_topology(topology: dict, training: dict) -> list[str]:
    """Validate that the topology matches the frozen training assumptions.

    Returns a list of human-readable problems; empty means compatible.
    """

    problems: list[str] = []
    k = int(training["candidates"]["k"])
    if len(topology["switches"]) != 6:
        problems.append(f"expected 6 switches, found {len(topology['switches'])}")
    if len(topology["links"]) != 9:
        problems.append(f"expected 9 links, found {len(topology['links'])}")
    if len(topology["hosts"]) != 3:
        problems.append(f"expected 3 hosts, found {len(topology['hosts'])}")
    if len(topology["demands"]) != 2:
        problems.append(f"expected 2 traffic demands, found {len(topology['demands'])}")
    try:
        candidates = compute_candidates(topology, k)
        for demand, paths in zip(topology["demands"], candidates):
            if len(paths) < k:
                problems.append(f"demand {demand['id']} has only {len(paths)} candidates, need {k}")
    except ValueError as error:
        problems.append(f"candidate path computation failed: {error}")
    return problems


def check_model_compat(observation_shape: tuple | None, n_actions: int | None, topology: dict, training: dict) -> list[str]:
    problems: list[str] = []
    k = int(training["candidates"]["k"])
    expected_obs = expected_observation_size(topology, k)
    expected_actions = expected_action_size(topology, k)
    if observation_shape is not None and tuple(observation_shape) != (expected_obs,):
        problems.append(f"model observation shape {tuple(observation_shape)} != expected ({expected_obs},)")
    if n_actions is not None and int(n_actions) != expected_actions:
        problems.append(f"model action count {n_actions} != expected {expected_actions}")
    return problems
