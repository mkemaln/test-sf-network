"""Session engine: state machine, decision loop, modes, and safety actions.

This module deliberately depends only on the pure/read seams (candidates,
metrics, observation, guardrails, programmer) so it can be exercised with a fake
runtime in tests. Mininet/SB3 enter through the injected ``runtime`` and
``model_provider``.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime

import numpy as np

from harness.audit import AuditLog
from harness.guardrails import BLOCKED_KILL_SWITCH, BLOCKED_UNSAFE_STATE, Guardrails
from harness.programmer import FlowProgrammer, WriteBlocked
from harness.rollback import RollbackEntry, RollbackStack
from shn.candidates import CandidatePath, compute_candidates, decode_action
from shn.env.odl_adapter import ODLUnsafeStateError
from shn.metrics import (
    AvailabilityTracker,
    DemandQoS,
    RecoveryConfig,
    RecoveryTracker,
    compute_reward,
    meets_acceptable,
)
from shn.observation import build_observation

IDLE = "IDLE"
CALIBRATING = "CALIBRATING"
READY = "READY"
RUNNING = "RUNNING"
AWAITING_APPROVAL = "AWAITING_APPROVAL"
PAUSED = "PAUSED"
UNSAFE = "UNSAFE"
ERROR = "ERROR"

SHADOW = "shadow"
COPILOT = "copilot"
AUTONOMOUS = "autonomous"
MODES = {SHADOW, COPILOT, AUTONOMOUS}

EXECUTED = "EXECUTED"
SKIPPED_NOOP = "SKIPPED_NOOP"
SKIPPED_SHADOW = "SKIPPED_SHADOW"
REJECTED_BY_ADMIN = "REJECTED_BY_ADMIN"
FAILED = "FAILED"
ROLLED_BACK = "ROLLED_BACK"
PENDING = "PENDING"
UNSAFE_STATE = "UNSAFE_STATE"

LINK_COLOR_HEALTHY = "green"
LINK_COLOR_DEGRADED = "yellow"
LINK_COLOR_DOWN = "red"


class SessionError(RuntimeError):
    pass


@dataclass
class Proposal:
    action: int
    demand_index: int
    demand_id: str
    path_index: int
    observation_summary: dict
    requested_at: float


class SessionEngine:
    def __init__(
        self,
        topology: dict,
        training: dict,
        runtime_config,
        runtime,
        audit: AuditLog,
        *,
        model_provider,
        model_provenance: dict | None = None,
        guardrails: Guardrails | None = None,
        programmer: FlowProgrammer | None = None,
        clock=time.monotonic,
    ) -> None:
        self.topology = topology
        self.training = training
        self.runtime_config = runtime_config
        self.runtime = runtime
        self.audit = audit
        self.model_provider = model_provider
        self.model_provenance = model_provenance or {}
        self.guardrails = guardrails or Guardrails(
            rate_limit_max=runtime_config.rate_limit_max,
            rate_limit_window_s=runtime_config.rate_limit_window_s,
            clock=clock,
        )
        self.programmer = programmer or FlowProgrammer(lambda: runtime.adapter, self.guardrails)
        self.rollback = RollbackStack(runtime_config.rollback_depth)
        self.clock = clock

        self.k = int(training["candidates"]["k"])
        self.delta_s = float(training["episode"]["decision_interval_s"])
        self.demands = topology["demands"]
        self.candidates: list[list[CandidatePath]] = compute_candidates(topology, self.k)
        self.recovery_config = RecoveryConfig(
            loss_threshold=float(training["recovery"]["loss_threshold"]),
            rtt_factor=float(training["recovery"]["rtt_factor"]),
            sustain_intervals=int(training["recovery"]["sustain_intervals"]),
        )
        self.rng = random.Random(0)

        self.state = IDLE
        self.mode = SHADOW
        self.session_id = audit.session_id
        self._reset_count = 0
        self.session_started_at: float | None = None

        self.active_paths: list[CandidatePath] = []
        self.rtt_refs: dict[str, float] = {}
        self.rtt_samples: dict[str, list[float]] = {}
        self.last_qos: dict[str, DemandQoS] = {}
        self.last_link_features = np.zeros(3 * len(topology["links"]), dtype=np.float32)
        self.last_decision: dict | None = None
        self.recent_records: deque[dict] = deque(maxlen=100)

        self.recovery_tracker = RecoveryTracker([], self.recovery_config)
        self.availability_tracker = AvailabilityTracker()

        self.failure_injected = False
        self.failure_link: tuple[str, str] | None = None
        self.failure_time_s: float | None = None
        self.failure_disrupts = False
        self.failure_restored = False
        self.recovery_time_s: float | None = None
        self._scheduled_failure: tuple[tuple[str, str], float] | None = None
        self._pending_commands: deque[tuple[str, tuple[str, str] | None]] = deque()

        self.last_poll_ok = False
        self.last_poll_at: float | None = None
        self.consecutive_poll_failures = 0
        self.consecutive_overruns = 0
        self.health_alerts: deque[str] = deque(maxlen=20)

        self.proposal: Proposal | None = None
        self._approval_decision: str | None = None
        self._condition = threading.Condition()
        self._state_lock = threading.RLock()
        self._action_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_running = False

    # ------------------------------------------------------------------ state

    def _set_state(self, state: str) -> None:
        with self._state_lock:
            self.state = state

    def _log(self, event: str, **fields) -> dict:
        mode = fields.pop("mode", self.mode)
        record = self.audit.log(event, mode=mode, **fields)
        self.recent_records.append(record)
        return record

    # ---------------------------------------------------------- session start

    def start_session(self) -> None:
        if self.state not in {IDLE, ERROR}:
            raise SessionError(f"cannot start a session from state {self.state}")
        if self.state == ERROR:
            try:
                self.runtime.stop()
            except Exception:  # noqa: BLE001 - best-effort cleanup of a partial build
                pass
        self._set_state(CALIBRATING)
        try:
            self.runtime.build()
            discovered, expected = self.runtime.wait_for_topology(self.runtime_config.topology_discovery_s)
            if discovered != expected:
                raise SessionError(f"OpenDaylight discovered {discovered}/{expected} expected links")
            self._reset_flows()
            self._set_initial_paths()
            reachable, total = self.runtime.wait_for_datapath(self.runtime_config.datapath_timeout_s)
            if reachable != total:
                raise SessionError(
                    f"datapath not ready: {reachable}/{total} Traffic Demands reachable via ping before telemetry start"
                )
            self.runtime.start_clients(self.runtime_config.session_duration_s + 5.0)
            self.runtime.set_baseline_stats(self.runtime.get_port_stats())
            self._calibrate()
        except Exception as error:  # noqa: BLE001 - surfaced to the operator
            self._set_state(ERROR)
            self._log("SESSION_START_FAILED", detail=str(error), diagnostics=self._diagnostics())
            try:
                self.runtime.stop()  # no orphan clients/servers/links after a failed start
            except Exception:  # noqa: BLE001 - teardown must not mask the real error
                pass
            raise

        self._initialize_session_state()
        self._set_state(READY)
        self._log(
            "SESSION_STARTED",
            session_duration_s=self.runtime_config.session_duration_s,
            rtt_refs=self.rtt_refs,
            topology=self.topology["switches"],
        )

    def reset_session(self) -> None:
        if self.state in {IDLE, ERROR}:
            raise SessionError("no live session to reset")
        self._stop_thread()
        self._reset_count += 1
        self.session_id = f"{self.audit.session_id}-r{self._reset_count}"
        self.audit.session_id = self.session_id
        self._set_state(CALIBRATING)
        try:
            self.guardrails.set_unsafe(False)
            self.guardrails.set_enabled(False)
            self.runtime.restore()
            self.runtime.stop_clients()
            self.runtime.start_servers()
            self._reset_flows()
            self._set_initial_paths()
            reachable, total = self.runtime.wait_for_datapath(self.runtime_config.datapath_timeout_s)
            if reachable != total:
                raise SessionError(
                    f"datapath not ready: {reachable}/{total} Traffic Demands reachable via ping before telemetry start"
                )
            self.runtime.start_clients(self.runtime_config.session_duration_s + 5.0)
            self.runtime.set_baseline_stats(self.runtime.get_port_stats())
            self._calibrate()
        except Exception as error:  # noqa: BLE001
            self._set_state(ERROR)
            self._log("SESSION_RESET_FAILED", detail=str(error), diagnostics=self._diagnostics())
            try:
                self.runtime.stop()
            except Exception:  # noqa: BLE001
                pass
            raise
        self._initialize_session_state()
        self.rollback.clear()
        self._set_state(READY)
        self._log("SESSION_RESET", detail="links restored, flows reset, telemetry re-calibrated")

    def _set_initial_paths(self) -> None:
        self.active_paths = [
            self.candidates[index][int(demand["initial_path"])]
            for index, demand in enumerate(self.demands)
        ]

    def _initialize_session_state(self) -> None:
        self._set_initial_paths()
        self.recovery_tracker = RecoveryTracker([demand["id"] for demand in self.demands], self.recovery_config)
        self.availability_tracker = AvailabilityTracker()
        self.failure_injected = False
        self.failure_link = None
        self.failure_time_s = None
        self.failure_disrupts = False
        self.failure_restored = False
        self.recovery_time_s = None
        self._scheduled_failure = None
        self._pending_commands.clear()
        self.proposal = None
        self._approval_decision = None
        self.last_decision = None
        self.session_started_at = self.clock()

    def _reset_flows(self) -> None:
        priority = int(self.training["odl"]["flow_priority_baseline"])
        reroute_priority = int(self.training["odl"]["flow_priority_reroute"])
        verify = bool(self.training["odl"].get("verify_flows", True))
        timeout = float(self.training["odl"].get("flow_verify_timeout_s", 5))

        stale = []
        for demand_index, demand in enumerate(self.demands):
            for path in self.candidates[demand_index]:
                stale.extend(self.runtime.path_rules(demand, path, reroute_priority))
        if stale:
            self.programmer.delete_rules(stale, automated=False)
        for demand_index, demand in enumerate(self.demands):
            path = self.candidates[demand_index][int(demand["initial_path"])]
            self.programmer.install_rules(
                self.runtime.path_rules(demand, path, priority),
                [],
                verify,
                timeout,
                automated=False,
            )

    def _calibrate(self) -> None:
        needed = self.runtime_config.calibration_intervals
        samples: dict[str, list[float]] = {demand["id"]: [] for demand in self.demands}
        deadline = self.clock() + self.runtime_config.calibration_timeout_s
        while self.clock() < deadline:
            link_features, qos = self.runtime.sample(self.delta_s)
            self.last_link_features = link_features
            self.last_qos = qos
            complete = True
            for demand in self.demands:
                demand_qos = qos[demand["id"]]
                if demand_qos.valid:
                    samples[demand["id"]].append(demand_qos.rtt_s)
                if len(samples[demand["id"]]) < needed:
                    complete = False
            if complete:
                self.rtt_refs = {
                    demand_id: float(np.mean(values)) if values else float(self.training["telemetry"]["rtt_ref_default_s"])
                    for demand_id, values in samples.items()
                }
                self.rtt_samples = samples
                return
        self.rtt_refs = {
            demand_id: float(np.mean(values)) if values else float(self.training["telemetry"]["rtt_ref_default_s"])
            for demand_id, values in samples.items()
        }
        self.rtt_samples = samples
        counts = {demand_id: len(values) for demand_id, values in samples.items()}
        last = {
            demand_id: {
                "rtt_s": round(float(qos.rtt_s), 4),
                "loss": round(float(qos.loss), 4),
                "delivered_ratio": round(float(qos.delivered_ratio), 4),
                "valid": bool(qos.valid),
                "source": qos.source,
            }
            for demand_id, qos in self.last_qos.items()
        }
        raise SessionError(
            f"RTT calibration did not collect {needed} valid samples per Demand within "
            f"{self.runtime_config.calibration_timeout_s:.0f}s "
            f"(collected {counts}, last sample {last})"
        )

    def _diagnostics(self) -> dict:
        try:
            return self.runtime.telemetry_diagnostics()
        except Exception as error:  # noqa: BLE001 - diagnostics must never mask the real error
            return {"error": f"telemetry diagnostics failed: {error}"}

    # -------------------------------------------------------------- agent loop

    def start_agent(self, acknowledge_topology: bool = False, background: bool = True) -> None:
        if self.state not in {READY, PAUSED}:
            raise SessionError(f"cannot start the Agent from state {self.state}")
        if self.guardrails.unsafe or self.state == UNSAFE:
            raise SessionError("controller is in an unsafe state; reset the session before restarting")
        model = self.model_provider()
        if model is None:
            raise SessionError("no model is loaded")
        if not self.model_provenance.get("verified") and not acknowledge_topology:
            raise SessionError(
                "model has no verified topology provenance; pass acknowledge_topology=true to proceed"
            )
        with self._state_lock:
            self.guardrails.set_enabled(True)
            self.state = RUNNING
        self._log(
            "AGENT_STARTED",
            model=str(model.path),
            algorithm=model.algorithm,
            provenance=self.model_provenance,
            detail="kill-switch cleared by explicit operator start",
        )
        if background and (self._thread is None or not self._thread.is_alive()):
            self._thread_running = True
            self._thread = threading.Thread(target=self._run_loop, name="agent-loop", daemon=True)
            self._thread.start()

    def pause_agent(self) -> None:
        if self.state not in {RUNNING, AWAITING_APPROVAL}:
            raise SessionError(f"cannot pause the Agent from state {self.state}")
        self._cancel_proposal("agent paused")
        self._set_state(PAUSED)
        self._log("AGENT_PAUSED")

    def kill_switch(self) -> None:
        self._cancel_proposal("kill-switch activated")
        self.guardrails.set_enabled(False)
        self._set_state(PAUSED)
        self._log("KILL_SWITCH", detail="automated writes disabled immediately")

    def set_mode(self, mode: str) -> None:
        mode = mode.lower()
        if mode not in MODES:
            raise SessionError(f"unknown mode: {mode}")
        if self.state == AWAITING_APPROVAL:
            self._cancel_proposal("mode changed")
            self._set_state(RUNNING)
        with self._state_lock:
            self.mode = mode
        self._log("MODE_CHANGED", mode=mode)

    def approve(self) -> None:
        with self._condition:
            if self.state != AWAITING_APPROVAL or self.proposal is None:
                raise SessionError("no proposal is awaiting approval")
            self._approval_decision = "approve"
            self._condition.notify_all()

    def reject(self) -> None:
        with self._condition:
            if self.state != AWAITING_APPROVAL or self.proposal is None:
                raise SessionError("no proposal is awaiting approval")
            self._approval_decision = "reject"
            self._condition.notify_all()

    def _run_loop(self) -> None:
        while self._thread_running:
            if self.state != RUNNING:
                time.sleep(0.1)
                continue
            started = self.clock()
            try:
                self.tick()
            except Exception as error:  # noqa: BLE001 - keep the thread alive
                self._set_state(PAUSED)
                self.health_alerts.append(f"decision loop error: {error}")
                self._log("LOOP_ERROR", detail=str(error))
            elapsed = self.clock() - started
            if elapsed < self.delta_s:
                time.sleep(self.delta_s - elapsed)

    def shutdown(self) -> None:
        """Stop the loop and tear down the emulated network (called on app exit)."""

        self._thread_running = False
        with self._condition:
            self._cancel_proposal("harness shutting down")
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        try:
            self.guardrails.set_enabled(False)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.runtime.stop()
        except Exception:  # noqa: BLE001 - best-effort teardown
            pass
        self._set_state(IDLE)
        self._log("HARNESS_SHUTDOWN", detail="network and telemetry stopped")

    def _stop_thread(self) -> None:
        self._thread_running = False
        with self._condition:
            if self.state == AWAITING_APPROVAL:
                self._cancel_proposal("agent loop stopped")
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def tick(self) -> dict | None:
        if self.state != RUNNING:
            return None
        self._drain_commands()
        started = self.clock()

        try:
            link_features, qos = self.runtime.sample(self.delta_s)
        except Exception as error:  # noqa: BLE001 - health fail-safe
            self._on_poll_failure(error)
            return None
        self._on_poll_success()
        self.last_link_features = link_features
        self.last_qos = qos

        model = self.model_provider()
        if model is None:
            self._set_state(PAUSED)
            self.health_alerts.append("model was unloaded while running")
            self._log("MODEL_MISSING")
            return None

        path_indices = [path.index for path in self.active_paths]
        observation = build_observation(
            link_features,
            qos,
            [demand["id"] for demand in self.demands],
            path_indices,
            self.k,
            float(self.training["telemetry"]["rtt_cap_s"]),
        )

        raw_action = model.predict(observation)
        selected = decode_action(int(raw_action), len(self.demands), self.k)

        changed = False
        failed = False
        guardrail = "ALLOWED"
        execution = SKIPPED_NOOP
        action_info = {"raw": int(raw_action), "demand": None, "path": None}

        if selected is not None:
            demand_index, path_index = selected
            demand = self.demands[demand_index]
            new_path = self.candidates[demand_index][path_index]
            action_info = {"raw": int(raw_action), "demand": demand["id"], "path": path_index}

            if path_index != self.active_paths[demand_index].index or new_path != self.active_paths[demand_index]:
                result = self.guardrails.check(demand["id"], new_path, automated=True)
                guardrail = result.code
                if not result.allowed:
                    execution = SKIPPED_NOOP
                elif self.mode == SHADOW:
                    execution = SKIPPED_SHADOW
                elif self.mode == COPILOT:
                    execution, guardrail = self._run_copilot(demand_index, demand, path_index, raw_action, link_features, qos)
                    changed = execution == EXECUTED
                else:
                    execution, changed = self._execute_autonomous(demand_index, path_index)

        latency_ms = (self.clock() - started) * 1000.0
        if latency_ms > 5000.0:
            self.consecutive_overruns += 1
            self.health_alerts.append(f"decision overran 5.0 s ({latency_ms:.0f} ms)")
            if self.consecutive_overruns >= 3:
                self.guardrails.set_enabled(False)
                self._set_state(PAUSED)
                self._log("HEALTH_ALERT", detail="three consecutive overruns; Agent paused", action_taken="PAUSED")
        else:
            self.consecutive_overruns = 0
        reward = compute_reward(qos, self.rtt_refs, changed, self.training["reward"], failed=failed or execution == FAILED)
        self._update_metrics(qos, changed)
        summary = self._observation_summary(link_features, qos)
        self.last_decision = {
            "action": action_info,
            "guardrail": guardrail,
            "execution": execution,
            "latency_ms": latency_ms,
            "reward": reward,
            "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        record = self._log(
            "DECISION",
            scenario=self._scenario_summary(),
            observation_summary=summary,
            action=action_info,
            guardrail=guardrail,
            execution=execution,
            latency_ms=round(latency_ms, 1),
            reward=round(reward, 4),
            active_paths={demand["id"]: self.active_paths[index].index for index, demand in enumerate(self.demands)},
            model=str(model.path),
        )
        return record

    def _execute_autonomous(self, demand_index: int, path_index: int) -> tuple[str, bool]:
        return self._execute_path_change(demand_index, path_index, automated=True, actor="agent")

    def _run_copilot(self, demand_index: int, demand: dict, path_index: int, raw_action: int, link_features, qos) -> tuple[str, str]:
        proposal = Proposal(
            action=int(raw_action),
            demand_index=demand_index,
            demand_id=demand["id"],
            path_index=int(path_index),
            observation_summary=self._observation_summary(link_features, qos),
            requested_at=self.clock(),
        )
        with self._condition:
            self.proposal = proposal
            self._approval_decision = None
            self._set_state(AWAITING_APPROVAL)
        self._log(
            "PROPOSAL_RAISED",
            scenario=self._scenario_summary(),
            observation_summary=proposal.observation_summary,
            action={"raw": proposal.action, "demand": proposal.demand_id, "path": proposal.path_index},
            guardrail="AWAITING_APPROVAL",
            execution=PENDING,
            active_paths={d["id"]: self.active_paths[i].index for i, d in enumerate(self.demands)},
        )

        with self._condition:
            while self.state == AWAITING_APPROVAL and self._approval_decision is None:
                self._condition.wait(timeout=0.2)
            decision = self._approval_decision
            self._approval_decision = None
            self.proposal = None
            if self.state == AWAITING_APPROVAL:
                self._set_state(RUNNING)

        waited_s = self.clock() - proposal.requested_at
        if decision == "approve" and self.state in {RUNNING, PAUSED}:
            execution, _changed = self._execute_path_change(demand_index, path_index, automated=True, actor="agent")
            self._log(
                "APPROVED",
                action={"raw": proposal.action, "demand": proposal.demand_id, "path": proposal.path_index},
                execution=execution,
                wait_s=round(waited_s, 2),
            )
            return execution, "ALLOWED"
        if decision == "cancel":
            return SKIPPED_NOOP, "AWAITING_APPROVAL"
        self._log(
            "REJECTED",
            action={"raw": proposal.action, "demand": proposal.demand_id, "path": proposal.path_index},
            execution=REJECTED_BY_ADMIN,
            wait_s=round(waited_s, 2),
        )
        return REJECTED_BY_ADMIN, "AWAITING_APPROVAL"

    def _cancel_proposal(self, reason: str) -> None:
        with self._condition:
            if self.proposal is not None:
                self._log(
                    "PROPOSAL_CANCELLED",
                    action={"raw": self.proposal.action, "demand": self.proposal.demand_id, "path": self.proposal.path_index},
                    detail=reason,
                )
            self.proposal = None
            self._approval_decision = "cancel"
            self._condition.notify_all()

    # --------------------------------------------------------- flow execution

    def _execute_path_change(self, demand_index: int, path_index: int, *, automated: bool, actor: str) -> tuple[str, bool]:
        with self._action_lock:
            demand = self.demands[demand_index]
            old_path = self.active_paths[demand_index]
            new_path = self.candidates[demand_index][path_index]
            if new_path == old_path:
                return SKIPPED_NOOP, False
            verify = bool(self.training["odl"].get("verify_flows", True))
            timeout = float(self.training["odl"].get("flow_verify_timeout_s", 5))
            priority = int(self.training["odl"]["flow_priority_reroute"])
            new_rules = self.runtime.path_rules(demand, new_path, priority)
            old_rules = self.runtime.path_rules(demand, old_path, priority)
            try:
                self.programmer.install_rules(new_rules, old_rules, verify, timeout, automated=automated)
            except WriteBlocked as error:
                code = BLOCKED_UNSAFE_STATE if self.guardrails.unsafe else BLOCKED_KILL_SWITCH
                self._log(
                    "GUARDRAIL_BLOCKED_WRITE",
                    action={"demand": demand["id"], "path": path_index},
                    guardrail=code,
                    execution=SKIPPED_NOOP,
                    detail=str(error),
                )
                return SKIPPED_NOOP, False
            except ODLUnsafeStateError as error:
                self.guardrails.set_unsafe(True)
                self._set_state(UNSAFE)
                self._log(
                    "UNSAFE_STATE",
                    action={"demand": demand["id"], "path": path_index},
                    execution=UNSAFE_STATE,
                    detail=str(error),
                )
                return UNSAFE_STATE, False
            except Exception as error:  # noqa: BLE001 - includes ODLRequestError
                self._log(
                    "ACTION_FAILED",
                    action={"demand": demand["id"], "path": path_index},
                    execution=FAILED,
                    detail=str(error),
                )
                return FAILED, False

            self.active_paths[demand_index] = new_path
            if automated:
                self.guardrails.record_change(demand["id"])
                self.rollback.push(
                    RollbackEntry(
                        demand_index=demand_index,
                        demand_id=demand["id"],
                        previous_path=old_path,
                        new_path=new_path,
                        executed_at=self.clock(),
                    )
                )
            return EXECUTED, True

    # ------------------------------------------------------ manual operations

    def manual_reroute(self, demand_index: int, path_index: int, force: bool = False) -> dict:
        if self.state in {IDLE, ERROR, CALIBRATING, UNSAFE}:
            raise SessionError(f"cannot reroute from state {self.state}")
        if self.guardrails.unsafe:
            raise SessionError("controller is in an unsafe state")
        if not 0 <= demand_index < len(self.demands):
            raise SessionError("invalid demand index")
        if not 0 <= path_index < self.k:
            raise SessionError("invalid path index")
        demand = self.demands[demand_index]
        path = self.candidates[demand_index][path_index]
        protected, reason = self.guardrails.path_touches_protected(path)
        if protected and not force:
            raise SessionError(f"{reason}; pass force=true to override")
        warning = self._path_warning(demand_index, path)
        already_active = path == self.active_paths[demand_index]
        self._cancel_proposal("manual reroute")
        execution, changed = self._execute_path_change(demand_index, path_index, automated=False, actor="admin")
        message = f"{demand['id']} path {path_index} ({'→'.join(path.switches)}): {execution}"
        if already_active and execution != FAILED:
            message += " (already active)"
        self._log(
            "MANUAL_REROUTE",
            action={"demand": demand["id"], "path": path_index},
            guardrail="MANUAL_OVERRIDE",
            execution=execution,
            detail=message + (f"; WARNING: {warning}" if warning else ""),
        )
        return {
            "execution": execution,
            "changed": changed,
            "demand": demand["id"],
            "path": path_index,
            "switches": list(path.switches),
            "links": [list(link) for link in path.links],
            "already_active": already_active,
            "warning": warning,
            "message": message,
        }

    def _path_warning(self, demand_index: int, path: CandidatePath) -> str | None:
        """Warn when a chosen path traverses the currently injected failed link."""

        if not self.failure_injected or self.failure_restored or self.failure_link is None:
            return None
        failed = frozenset(self.failure_link)
        for a, b in path.links:
            if frozenset((a, b)) == failed:
                return (
                    f"path uses {a}-{b}, which is currently down; traffic will not be delivered "
                    f"until a path avoiding it is selected"
                )
        return None

    def rollback_last(self, count: int = 1) -> list[dict]:
        if self.state == UNSAFE or self.guardrails.unsafe:
            raise SessionError("controller is in an unsafe state")
        if count < 1:
            raise SessionError("count must be at least 1")
        results: list[dict] = []
        for _ in range(count):
            entry = self.rollback.pop()
            if entry is None:
                break
            self._cancel_proposal("rollback")
            execution, _changed = self._execute_path_change(
                entry.demand_index, entry.previous_path.index, automated=False, actor="admin"
            )
            self._log(
                "ROLLBACK",
                action={"demand": entry.demand_id, "path": entry.previous_path.index},
                guardrail="MANUAL_OVERRIDE",
                execution=ROLLED_BACK if execution == EXECUTED else execution,
                detail=f"reverted path {entry.new_path.index} -> {entry.previous_path.index}",
            )
            results.append({"demand": entry.demand_id, "path": entry.previous_path.index, "execution": execution})
            if execution != EXECUTED:
                break
        return results

    # ------------------------------------------------------- failure injection

    def inject_failure(self, link: list[str] | tuple[str, str] | None = None, onset_s: float | None = None) -> dict:
        if self.state in {IDLE, ERROR, CALIBRATING}:
            raise SessionError(f"cannot inject a failure from state {self.state}")
        if self.failure_injected and not self.failure_restored:
            raise SessionError("a failure is already active; restore it first")
        if link is None:
            link = self._random_active_link()
        candidate = (str(link[0]), str(link[1]))
        if not self._link_exists(candidate):
            raise SessionError(f"unknown link: {candidate[0]}-{candidate[1]}")
        if onset_s is not None:
            self._scheduled_failure = (candidate, float(onset_s))
            self._log("FAILURE_SCHEDULED", scenario={"link": list(candidate), "onset_s": float(onset_s)})
            return {"scheduled": True, "link": list(candidate), "onset_s": float(onset_s)}
        if self.state in {RUNNING, AWAITING_APPROVAL}:
            self._pending_commands.append(("inject", candidate))
            return {"queued": True, "link": list(candidate)}
        self._apply_injection(candidate)
        return {"injected": True, "link": list(candidate), "disrupting": self.failure_disrupts}

    def restore_failure(self) -> dict:
        if not self.failure_injected or self.failure_restored:
            raise SessionError("no active failure to restore")
        if self.state in {RUNNING, AWAITING_APPROVAL}:
            self._pending_commands.append(("restore", None))
            return {"queued": True}
        self._apply_restore()
        return {"restored": True}

    def _random_active_link(self) -> tuple[str, str]:
        links = {link for path in self.active_paths for link in path.links}
        if not links:
            raise SessionError("no active-path links available for a random failure")
        return self.rng.choice(sorted(links))

    def _link_exists(self, link: tuple[str, str]) -> bool:
        a, b = link
        return any(
            (spec["a"] == a and spec["b"] == b) or (spec["a"] == b and spec["b"] == a)
            for spec in self.topology["links"]
        )

    def _drain_commands(self) -> None:
        if self._scheduled_failure is not None:
            link, onset = self._scheduled_failure
            if self._elapsed() >= onset:
                self._scheduled_failure = None
                self._apply_injection(link)
        while self._pending_commands:
            command, payload = self._pending_commands.popleft()
            if command == "inject":
                self._apply_injection(payload)
            elif command == "restore":
                self._apply_restore()

    def _apply_injection(self, link: tuple[str, str]) -> None:
        with self._action_lock:
            if self.failure_injected and not self.failure_restored:
                return
            self.runtime.inject(link)
            self.failure_injected = True
            self.failure_restored = False
            self.failure_link = link
            self.failure_time_s = self._elapsed()
            self.failure_disrupts = any(
                (link[0], link[1]) in path.links or (link[1], link[0]) in path.links
                for path in self.active_paths
            )
            self.recovery_tracker = RecoveryTracker([demand["id"] for demand in self.demands], self.recovery_config)
            self.recovery_time_s = 0.0 if not self.failure_disrupts else None
            self._log(
                "FAILURE_INJECTED",
                scenario=self._scenario_summary(),
                detail="link down via Mininet configLinkStatus",
            )

    def _apply_restore(self) -> None:
        with self._action_lock:
            self.runtime.restore()
            self.failure_restored = True
            self._log("FAILURE_RESTORED", scenario=self._scenario_summary())

    # ------------------------------------------------------------ metrics/help

    def _elapsed(self) -> float:
        if self.session_started_at is None:
            return 0.0
        return self.clock() - self.session_started_at

    def _update_metrics(self, qos: dict[str, DemandQoS], changed: bool) -> None:
        acceptable = all(
            meets_acceptable(qos[demand["id"]], self.rtt_refs[demand["id"]], self.recovery_config)
            for demand in self.demands
        )
        self.availability_tracker.update(acceptable)
        if self.failure_injected and self.failure_disrupts:
            for demand in self.demands:
                self.recovery_tracker.update(demand["id"], qos[demand["id"]], self.rtt_refs[demand["id"]])
            if self.recovery_time_s is None and self.recovery_tracker.all_recovered:
                self.recovery_time_s = self._elapsed() - float(self.failure_time_s or 0.0)

    def _on_poll_failure(self, error: Exception) -> None:
        self.last_poll_ok = False
        self.consecutive_poll_failures += 1
        message = f"ODL poll failed ({type(error).__name__}): {error}"
        self.health_alerts.append(message)
        if self.consecutive_poll_failures >= self.runtime_config.poll_failures_before_pause:
            self.guardrails.set_enabled(False)
            self._set_state(PAUSED)
            self._log("HEALTH_ALERT", detail=message, action_taken="PAUSED")
        else:
            self._log("HEALTH_ALERT", detail=message)

    def _on_poll_success(self) -> None:
        if self.consecutive_poll_failures >= self.runtime_config.poll_failures_before_pause:
            self._log("HEALTH_RECOVERED", detail="ODL polling restored")
        self.last_poll_ok = True
        self.last_poll_at = self.clock()
        self.consecutive_poll_failures = 0

    def _scenario_summary(self) -> dict:
        if self.failure_link is None:
            return {}
        return {
            "link": list(self.failure_link),
            "onset_s": self.failure_time_s,
            "disrupting": self.failure_disrupts,
            "restored": self.failure_restored,
        }

    def _observation_summary(self, link_features: np.ndarray, qos: dict[str, DemandQoS]) -> dict:
        links = []
        for index, link in enumerate(self.topology["links"]):
            up, util, loss = link_features[index * 3:index * 3 + 3]
            links.append(
                {
                    "id": f"{link['a']}-{link['b']}",
                    "a": link["a"],
                    "b": link["b"],
                    "up": int(up),
                    "util": round(float(util), 4),
                    "loss": round(float(loss), 4),
                }
            )
        demands = []
        for index, demand in enumerate(self.demands):
            demand_qos = qos[demand["id"]]
            demands.append(
                {
                    "id": demand["id"],
                    "rtt_s": round(float(demand_qos.rtt_s), 4),
                    "loss": round(float(demand_qos.loss), 4),
                    "delivered_ratio": round(float(demand_qos.delivered_ratio), 4),
                    "valid": bool(demand_qos.valid),
                    "source": demand_qos.source,
                    "path": self.active_paths[index].index if index < len(self.active_paths) else None,
                }
            )
        return {"links": links, "demands": demands}

    def link_health(self) -> list[dict]:
        result = []
        for index, link in enumerate(self.topology["links"]):
            up, util, loss = self.last_link_features[index * 3:index * 3 + 3]
            pair = frozenset((link["a"], link["b"]))
            injected_active = (
                self.failure_link is not None
                and not self.failure_restored
                and pair == frozenset(self.failure_link)
            )
            # ODL discovers links over LLDP and can take tens of seconds (or
            # longer across a suspended VM) to age out a down link. The harness
            # already knows the link is down because it issued configLinkStatus,
            # so show it red immediately rather than waiting for ODL.
            effective_up = 0 if injected_active else int(up)
            if injected_active or not int(up) or float(loss) >= 1.0:
                color = LINK_COLOR_DOWN
            elif float(util) > 0.8 or self._demand_degraded_on_link(link):
                color = LINK_COLOR_DEGRADED
            else:
                color = LINK_COLOR_HEALTHY
            result.append(
                {
                    "id": f"{link['a']}-{link['b']}",
                    "a": link["a"],
                    "b": link["b"],
                    "up": effective_up,
                    "util": round(float(util), 4),
                    "loss": round(float(loss), 4),
                    "health": color,
                }
            )
        return result

    def _demand_degraded_on_link(self, link: dict) -> bool:
        for demand_index, demand in enumerate(self.demands):
            qos = self.last_qos.get(demand["id"])
            if qos is None or not qos.valid:
                continue
            if not meets_acceptable(qos, self.rtt_refs.get(demand["id"], 0.02), self.recovery_config):
                active = self.active_paths[demand_index] if demand_index < len(self.active_paths) else None
                if active is not None and (link["a"], link["b"]) in active.links:
                    return True
        return False

    def snapshot(self) -> dict:
        with self._state_lock:
            state = self.state
            mode = self.mode
            proposal = asdict(self.proposal) if self.proposal else None
        model = self.model_provider()
        qos = {
            demand_id: {
                "rtt_s": round(float(value.rtt_s), 4),
                "loss": round(float(value.loss), 4),
                "delivered_ratio": round(float(value.delivered_ratio), 4),
                "valid": bool(value.valid),
                "source": value.source,
            }
            for demand_id, value in self.last_qos.items()
        }
        return {
            "state": state,
            "mode": mode,
            "session_id": self.session_id,
            "log_path": str(self.audit.writer.path),
            "session_elapsed_s": round(self._elapsed(), 1),
            "model": (
                {
                    "path": str(model.path),
                    "algorithm": model.algorithm,
                    "observation_shape": list(model.observation_shape) if model.observation_shape else None,
                    "n_actions": model.n_actions,
                }
                if model is not None
                else None
            ),
            "model_provenance": self.model_provenance,
            "active_paths": {
                demand["id"]: self.active_paths[index].index
                for index, demand in enumerate(self.demands)
                if index < len(self.active_paths)
            },
            "paths": {
                demand["id"]: [
                    {
                        "index": path.index,
                        "switches": list(path.switches),
                        "links": [list(link) for link in path.links],
                        "hops": path.hops,
                        "delay_ms": path.delay_ms,
                    }
                    for path in self.candidates[index]
                ]
                for index, demand in enumerate(self.demands)
            },
            "qos": qos,
            "links": self.link_health(),
            "failure": self._scenario_summary()
            | {"recovery_time_s": self.recovery_time_s, "injected": self.failure_injected},
            "metrics": {
                "availability": round(self.availability_tracker.availability, 4),
                "recovered": dict(self.recovery_tracker.recovered),
                "consecutive": dict(self.recovery_tracker.consecutive),
            },
            "guardrails": {
                "enabled": self.guardrails.enabled,
                "unsafe": self.guardrails.unsafe,
                "protected_switches": self.guardrails.protected_switches,
                "protected_links": self.guardrails.protected_links,
                "recent_changes": self.guardrails.recent_changes(),
                "rate_limit_max": self.guardrails.rate_limit_max,
                "rate_limit_window_s": self.guardrails.rate_limit_window_s,
            },
            "rollback": self.rollback.describe(),
            "proposal": proposal,
            "health": {
                "last_poll_ok": self.last_poll_ok,
                "last_poll_age_s": (
                    round(self.clock() - self.last_poll_at, 2) if self.last_poll_at is not None else None
                ),
                "consecutive_poll_failures": self.consecutive_poll_failures,
                "alerts": list(self.health_alerts),
            },
            "last_decision": self.last_decision,
            "recent_records": list(self.recent_records)[-20:],
            "session_duration_s": self.runtime_config.session_duration_s,
        }