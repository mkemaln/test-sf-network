# Software Requirements Specification (SRS)
## RL-SDN Self-Healing Network — Demo Harness and Monitoring Dashboard

**Version:** 2.0
**Date:** December 1, 2026
**Status:** Draft for thesis demo
**Target Environment:** Single Ubuntu 22.04 VM (VMware), Mininet, OpenDaylight Vanadium, Python 3.10 venv, Stable-Baselines3

---

## 1. Introduction

### 1.1 Purpose

This document specifies the functional and non-functional requirements for the **RL-SDN Self-Healing Network Demo Harness and Monitoring Dashboard**. The harness wraps a pre-trained Reinforcement Learning (RL) model built with Stable-Baselines3 (SB3), runs inference continuously against an emulated Mininet network controlled by OpenDaylight (ODL), and exposes a lightweight web dashboard for a single Network Administrator.

The harness is the "additional program" that turns a static `.zip` policy artifact into a running Agent: it samples telemetry, assembles the observation, calls `model.predict`, translates the chosen action into flow rules, applies safety guardrails, and records the outcome. The dashboard visualises the live network, the Agent's decisions, and its health.

### 1.2 Scope

The system shall:

1. Build and own the emulated network (6 switches, 9 links, 3 hosts) and the fixed Traffic Demands used during training.
2. Poll ODL operational datastores for topology and port statistics, and measure per-Demand QoS with `iperf3` and `ping`.
3. Assemble the exact 41-dim observation used during training and run deterministic inference with a selected DQN or PPO model.
4. Push reroute decisions to ODL via RESTCONF using the add-new, verify, delete-old discipline recorded in ADR 0007.
5. Inject hard link-down Failures on demand for demonstration and, optionally, at a scripted onset for reproducibility.
6. Enforce safety guardrails: global kill-switch, protected switches/links, and an anti-flapping rate limiter.
7. Support Shadow, Co-Pilot, and Autonomous execution modes.
8. Provide manual reroute, rollback of the last K Agent-executed changes, and a rotating append-only audit log with filter and export.
9. Serve a browser dashboard that updates at least once per second.

### 1.3 Out of Scope (Disclaimer)

* **No training or online learning.** The Agent only runs `model.predict(..., deterministic=True)`. No replay buffer, no optimisation, no policy update at runtime.
* **No topology generalisation.** The Agent is valid only for the fixed topology and Demand layout it was trained on. The harness refuses to run a mismatched topology or incompatible model.
* **No soft failures or node failures in v1.** Only a single hard link-down is injected. Delay/loss degradation via `netem` and node-down scenarios remain v2 work.
* **No production NMS role.** The system is not a general device manager, SNMP monitor, or infrastructure-as-code tool, and does not replace MikroTik Winbox, Cisco DNA Center, Zabbix, PRTG, or Ansible.
* **No direct device OS configuration.** All network interventions are limited to Mininet link state and OpenFlow rules pushed through ODL RESTCONF. No SSH, Telnet, NETCONF-CLI, firmware, OSPF/BGP, or interface IP changes.
* **No arbitrary OpenFlow rule injection.** Manual intervention is limited to rerouting a Traffic Demand onto one of its precomputed Candidate Paths.
* **No authentication, authorisation, or multi-user support.** This is a single-administrator demo build.
* **No Redis, PostgreSQL, or other DBMS.** Runtime state is in-process; history is a rotating JSONL file.
* **No high-availability deployment.** One VM, one harness process, one ODL instance.

### 1.4 Definitions, Acronyms, and Abbreviations

Terminology follows `CONTEXT.md`. Where the two differ, `CONTEXT.md` wins.

| Term | Meaning |
|---|---|
| **Agent** | The trained RL policy that observes network state and chooses reroute actions. Not the Controller. |
| **Active Path** | The Path currently assigned to a Traffic Demand. |
| **Backup Path** | A Path other than the Active Path that can take over after a Failure. |
| **Candidate Path** | A Path precomputed from the topology that the Agent may select. |
| **Controller (ODL)** | OpenDaylight, which owns the topology view and OpenFlow rule programming. |
| **Decision Interval** | The target 1 s wall-clock period between Agent decisions; the telemetry window and reward/accounting unit. |
| **Emulated Network** | The Mininet topology of OpenFlow switches and hosts. Mininet emulates forwarding; it does not simulate it. |
| **Failure** | An event that removes or degrades a network element. v1 supports hard link-down only. |
| **Recovery** | A Traffic Demand disrupted by a Failure is again served with acceptable QoS on a Backup Path, sustained for consecutive Decision Intervals. |
| **Traffic Demand** | A host-to-host traffic requirement with source, destination, and rate. |
| **Availability** | Fraction of Decision Intervals in which all Traffic Demands meet acceptable QoS. |
| **HITL** | Human-in-the-Loop. |
| **RESTCONF** | HTTP-based programmatic access to YANG datastores (RFC 8040 paths under `/rests/data/`). |
| **SB3** | Stable-Baselines3. |
| **SDN** | Software-Defined Networking. |
| **QoS** | Measurable service metrics: latency, jitter, packet loss, throughput, utilisation. |

---

## 2. Overall Description

### 2.1 System Architecture

The harness owns the emulated network and the Agent loop. ODL remains the only Controller and the only southbound programming surface. The browser is a thin client of the harness.

```text
┌──────────────────────────── Ubuntu 22.04 VM (VMware) ────────────────────────────┐
│                                                                                  │
│  ┌─────────────┐   OpenFlow 1.3 (6653)   ┌──────────────────┐                    │
│  │   Mininet    │ ◄────────────────────► │ OpenDaylight     │                    │
│  │ 6 switches   │                        │ Vanadium         │                    │
│  │ 3 hosts      │  iperf3 / ping probes  └────────┬─────────┘                    │
│  └──────┬───────┘                                 │ RESTCONF (poll + push)       │
│         │ link up/down (configLinkStatus)         │                              │
│         ▼                                         ▼                              │
│  ┌─────────────────────────────────────────────────────────────┐                 │
│  │ harness/  (FastAPI, single process)                         │                 │
│  │  topology guard · telemetry · observation assembly          │                 │
│  │  SB3 model · action decoder · guardrails · flow programmer  │                 │
│  │  session state machine · JSONL audit log                    │                 │
│  └───────────────────────────────┬─────────────────────────────┘                 │
│                                  │ HTTP + WebSocket                              │
│                                  ▼                                               │
│  ┌─────────────────────────────────────────────────────────────┐                 │
│  │ web/  (vanilla HTML/CSS/JS, Cytoscape.js)                   │                 │
│  └─────────────────────────────────────────────────────────────┘                 │
└──────────────────────────────────────────────────────────────────────────────────┘
```

| Component | Responsibility |
|---|---|
| Mininet (in-process) | Emulated Network; hosts run `iperf3` servers/clients and `ping`; harness brings links up/down. |
| OpenDaylight (out-of-process) | Controller: topology discovery, port statistics, OpenFlow rule installation. |
| `shn.env.odl_adapter` | RESTCONF client; the only code that talks to ODL. Reused by the harness. |
| `shn.env.telemetry` | Per-interval link and Demand measurement. Reused by the harness. |
| `shn.candidates` / `shn.metrics` | Candidate Path computation, QoS acceptance, Recovery and Availability definitions. Reused by the harness. |
| `shn.env.healing_env` | Reference implementation of observation assembly and flow programming; the harness must match it. |
| `harness/` | Continuous Agent loop, session state machine, guardrails, audit log, REST/WebSocket API. |
| `web/` | Monitoring dashboard and demo controls. |

The harness runs as a single Python process because it must use Mininet's Python API for link-state injection and host-level `iperf3`/`ping` commands. This is a deliberate demo constraint, not a production microservice design.

### 2.2 Deployment and Runtime Assumptions

* ODL Vanadium is installed, running, and has `odl-openflowplugin-flow-services` and `odl-restconf` enabled before the harness starts.
* The harness runs as root (Mininet requirement) or as a user with the required capabilities.
* The ODL password is supplied via the `ODL_PASSWORD` environment variable; there is no fallback and it is never sent to the browser.
* `iperf3` and `ping` are available inside the Mininet hosts.
* All constants are read from `configs/topology.yaml` (shared with training), `configs/training.yaml` (shared constants), and the new `configs/runtime.yaml` (harness-only settings).
* The model artifact is an SB3 `.zip` loadable as DQN or PPO and trained on the same `topology.yaml` link order and Demand order.
* Exactly one Administrator uses the dashboard at a time.

### 2.3 User Classes and Characteristics

* **Network Administrator (primary and only user):** starts the demo, selects a model, chooses the autonomy mode, injects Failures, approves or rejects Co-Pilot proposals, performs manual reroutes and rollbacks, inspects telemetry and audit history. Assumed familiar with the topology and the thesis metrics.

### 2.4 Design Constraints

* The Agent's observation and action definitions are **frozen at training time**. Any change to link order, link count, host placement, Demand count/order, or k invalidates the model.
* One (Demand, path) change per Decision Interval; rerouting both Demands requires at least two intervals (ADR 0003).
* Flow programming must never delete-before-add (ADR 0007).
* Guardrails are inference-time only and were not part of training. They may mask actions the policy prefers; this is a documented limitation, not a reason to retrain for v1.

---

## 3. Functional Requirements

### 3.1 Topology Discovery, Compatibility, and Visualisation

* **FR-1.1 (Topology Discovery):** The harness shall poll the ODL operational topology datastore at a configurable interval (default **1000 ms**) and discover OpenFlow switches and inter-switch links.
* **FR-1.2 (Trained-Topology Guard):** Before a session starts, the harness shall validate that:
  * the topology contains the trained **6 switches / 9 links / 3 hosts / 2 Demands**;
  * link order matches `configs/topology.yaml` (the order used to build the observation);
  * Demand order and IDs match, and every Demand rate fits every Candidate Path bottleneck;
  * `k = 4`, observation shape is `(41,)`, and the loaded model's action space has **9** discrete actions.

  If any check fails, the harness shall refuse to start, remain in `ERROR`, and display the exact mismatch. There is no silent padding, reordering, or remapping.
* **FR-1.3 (Model-Topology Provenance):** The harness shall record the topology file hash and the model artifact path in the session log. If `configs/topology.yaml` differs from the hash captured when the model was trained and the operator has not explicitly acknowledged the change, the harness shall refuse to start the Agent.
* **FR-1.4 (Interactive Topology Visualisation):** The dashboard shall render an interactive node-link graph of switches, hosts, and links, refreshed at least once per second.
* **FR-1.5 (Health Indicators):** Links, switches, and Demands shall be colour-coded:
  * **Green:** link up and Demand QoS acceptable (`loss < 2%` and `RTT ≤ 1.5 × rtt_ref`).
  * **Yellow:** link up but utilisation **> 80%**, or Demand QoS degraded while telemetry is valid.
  * **Red:** link down, Demand telemetry invalid, or total loss.
* **FR-1.6 (Port and Flow Telemetry):** Selecting a switch or link shall show throughput (bps), byte and packet counters, drop counters, and active flow-table entries from ODL.
* **FR-1.7 (Failure-Aware Display):** The dashboard shall show injected-failure state (link, injection time, whether it disrupts each Demand's Active Path) and whether a link loss was injected or unexpected.

### 3.2 Telemetry and QoS Measurement

* **FR-2.1 (Per-Interval Sampling):** Each Decision Interval the harness shall:
  1. snapshot ODL port counters and compute byte, packet, and drop deltas;
  2. fetch operational topology state to determine link up/down;
  3. run `ping` per Demand (default 4 probes at 0.2 s) for RTT and loss;
  4. read the latest `iperf3` UDP interval report per Demand for delivered ratio and loss.
* **FR-2.2 (Link Features):** For each link, in `topology.yaml` order, the harness shall compute:
  * `up ∈ {0,1}` from ODL topology;
  * `utilisation = min(1, (byte_delta / 2) × 8 / (elapsed × bandwidth))`;
  * `loss = min(1, drop_delta / packet_delta)` when packets were seen, else 0.
* **FR-2.3 (Demand QoS):** For each Demand, the harness shall produce `delivered_ratio` and UDP loss from the **iperf3 receiver output** (the server prints `Lost/Total Datagrams`; the client prints only transfer/bitrate), parsed only from intervals newer than the previous sample. `loss = max(iperf_loss, ping_loss)` and `rtt` is capped at the configured **200 ms** cap. If no fresh iperf interval is available, the harness may derive delivery/loss from the fresh ping series (`telemetry.qos_fallback: ping`) and shall record the source (`server`, `client`, `ping`, `none`) with the sample.
* **FR-2.4 (Invalid Telemetry):** If neither a fresh `iperf3` interval nor a valid ping sample is available, the sample shall be marked **invalid**, shall not be treated as 100% loss, shall not advance or reset Recovery counters, shall be neutral in reward accounting, and shall count as not-acceptable for Availability. This matches `shn/metrics.py`. A stale iperf3 line (same interval end time as the previous sample) shall never be reused as fresh telemetry.
* **FR-2.5 (RTT Reference Calibration):** At session start, while the network is healthy, the harness shall collect **5 consecutive valid** calibration samples per Demand and freeze `rtt_ref_d` as their mean for the session. If calibration cannot complete within **60 s**, session start fails. Recalibration occurs only on an explicit session reset and is logged.
* **FR-2.6 (Recovery and Availability):** Recovery and Availability shall use the training definitions: loss below 2%, RTT at or below 1.5×`rtt_ref`, sustained for **3 consecutive** valid intervals. These constants are configurable but frozen for a demo session.
* **FR-2.7 (Rate Derived from Traffic):** The harness shall generate Demand traffic with `iperf3` UDP at the configured rates (`D1 = 5 Mbps`, `D2 = 3 Mbps`) for the full session, and shall use `ping` only for RTT/loss probing. `iperf3` generates the load; it does not simulate the Failure.

### 3.3 Observation Assembly

* **FR-3.1 (Observation Layout):** The harness shall build a 41-element `float32` vector in exactly this order:
  * 9 links × `[up, utilisation, loss]` = **27** values, in `topology.yaml` link order;
  * 2 Demands × `[rtt / 0.2 s, loss, delivered_ratio, one-hot over 4 Candidate Paths]` = **14** values, in `topology.yaml` Demand order.
* **FR-3.2 (Clamping):** All elements shall be clamped to `[0.0, 1.0]`.
* **FR-3.3 (Parity with Training):** Observation assembly shall be the same code path and semantics as `HealingEnv._build_observation`. Invalid telemetry shall use the training-consistent values (`delivered_ratio = 0`, `loss = 0`, `rtt` capped) and be flagged separately in the UI/log. A parity test shall compare harness and training-env vectors for identical synthetic inputs.
* **FR-3.4 (Active-Path One-Hot):** The one-hot block shall come from the harness's authoritative Active Path state, not from ODL flow accounting.
* **FR-3.5 (No Oracle):** The observation shall contain only measured telemetry. It shall not include the injected Failure link, scenario parameters, or any simulator ground truth (ADR 0006).

### 3.4 Model Artifact Lifecycle

* **FR-4.1 (Model Discovery and Selection):** The harness shall list trained artifacts under `results/**/model.zip`, showing algorithm, seed, steps, and wall-clock time when `summary.json` is available. The Administrator shall select one model as active.
* **FR-4.2 (Load and Unload):** The harness shall load the selected SB3 `.zip` (DQN or PPO), expose its algorithm and observation/action spaces, and allow unloading. At most one model is active.
* **FR-4.3 (Optional Upload):** The Administrator may upload a `.zip` through the dashboard. Uploaded artifacts shall be stored under `results/uploaded/<name>/` and validated by loading. The UI shall warn that SB3 `.zip` files use pickle-based deserialisation and that only trusted artifacts may be uploaded.
* **FR-4.4 (Compatibility Check):** Before inference, the harness shall verify that the model's observation space is `Box(41)` and action space is `Discrete(9)` and that they correspond to the current topology. Incompatible models shall be rejected with a human-readable reason.
* **FR-4.5 (Deterministic Inference):** Every decision shall call `model.predict(observation, deterministic=True)`. Exploration, sampling, training callbacks, and replay-buffer updates shall not run in the harness.

### 3.5 Decision Loop and Flow Programming

* **FR-5.1 (Decision Loop):** When the Agent is started, the harness shall execute one iteration per Decision Interval (target **1 s**). Each iteration shall: sample telemetry, build the observation, predict, decode the action, apply guardrails, execute or skip, and append an audit record. Actual iteration duration shall be recorded; an iteration exceeding the target shall be logged as `OVERRUN`.
* **FR-5.2 (Action Decoding):** Actions follow ADR 0003: `0 = no-op`; `1–4 = D1 → Candidate Path 0–3`; `5–8 = D2 → Candidate Path 0–3`. Selecting the Active Path shall be treated as a no-op with no flow churn.
* **FR-5.3 (One Change per Interval):** At most one Demand's path may change per Decision Interval.
* **FR-5.4 (Baseline Flows):** At session start, the harness shall delete stale rules for every Candidate Path and install the initial Active Path for each Demand at the baseline priority (**100**).
* **FR-5.5 (Reroute Programming):** On an accepted path change the harness shall:
  1. install all new-path flow rules at the reroute priority (**110**);
  2. verify each new rule is present in the ODL operational flow inventory within the verification timeout (**5 s**);
  3. only then delete the old-path rules.

  Flow rules shall be deterministic per Demand and path, matched on source/destination MAC in table 0, with forward and reverse rules per switch.
* **FR-5.6 (Install Failure):** If installation or verification fails, the harness shall delete the newly installed rules (rollback), keep the old Active Path, log the action as `FAILED`, and apply the training-consistent failure penalty in the reported reward.
* **FR-5.7 (Unsafe Controller State):** If rollback also fails, the harness shall enter `UNSAFE_STATE`, stop the Agent, block all further automated writes, and alert the Administrator. Recovery requires an explicit session reset or rebuild.
* **FR-5.8 (Active Path Update):** The Active Path state shall be updated only after successful installation and verification, so the next observation's one-hot block matches the network.

### 3.6 Execution Modes

* **FR-6.1 (Mode Selection):** The Administrator shall switch between **Shadow**, **Co-Pilot**, and **Autonomous** at any Decision Interval boundary. The mode and the switch event shall be logged.
* **FR-6.2 (Shadow Mode):** The harness shall run telemetry and inference and log the action that *would* be taken, but shall send **no** RESTCONF writes. Active Paths and observation one-hot state remain unchanged.
* **FR-6.3 (Co-Pilot Mode):** When a guardrail-allowed action would change a path, the harness shall enter `AWAITING_APPROVAL` and shall not advance Decision Intervals or take new telemetry samples until the Administrator chooses:
  * **Approve:** execute the action, then resume.
  * **Reject:** record `REJECTED_BY_ADMIN`, execute a no-op for that interval, then resume.

  The dashboard shall display the frozen proposal snapshot, clearly marked as paused. The wall-clock emulated network continues to run; the pause duration shall be logged and included in session time-to-Recovery. Failure-injection requests received while awaiting approval shall be queued and applied after the decision. There is no approval timeout.
* **FR-6.4 (Autonomous Mode):** Guardrail-allowed actions shall be executed at the Decision Interval in which they are selected, without prompting.
* **FR-6.5 (Guardrail-Blocked Actions):** A blocked action shall become a no-op and shall not prompt for approval. The harness shall never substitute a different Candidate Path for a blocked one.

### 3.7 Failure Injection

* **FR-7.1 (Manual Injection):** The dashboard shall let the Administrator select a link and inject a hard down via Mininet `configLinkStatus(a, b, 'down')`. The event shall record the link, injection time, and whether it disrupts each Demand's Active Path.
* **FR-7.2 (Random on Active Path):** The harness shall also offer "inject random Failure on an Active Path", sampling uniformly from links currently on an Active Path, matching the training distribution.
* **FR-7.3 (Scripted Injection):** For reproducibility, the harness shall accept a link and an onset time (seconds from session start) and inject at that time. The same mechanism replays the frozen evaluation scenarios.
* **FR-7.4 (Non-Disrupting Failure):** If the failed link is not on any Active Path, the harness shall mark the scenario `NON_DISRUPTING`, report time-to-Recovery as 0 s, and continue.
* **FR-7.5 (Restore and Reset):** The Administrator shall be able to restore the failed link. A session reset shall restore all links, clear stale flows, reinstall baseline paths, restart `iperf3` and `ping`, and recalibrate `rtt_ref`.
* **FR-7.6 (Single Failure):** Only one injected Failure may be active at a time; a second injection request shall be rejected until the first is restored or the session is reset.

### 3.8 Guardrails

* **FR-8.1 (Emergency Kill-Switch):** A persistent global **Stop Agent** control shall immediately halt inference and set an in-process `agent_enabled = false` flag. The flag shall be checked before **every** automated RESTCONF write. No new automated write may be initiated more than **500 ms** after activation. A write already in flight may complete. The kill-switch shall **not** block manual reroutes, rollbacks, or session reset. The event and actor shall be logged.
* **FR-8.2 (Protected Asset Whitelisting):** The Administrator shall mark switches and links as protected. Before executing an Agent action, the harness shall check the selected Candidate Path; if it traverses any protected switch or link, the action shall be masked to no-op and logged as `BLOCKED_PROTECTED_NODE`. Manual reroutes may target protected assets only after an explicit confirmation and shall be logged as `MANUAL_OVERRIDE`.
* **FR-8.3 (Anti-Flapping Rate Limiter):** The harness shall block the Agent from modifying the same Demand's flow entry set more than **N = 3** times within **T = 10 s** (both configurable in `configs/runtime.yaml`). A blocked action becomes a no-op and is logged as `BLOCKED_RATE_LIMIT`. Only executed modifications count; blocked and rejected actions do not consume the budget.
* **FR-8.4 (Guardrail Precedence):** Kill-switch > protected assets > rate limit. The applied guardrail result shall be recorded for every decision.
* **FR-8.5 (Documented Limitation):** Because guardrails mask actions at inference time and were absent during training, the effective policy is a subset of the trained action space. This limitation shall be stated in the dashboard's model panel and in the thesis limitations section.

### 3.9 Manual Override and Rollback

* **FR-9.1 (Manual Reroute):** The Administrator shall select a Demand and one of its Candidate Paths and execute the same flow-programming sequence as the Agent. The harness shall update Active Path state so subsequent observations remain coherent.
* **FR-9.2 (Rollback):** The harness shall retain the last **K = 10** Agent-executed path changes in a LIFO stack, including the previous and new Candidate Path objects. The Administrator may roll back the last 1..K changes. Each rollback shall install the previous path (add, verify, delete current), update Active Path state, and log `ROLLED_BACK`.
* **FR-9.3 (Rollback Failure):** If a rollback fails to install or verify, the harness shall enter `UNSAFE_STATE`, stop the Agent, and alert. No silent continuation.
* **FR-9.4 (Manual History):** Manual reroutes shall be recorded in the audit log but shall not enter the Agent rollback stack. There is no undo for manual actions in v1.

### 3.10 Audit Logging and Export

* **FR-10.1 (Append-Only Log):** The harness shall append one JSON object per line (JSONL) to a rotating file under `logs/`. Existing records shall never be rewritten or deleted before rotation. Rotation shall occur at **10 MB**, keeping **5** files.
* **FR-10.2 (Decision Record):** Every Decision Interval shall produce a record containing:
  * ISO-8601 timestamp with timezone, session ID, mode;
  * event (`DECISION`, `FAILURE_INJECTED`, `FAILURE_RESTORED`, `MODE_CHANGED`, `MODEL_LOADED`, `KILL_SWITCH`, `APPROVED`, `REJECTED`, `ROLLBACK`, `SESSION_RESET`, `HEALTH_ALERT`);
  * scenario / injected link, if any;
  * compact observation summary (per-link up/utilisation/loss; per-Demand RTT/loss/delivered ratio/Active Path);
  * predicted action index and decoded target Demand/path;
  * guardrail result (`ALLOWED`, `BLOCKED_PROTECTED_NODE`, `BLOCKED_RATE_LIMIT`, `BLOCKED_KILL_SWITCH`, `AWAITING_APPROVAL`, `MANUAL_OVERRIDE`);
  * execution status (`EXECUTED`, `SKIPPED_NOOP`, `REJECTED_BY_ADMIN`, `FAILED`, `ROLLED_BACK`, `UNSAFE_STATE`);
  * iteration latency in milliseconds, reward value, and Active Paths after the decision.
* **FR-10.3 (Event Records):** Mode changes, model load/unload, kill-switch, failure injection/restore, approvals, rejections, rollbacks, health alerts, and session resets shall be logged with the same envelope.
* **FR-10.4 (Filtering and Export):** The Administrator shall filter by time range, status, guardrail result, and target Demand. Export shall produce CSV or JSON by reading the live and rotated files. Export shall not mutate the log.
* **FR-10.5 (No DBMS):** Logs shall be file-based only. Runtime state (active model, mode, paths, counters) is in memory and is lost on process restart, except what the log records.

### 3.11 Health Monitoring and Fail-Safe

* **FR-11.1 (Controller Health):** The harness shall track the result and age of every ODL poll. After **3 consecutive failed polling cycles**, where each cycle is bounded to approximately **2 s**, the Agent shall transition to `PAUSED`, automated writes shall be blocked, and the dashboard shall raise an alert. Resumption is manual and only after polls succeed again.
* **FR-11.2 (Mininet Health):** The harness shall report whether the in-process Mininet network exists and whether ODL's discovered inter-switch link set matches the expected baseline plus injected-failure state. An unexplained mismatch shall be surfaced as `TOPOLOGY_DRIFT` and logged.
* **FR-11.3 (Agent Health):** The dashboard shall show Agent state (`IDLE`, `CALIBRATING`, `READY`, `RUNNING`, `AWAITING_APPROVAL`, `PAUSED`, `UNSAFE`, `ERROR`), the active model, current mode, last decision time, and last guardrail outcome.
* **FR-11.4 (Unsafe State Latch):** `UNSAFE_STATE` shall block all automated and manual flow writes until the Administrator acknowledges and resets the session. The latch applies even if the kill-switch is off.

### 3.12 Session Lifecycle

| State | Entry condition | Permitted transitions |
|---|---|---|
| `IDLE` | Harness started | `CALIBRATING`, `ERROR` |
| `CALIBRATING` | Session start; network built; baseline flows installed | `READY`, `ERROR` |
| `READY` | Calibration succeeded; no model required yet | `RUNNING`, `IDLE`, `ERROR` |
| `RUNNING` | Agent started | `PAUSED`, `AWAITING_APPROVAL`, `UNSAFE`, `ERROR` |
| `AWAITING_APPROVAL` | Co-Pilot proposal issued | `RUNNING` (approve/reject), `PAUSED`, `UNSAFE` |
| `PAUSED` | Kill-switch, 3 failed polls, or operator pause | `RUNNING`, `READY`, `UNSAFE`, `ERROR` |
| `UNSAFE` | Rollback failure or unsafe controller state | `IDLE` only via explicit reset/acknowledgement |
| `ERROR` | Start validation, calibration, or unrecoverable failure | `IDLE` only via reset |

* **FR-12.1 (Session Start):** Starting a session shall validate config/model compatibility, build Mininet, start `iperf3` servers, wait up to **60 s** for ODL to discover all 9 links, delete stale Candidate Path rules, install baseline Active Paths, start `iperf3` clients for the session duration, and calibrate `rtt_ref`.
* **FR-12.2 (Session Duration):** A session runs continuously (default **3600 s**); Decisions are not truncated into 60 s training episodes. The Administrator may reset at any time. Hard network rebuilds are performed by restarting the harness process.
* **FR-12.3 (Session Reset):** Reset shall stop clients, restore all links, clear stale flow rules, reinstall baseline paths, restart clients, recalibrate, increment the session ID, and log the reset.

---

## 4. Non-Functional Requirements

### 4.1 Performance

* **NFR-1 (Healing Loop Latency):** In Autonomous Mode, the interval from the start of the telemetry snapshot to completion of the flow programming (including verification and old-rule deletion) shall not exceed **5.0 s** as a hard ceiling, with **P95 ≤ 2.0 s** when ODL is healthy. Overruns shall be logged; three consecutive overruns shall pause the Agent and alert the Administrator. This bound excludes host CPU contention caused by Mininet itself.
* **NFR-2 (UI Responsiveness):** The dashboard shall update at a minimum of **1 Hz** over HTTP polling or WebSocket, with no unbounded memory growth during a continuous **1-hour** demo session. Client-side buffers and log views shall be bounded.
* **NFR-3 (Decision Interval Target):** The loop targets **1 s** per iteration. When an iteration takes longer, the next iteration starts immediately, the duration is recorded, and the interval is accounted for as not-acceptable for Availability if QoS was not verified within it.

### 4.2 Reliability and Fault Isolation

* **NFR-4 (Controller Isolation):** A crash, exception, or memory leak in the harness or dashboard shall not crash ODL, remove already-installed OpenFlow rules, or interrupt baseline packet forwarding. The harness shall fail closed: block automated writes, preserve the last installed rules, and surface the error.
* **NFR-5 (Fail-Safe Default):** If ODL RESTCONF is unreachable for **3 consecutive polling cycles**, the Agent shall enter `PAUSED` automatically and alert the Administrator. No automated write shall be attempted while paused.
* **NFR-6 (Unsafe State Handling):** Any failed rollback shall latch `UNSAFE_STATE` and require explicit human reset; the harness shall never retry unsafe writes automatically.

### 4.3 Security Posture (Demo Scope)

* **NFR-7 (No Authentication):** This build has no login, role model, or JWT. It shall bind to loopback or the VM's host-only network and shall not be exposed to untrusted networks.
* **NFR-8 (Credential Protection):** ODL credentials shall be read from the `ODL_PASSWORD` environment variable on the backend and shall never be embedded in the page, API responses, or logs.
* **NFR-9 (Artifact Trust):** Model upload is disabled by default unless explicitly enabled in `configs/runtime.yaml`. Uploaded `.zip` files are trusted-input only, because SB3 deserialisation can execute code.
* **NFR-10 (No Secrets in Logs):** Audit records shall not contain ODL passwords, session cookies, or model binary content.

---

## 5. Data and Interfaces

### 5.1 ODL RESTCONF Endpoints

The harness shall use only these northbound surfaces, matching `shn/env/odl_adapter.py`:

| Purpose | Method and path |
|---|---|
| Topology (operational) | `GET /rests/data/network-topology:network-topology?content=nonconfig` |
| Port statistics | `GET /rests/data/opendaylight-inventory:nodes?content=nonconfig` |
| Installed flows per node | `GET /rests/data/opendaylight-inventory:nodes/node={node}/flow-node-inventory:table=0?content=nonconfig` |
| Install / replace a flow | `PUT /rests/data/opendaylight-inventory:nodes/node={node}/flow-node-inventory:table=0/flow={flow_id}` |
| Delete a flow | `DELETE /rests/data/opendaylight-inventory:nodes/node={node}/flow-node-inventory:table=0/flow={flow_id}` |

All requests use HTTP Basic authentication with the configured ODL user and `ODL_PASSWORD`.

### 5.2 Harness API

The harness shall expose at least:

* `GET /api/state` — agent state, mode, model, paths, last QoS, health, pending approval.
* `GET /api/topology` — nodes, links, health colours, flow counts.
* `WS /ws/telemetry` — 1 Hz state snapshots (or polling fallback).
* `POST /api/session/start`, `POST /api/session/reset`.
* `POST /api/agent/start`, `POST /api/agent/pause`, `POST /api/agent/mode`, `POST /api/agent/kill`.
* `POST /api/agent/approve`, `POST /api/agent/reject`.
* `POST /api/models/load`, `POST /api/models/unload`, optional `POST /api/models/upload`.
* `POST /api/failures/inject`, `POST /api/failures/restore`.
* `POST /api/manual/reroute`, `POST /api/rollback`.
* `GET /api/logs`, `GET /api/logs/export?format=csv|json`.
* `GET /health` — process liveness.

State-changing endpoints shall reject requests in states where the action is not permitted (for example, start Agent without a loaded model).

### 5.3 Configuration and Artifacts

* `configs/topology.yaml` — shared with training; frozen for a model. Contains 6 switches, 9 links, 3 hosts, 2 Demands, initial paths.
* `configs/training.yaml` — shared constants: k, Decision Interval, recovery thresholds, telemetry caps, flow priorities, ODL timeouts.
* `configs/runtime.yaml` — harness-only: session duration, UI refresh, guardrail N/T, rollback K, log rotation size/count, health-poll timeout/retries, optional random failure enable.
* `results/**/model.zip` and `summary.json` — model artifacts.
* `logs/` — rotating JSONL audit files; not committed to the repository.

### 5.4 Audit Record Schema

Each JSONL line shall be a self-contained object. Minimum keys:

```json
{
  "ts": "2026-12-01T10:15:32.481+07:00",
  "session_id": "s-20261201-101500",
  "mode": "autonomous",
  "event": "DECISION",
  "scenario": {"link": ["s2", "s4"], "onset_s": 42.0, "disrupting": true},
  "observation_summary": {
    "links": [{"id": "s1-s2", "up": 1, "util": 0.12, "loss": 0.0}],
    "demands": [{"id": "D1", "rtt_s": 0.021, "loss": 0.0, "delivered_ratio": 0.99, "path": 1}]
  },
  "action": {"raw": 3, "demand": "D1", "path": 2},
  "guardrail": "ALLOWED",
  "execution": "EXECUTED",
  "latency_ms": 812,
  "reward": 1.87,
  "active_paths": {"D1": 2, "D2": 0},
  "model": "results/dqn_seed0/model.zip"
}
```

Timestamps shall use ISO-8601 with an explicit timezone offset.

---

## 6. Traceability and Acceptance

| Requirement | Acceptance check |
|---|---|
| FR-1.2, FR-1.3 | Start with a mismatched topology or model and confirm the harness refuses with an explicit error. |
| FR-1.4, FR-1.5 | Dashboard draws 6 switches, 9 links, 3 hosts; colours change when a link is down or QoS degrades. |
| FR-2.5, FR-2.6 | Calibration produces finite `rtt_ref`; a healthy interval is green, a failed Demand is red, and Recovery requires 3 consecutive valid intervals. |
| FR-3.1–FR-3.4 | Parity test: harness and training env produce identical 41-dim vectors for the same synthetic telemetry. |
| FR-4.4, FR-4.5 | Loading an incompatible model is rejected; inference calls `predict(..., deterministic=True)` once per interval. |
| FR-5.5, FR-5.6 | Inject a failure and observe new-path install, verification, then old-path deletion; simulate a failed install and confirm rollback. |
| FR-6.2–FR-6.4 | Shadow sends no writes; Co-Pilot pauses and waits; Autonomous executes at the interval. |
| FR-7.1–FR-7.4 | Manual and random injection work; non-disrupting failure reports 0 s TTR. |
| FR-8.1–FR-8.4 | Kill-switch stops new automated writes within 500 ms; protected path is blocked; rate limit blocks the fourth change inside 10 s. |
| FR-9.1–FR-9.3 | Manual reroute installs; rollback restores the previous path; simulated rollback failure latches UNSAFE. |
| FR-10.1–FR-10.4 | JSONL records append, rotate at 10 MB, and export as CSV/JSON. |
| FR-11.1, NFR-5 | Stop ODL; after 3 failed polls the Agent pauses and the UI alerts. |
| NFR-1 | Measure end-to-end latency under a normal reroute; assert ≤ 5.0 s and P95 ≤ 2.0 s. |

---

## 7. Demo Runbook

1. Start ODL, confirm the topology endpoint responds, and export `ODL_PASSWORD`.
2. Start the harness; open the dashboard; confirm the topology guard passes.
3. Select a model (`results/dqn_seed0/model.zip` or PPO), load it, and confirm space compatibility.
4. Start a session; wait for calibration; confirm all Demands green and RTT references frozen.
5. Choose Autonomous Mode and start the Agent. Observe no-op decisions.
6. Inject a hard failure on a link on an Active Path, or use the random-on-active-path control.
7. Observe the Agent reroute within one to three Decision Intervals; watch QoS and Recovery status.
8. Demonstrate Shadow Mode (no writes) and Co-Pilot Mode (Approve/Reject) if required.
9. Use rollback to restore the last Agent change; restore the failed link.
10. Show guardrails: activate the kill-switch, protect a link, and push repeated changes to trigger the rate limiter.
11. Export the audit log as CSV/JSON for the defence appendix.

---

## 8. Glossary

See `CONTEXT.md`. Key terms repeated here for document self-containment: **Agent**, **Active Path**, **Backup Path**, **Candidate Path**, **Controller**, **Decision Interval**, **Emulated Network**, **Failure**, **Path**, **QoS**, **Recovery**, **Traffic Demand**. Avoid the ambiguous terms *route*, *flow* (except OpenFlow rule), *outage*, *convergence*, *uptime*, *auto-failover*, and *model* (use *Agent* for the policy, *artifact* for the file).