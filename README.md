# Self-Healing Network

An RL agent (DQN and PPO, compared) that detects link Failures in an emulated on-premises network and reroutes Traffic Demands onto Backup Paths, controlling the network through the OpenDaylight SDN controller.

Stack: Mininet + OpenDaylight (Vanadium) + Gymnasium + Stable-Baselines3.

See [`CONTEXT.md`](CONTEXT.md) for the glossary, [`docs/PLAN.md`](docs/PLAN.md) for the full design, and [`docs/adr/`](docs/adr/) for the recorded decisions.

## Prerequisites

Everything runs inside a single Ubuntu 22.04 VM on VMware (ADR 0002):

- ≥8 GB RAM, ≥2 vCPU
- Internet access (to download OpenDaylight and Python packages)

The host OS is not used for anything except editing files.

## Setup

```bash
git clone <this-repo> sf-network
cd sf-network
bash scripts/setup_vm.sh
```

`setup_vm.sh` installs Mininet, Open vSwitch, iperf3, OpenDaylight, creates the Python venv, installs pinned dependencies, and freezes the evaluation manifest. The OpenDaylight release is selected by its karaf artifact version:

```bash
ODL_VERSION=0.21.4 bash scripts/setup_vm.sh
```

`0.21.4` corresponds to the Vanadium release line — confirm the exact artifact at M0 (see below) before the first control-plane test.

### Controller credentials

The controller password is read from the `ODL_PASSWORD` environment variable and **must be set** before training or evaluation — there is no fallback:

```bash
export ODL_PASSWORD=<password>
```

`setup_vm.sh` uses this variable for its one-time smoke check too.

## start ODL manually
./bin/start 
export JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

## Run training

All constants live in `configs/topology.yaml` and `configs/training.yaml`; edit there, not in code.

```bash
export ODL_PASSWORD=<password>

# DQN — pilot run
.venv/bin/python train_dqn.py --seed 0 --steps 50000

# PPO — pilot run
.venv/bin/python train_ppo.py --seed 0 --steps 50000

# fixing mininet root problem
sudo ODL_PASSWORD=admin .venv/bin/python train_dqn.py --seed 0 --steps 50000
```

Arguments:

| Flag | Default | Meaning |
|---|---|---|
| `--seed` | `0` | reproducibility seed (use 0–4 per ADR 0005) |
| `--steps` | `training.yaml → budget.pilot_steps` | environment steps to train for |
| `--name` | `dqn_seed<seed>` / `ppo_seed<seed>` | results subdirectory |

Artifacts per run (under `results/<name>/`): `model.zip` and `summary.json` (hyperparameters). Training curves go to `runs/dqn` and `runs/ppo` (view with `tensorboard --logdir runs`).

## Run the comparison

Evaluation runs in a separate process after training, replaying the frozen 36-scenario manifest with a deterministic policy. Pass one model path per seed to compare across seeds:

```bash
export ODL_PASSWORD=<password>

.venv/bin/python scripts/run_eval.py \
  --dqn results/dqn_seed0/model.zip results/dqn_seed1/model.zip results/dqn_seed2/model.zip \
  --ppo results/ppo_seed0/model.zip results/ppo_seed1/model.zip results/ppo_seed2/model.zip \
  --out results/eval_comparison.json
```

Output includes, per algorithm: per-seed summaries, mean ± std **across seeds**, and per-scenario aggregates, for recovery rate, availability, time-to-Recovery, and cumulative reward.

## Run the harness (demo)

The runtime harness wraps a trained `.zip` into a live Agent over Mininet + OpenDaylight and
serves a monitoring dashboard. Specification: [`SRS-program.md`](SRS-program.md). It must run where
Mininet works (inside the VM, as root), because it owns the emulated network and injects failures.

```bash
export ODL_PASSWORD=<password>
sudo env "PATH=$PATH" "ODL_PASSWORD=$ODL_PASSWORD" python3 scripts/serve_harness.py --host 0.0.0.0 --port 8090
```

Open `http://<vm-ip>:8090`. Demo flow: **Start session** → **Load model** → **Start Agent** →
**Inject hard down** → watch the reroute → **Roll back** → **Stop Agent**. Harness settings (rate
limit, rollback depth, log rotation, health timeouts) live in `configs/runtime.yaml`; iperf3 port,
server-readiness, and client-retry knobs live in `configs/training.yaml → telemetry`. Audit records
are written to `logs/<session>.jsonl` (path also shown in the dashboard header) and exportable as
CSV/JSON.

Session start checks the data plane before sampling: servers must bind on the configured port, and a
host-to-host `ping` must succeed, before `iperf3` clients start; a refused client is relaunched once.
If start still fails, the `SESSION_START_FAILED` record carries per-Demand sample counts, the last
RTT/loss/throughput, and the iperf3 server/client log tails.

Building a session runs Mininet's global cleanup (`mn -c`) first and after teardown, so a hard kill
cannot leave `h1-eth0`/OVS state behind and poison the next start. Because that cleanup is global,
it will also tear down any separate `sudo mn` instance running on the same VM.

### Troubleshooting "calibration did not collect N valid samples"

This is a telemetry problem, never a model-weight problem — calibration runs before the model is
used. Check, in order:

```bash
grep SESSION_START_FAILED logs/*.jsonl | tail -1        # includes diagnostics in the record
tail -n 20 /tmp/shn_d1.log /tmp/shn_d2.log              # "unable to connect" => server not bound
tail -n 20 /tmp/shn_iperf_server_h2.log /tmp/shn_iperf_server_h3.log
pgrep -af iperf3                                        # is anything actually serving?
```

UDP loss/jitter is printed by the iperf3 **server** (receiver), not the client (sender), so the
harness parses `/tmp/shn_iperf_server_<host>.log` for delivered ratio and loss. A per-session byte
offset isolates the current test from older lines. If neither iperf side yields a parseable interval,
`telemetry.qos_fallback: ping` derives delivery/loss from the ping series instead of marking the
sample invalid — the dashboard shows the `source` (`server`, `client`, `ping`, `none`).

If an old daemonized `iperf3 --server --interval 0` from a previous build is left on the VM, it can
hold port 5201 in a host namespace and has no interval output. Kill strays once with
`sudo pkill -x iperf3` before starting the harness.

## Tests

```bash
.venv/bin/python -m pytest tests -q
```

## Milestones

The project follows the staged plan in `docs/PLAN.md` §16. Before any training, complete **M0**: confirm OpenDaylight (Vanadium) discovers the 6-switch topology and that one manual RESTCONF flow push works — this validates the integration details flagged in §15: the `flow-node-capability:table` REST path, the operational flow-inventory JSON shape, and the Vanadium→karaf artifact mapping.
