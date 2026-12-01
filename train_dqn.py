import argparse
import json
import time
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.utils import set_random_seed

from shn.candidates import compute_candidates
from shn.callbacks import TrainingMetricsCallback
from shn.config import ROOT, load_topology, load_training, write_topology_fingerprint
from shn.env.healing_env import HealingEnv


def build_env(seed):
    topology = load_topology()
    training = load_training()
    candidates = compute_candidates(topology, int(training["candidates"]["k"]))
    return HealingEnv(topology, training, candidates, seed=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    training = load_training()
    steps = args.steps if args.steps is not None else int(training["budget"]["pilot_steps"])
    set_random_seed(args.seed)
    env = build_env(args.seed)

    run_dir = Path("results") / (args.name or f"dqn_seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    cfg = training["dqn"]
    log_cfg = training.get("logging", {})
    callback = TrainingMetricsCallback(
        log_every=int(log_cfg.get("episode_log_every", 1)),
        rolling_window=int(log_cfg.get("rolling_window", 50)),
    )
    try:
        model = DQN(
            "MlpPolicy",
            env,
            policy_kwargs={"net_arch": cfg["policy"]},
            learning_rate=float(cfg["learning_rate"]),
            gamma=float(cfg["gamma"]),
            buffer_size=int(cfg["buffer_size"]),
            batch_size=int(cfg["batch_size"]),
            exploration_fraction=float(cfg["exploration_fraction"]),
            exploration_final_eps=float(cfg["exploration_final_eps"]),
            train_freq=int(cfg["train_freq"]),
            target_update_interval=int(cfg["target_update_interval"]),
            tensorboard_log="runs/dqn",
            seed=args.seed,
            verbose=1,
        )
        model.learn(total_timesteps=steps, callback=[callback])
        model.save(run_dir / "model")
    finally:
        env.close()

    summary = {
        "algorithm": "dqn",
        "seed": args.seed,
        "steps": steps,
        "wall_seconds": time.time() - started,
        "hyperparameters": cfg,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_topology_fingerprint(run_dir, load_topology())


if __name__ == "__main__":
    main()
