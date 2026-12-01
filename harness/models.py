"""Model artifact discovery, loading, and compatibility inspection (FR-4).

SB3 is imported lazily so the module can be imported (and most of the harness
unit tested) on a host without torch, e.g. a laptop editing the repo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from harness.settings import check_model_compat
from shn.config import ROOT


class ModelError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    path: Path
    algorithm: str
    observation_shape: tuple | None
    n_actions: int | None
    model: object

    def predict(self, observation) -> int:
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)


def list_artifacts(root: Path | None = None) -> list[dict]:
    base = root or ROOT / "results"
    artifacts: list[dict] = []
    if not base.is_dir():
        return artifacts
    for model_path in sorted(base.glob("**/model.zip")):
        summary = model_path.parent / "summary.json"
        meta: dict = {}
        if summary.exists():
            try:
                meta = json.loads(summary.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                meta = {}
        artifacts.append(
            {
                "path": str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path),
                "run": model_path.parent.name,
                "algorithm": meta.get("algorithm"),
                "seed": meta.get("seed"),
                "steps": meta.get("steps"),
                "wall_seconds": meta.get("wall_seconds"),
            }
        )
    return artifacts


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    return candidate


def load_model(path: str | Path, topology: dict, training: dict) -> LoadedModel:
    try:
        from stable_baselines3 import DQN, PPO
    except ImportError as error:  # pragma: no cover - exercised only in the VM
        raise ModelError("stable-baselines3 is not installed in this environment") from error

    resolved = _resolve(path)
    if not resolved.exists():
        raise ModelError(f"model artifact not found: {resolved}")

    model = None
    algorithm = None
    last_error: Exception | None = None
    for name, loader in (("dqn", DQN), ("ppo", PPO)):
        try:
            model = loader.load(str(resolved))
            algorithm = name
            break
        except Exception as error:  # noqa: BLE001 - SB3 raises varied types
            last_error = error
    if model is None:
        raise ModelError(f"could not load {resolved} as DQN or PPO: {last_error}")

    observation_shape = getattr(model.observation_space, "shape", None)
    n_actions = getattr(model.action_space, "n", None)
    problems = check_model_compat(observation_shape, n_actions, topology, training)
    if problems:
        raise ModelError("; ".join(problems))

    return LoadedModel(
        path=resolved,
        algorithm=algorithm,
        observation_shape=tuple(observation_shape) if observation_shape is not None else None,
        n_actions=int(n_actions) if n_actions is not None else None,
        model=model,
    )


def probe_space(path: str | Path) -> tuple[tuple | None, int | None]:
    """Best-effort space inspection without committing to a loaded handle."""

    try:
        from stable_baselines3 import DQN, PPO
    except ImportError:
        return None, None
    resolved = _resolve(path)
    for loader in (DQN, PPO):
        try:
            model = loader.load(str(resolved))
        except Exception:  # noqa: BLE001
            continue
        shape = getattr(model.observation_space, "shape", None)
        n_actions = getattr(model.action_space, "n", None)
        return (tuple(shape) if shape is not None else None, int(n_actions) if n_actions is not None else None)
    return None, None