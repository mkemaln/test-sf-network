"""Canonical observation assembly shared by the training env and the harness.

Layout (41 dims for the v1 topology):

* 9 links x [up, utilisation, loss] = 27
* 2 Demands x [rtt/rtt_cap, loss, delivered_ratio, one-hot over k=4 paths] = 14

Keeping this in one place guarantees the harness feeds the policy exactly the
vector it was trained on.
"""

from __future__ import annotations

import numpy as np


def build_observation(
    link_features: np.ndarray,
    qos_by_demand: dict,
    demand_ids: list[str],
    path_indices: list[int],
    k: int,
    rtt_cap_s: float,
) -> np.ndarray:
    values = [*link_features.tolist()]
    for demand_id, path_index in zip(demand_ids, path_indices):
        demand_qos = qos_by_demand[demand_id]
        values.extend(
            [
                min(1.0, demand_qos.rtt_s / rtt_cap_s),
                demand_qos.loss,
                demand_qos.delivered_ratio,
                *[float(path_index == candidate) for candidate in range(k)],
            ]
        )
    return np.asarray(values, dtype=np.float32)


def observation_size(n_links: int, n_demands: int, k: int) -> int:
    return n_links * 3 + n_demands * (3 + k)
