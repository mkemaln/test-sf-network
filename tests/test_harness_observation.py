import numpy as np

from shn.candidates import CandidatePath, decode_action
from shn.config import load_topology, load_training
from shn.metrics import DemandQoS
from shn.observation import build_observation, observation_size


def test_observation_layout_and_values():
    link_features = np.arange(27, dtype=np.float32)
    qos = {
        "d1": DemandQoS(0.9, 0.01, 0.1),
        "d2": DemandQoS(0.8, 0.02, 0.3),
    }
    observation = build_observation(link_features, qos, ["d1", "d2"], [1, 3], 4, 0.2)
    assert observation.shape == (41,)
    assert np.allclose(observation[:27], link_features)
    assert observation[27] == 0.5
    assert observation[28] == 0.01
    assert observation[29] == 0.9
    assert list(observation[30:34]) == [0.0, 1.0, 0.0, 0.0]
    assert observation[37] == 0.0
    assert list(observation[37:41]) == [0.0, 0.0, 0.0, 1.0]


def test_observation_size_matches_training_topology():
    topology = load_topology()
    training = load_training()
    k = int(training["candidates"]["k"])
    assert observation_size(len(topology["links"]), len(topology["demands"]), k) == 41


def test_action_decoding_covers_all_nine_actions():
    assert decode_action(0, 2, 4) is None
    assert decode_action(1, 2, 4) == (0, 0)
    assert decode_action(4, 2, 4) == (0, 3)
    assert decode_action(5, 2, 4) == (1, 0)
    assert decode_action(8, 2, 4) == (1, 3)