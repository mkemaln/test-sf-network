import copy

from harness.settings import check_model_compat, check_topology, expected_action_size, expected_observation_size
from shn.config import load_topology, load_training, topology_fingerprint


def test_current_topology_is_compatible():
    topology = load_topology()
    training = load_training()
    assert check_topology(topology, training) == []
    assert expected_observation_size(topology, 4) == 41
    assert expected_action_size(topology, 4) == 9


def test_missing_link_is_reported():
    topology = copy.deepcopy(load_topology())
    topology["links"] = topology["links"][:-1]
    problems = check_topology(topology, load_training())
    assert any("expected 9 links" in problem for problem in problems)


def test_model_space_mismatch_is_reported():
    topology = load_topology()
    training = load_training()
    assert check_model_compat((41,), 9, topology, training) == []
    problems = check_model_compat((40,), 8, topology, training)
    assert any("observation shape" in problem for problem in problems)
    assert any("action count" in problem for problem in problems)


def test_topology_fingerprint_is_stable_and_sensitive():
    topology = load_topology()
    assert topology_fingerprint(topology) == topology_fingerprint(copy.deepcopy(topology))
    changed = copy.deepcopy(topology)
    changed["links"][0]["delay_ms"] = 99
    assert topology_fingerprint(topology) != topology_fingerprint(changed)