"""Canonical OpenFlow rule construction shared by the training env and the harness.

Both the Gymnasium environment and the runtime harness must program flows
identically, otherwise the policy sees a network it was not trained on. Keep
this module dependency-free so it can be unit tested without Mininet or ODL.
"""

from __future__ import annotations

from typing import Callable

from shn.candidates import CandidatePath
from shn.env.odl_adapter import FlowRule


def flow_body(flow_id: str, priority: int, source_mac: str, destination_mac: str, output_port: int) -> dict:
    return {
        "flow": {
            "id": flow_id,
            "table_id": 0,
            "priority": priority,
            "idle-timeout": 0,
            "hard-timeout": 0,
            "match": {
                "ethernet-match": {
                    "ethernet-source": {"address": source_mac},
                    "ethernet-destination": {"address": destination_mac},
                }
            },
            "instructions": {
                "instruction": [
                    {
                        "order": 0,
                        "apply-actions": {
                            "action": [
                                {
                                    "order": 0,
                                    "output-action": {
                                        "output-node-connector": str(output_port),
                                        "max-length": 65535,
                                    },
                                }
                            ]
                        },
                    }
                ]
            },
        }
    }


def path_rules(
    demand: dict,
    path: CandidatePath,
    priority: int,
    mac_map: dict[str, str],
    dpid_map: dict[str, str],
    port_lookup: Callable[[str, str], int],
) -> list[FlowRule]:
    """Build forward and reverse rules for one Demand along a Candidate Path.

    ``port_lookup(switch, neighbor)`` returns the egress port number on
    ``switch`` toward ``neighbor``. ``dpid_map`` maps a Mininet switch name to its
    ODL node id (``openflow:<dpid>``).
    """

    source_mac = mac_map[demand["src"]]
    destination_mac = mac_map[demand["dst"]]
    rules: list[FlowRule] = []
    switches = path.switches
    for index, switch in enumerate(switches):
        next_hop = switches[index + 1] if index + 1 < len(switches) else demand["dst"]
        output_port = port_lookup(switch, next_hop)
        node = dpid_map[switch]
        rules.append(
            FlowRule(
                node,
                f"{demand['id']}-p{path.index}-f",
                flow_body(
                    f"{demand['id']}-p{path.index}-f",
                    priority,
                    source_mac,
                    destination_mac,
                    output_port,
                ),
            )
        )
    for index in reversed(range(len(switches))):
        switch = switches[index]
        next_hop = switches[index - 1] if index > 0 else demand["src"]
        output_port = port_lookup(switch, next_hop)
        node = dpid_map[switch]
        rules.append(
            FlowRule(
                node,
                f"{demand['id']}-p{path.index}-r",
                flow_body(
                    f"{demand['id']}-p{path.index}-r",
                    priority,
                    destination_mac,
                    source_mac,
                    output_port,
                ),
            )
        )
    return rules


def lldp_rules(nodes: list[str]) -> list[FlowRule]:
    """Rules that punt LLDP to the controller on every switch (topology discovery)."""

    body = {
        "flow": {
            "id": "lldp-to-controller",
            "table_id": 0,
            "priority": 100,
            "idle-timeout": 0,
            "hard-timeout": 0,
            "match": {"ethernet-match": {"ethernet-type": {"type": 35020}}},
            "instructions": {
                "instruction": [
                    {
                        "order": 0,
                        "apply-actions": {
                            "action": [
                                {
                                    "order": 0,
                                    "output-action": {
                                        "output-node-connector": "CONTROLLER",
                                        "max-length": 65535,
                                    },
                                }
                            ]
                        },
                    }
                ]
            },
        }
    }
    return [FlowRule(node, "lldp-to-controller", body) for node in nodes]
