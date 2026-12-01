from functools import partial

from mininet.link import TCLink
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo


class MeshTopo(Topo):
    def build(self, topology: dict) -> None:
        for switch in topology["switches"]:
            self.addSwitch(switch)
        for host in topology["hosts"]:
            self.addHost(host["name"])
        for link in topology["links"]:
            self.addLink(
                link["a"],
                link["b"],
                cls=TCLink,
                bw=float(link["bw_mbps"]),
                delay=f"{link['delay_ms']}ms",
            )
        for host in topology["hosts"]:
            self.addLink(host["name"], host["switch"])


def make_network(topology: dict) -> Mininet:
    """Construct the Mininet object without starting it.

    Returning an unstarted object lets the caller retain a handle and clean up
    if ``start()`` fails part-way (otherwise the partially built network leaks
    and the next start dies with ``RTNETLINK: File exists``).
    """

    return Mininet(
        topo=MeshTopo(topology),
        controller=partial(RemoteController, ip="127.0.0.1", port=6653),
        switch=partial(OVSSwitch, protocols="OpenFlow13"),
        link=TCLink,
        autoSetMacs=True,
        autoStaticArp=True,
    )


def cleanup_network() -> None:
    """Remove stale Mininet state (the ``mn -c`` equivalent).

    This is global: it removes leftover OVS bridges, veth pairs, and network
    namespaces from previous crashed runs. Run it before every build so a hard
    kill never poisons the next session.
    """

    from mininet.clean import cleanup

    cleanup()


def build_network(topology: dict) -> Mininet:
    network = make_network(topology)
    network.start()
    return network