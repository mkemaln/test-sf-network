"""Flow programmer wrapper that re-checks guardrails before every write.

The kill-switch (FR-8.1) blocks automated writes only and must take effect even
mid-install, so it is re-checked immediately before each PUT/DELETE. The unsafe
latch (FR-11.4) blocks all writes, automated or manual.
"""

from __future__ import annotations

from shn.env.odl_adapter import FlowRule, ODLUnsafeStateError


class WriteBlocked(RuntimeError):
    """Raised when a guardrail forbids a write."""


class FlowProgrammer:
    def __init__(self, adapter, guardrails) -> None:
        # ``adapter`` is either an object or a zero-arg callable returning it, so
        # the programmer can be built before Mininet constructs the adapter.
        self._adapter_source = adapter
        self.guardrails = guardrails

    @property
    def adapter(self):
        return self._adapter_source() if callable(self._adapter_source) else self._adapter_source

    def _guard(self, automated: bool) -> None:
        if self.guardrails.unsafe:
            raise WriteBlocked("controller is in an unsafe state")
        if automated and not self.guardrails.enabled:
            raise WriteBlocked("automated writes are disabled by the kill-switch")

    def _flow_path(self, rule: FlowRule) -> str:
        return (
            f"/rests/data/opendaylight-inventory:nodes/node={rule.node}"
            f"/flow-node-inventory:table=0/flow={rule.flow_id}"
        )

    def install_rules(
        self,
        new_rules: list[FlowRule],
        old_rules: list[FlowRule],
        verify: bool,
        timeout_s: float,
        *,
        automated: bool = True,
    ) -> None:
        installed: list[FlowRule] = []
        try:
            for rule in new_rules:
                self._guard(automated)
                self.adapter._request("PUT", self._flow_path(rule), rule.body)
                installed.append(rule)
            if verify:
                self.adapter._verify_installed(new_rules, timeout_s)
        except Exception as original_error:
            try:
                # Cleanup of a partially installed transaction must not itself be
                # blocked by the kill-switch, or we would latch an unsafe state
                # with half a path installed. The unsafe latch still applies.
                self.delete_rules(installed, automated=False)
            except Exception as rollback_error:
                raise ODLUnsafeStateError(
                    f"flow installation failed ({original_error}); rollback failed ({rollback_error})"
                ) from original_error
            raise
        # Old-path removal completes the transaction that was already accepted;
        # blocking it mid-way would leave overlapping rules behind.
        self.delete_rules(old_rules, automated=False)

    def delete_rules(self, rules: list[FlowRule], *, automated: bool = True) -> None:
        for rule in rules:
            self._guard(automated)
            self.adapter._request("DELETE", self._flow_path(rule))

    def get_installed_flow_ids(self, node: str) -> set[str]:
        return self.adapter.get_installed_flow_ids(node)

    def get_topology_links(self) -> set[frozenset[str]]:
        return self.adapter.get_topology_links()

    def get_port_stats(self) -> dict:
        return self.adapter.get_port_stats()