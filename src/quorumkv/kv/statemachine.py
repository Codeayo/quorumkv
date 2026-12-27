"""The replicated key-value state machine.

Commands are plain dicts so they serialize straight into the Raft log:

    {"op": "put", "key": "k", "value": "v", "client": "c1", "seq": 7}
    {"op": "delete", "key": "k", ...}
    {"op": "cas", "key": "k", "expected": "old", "value": "new", ...}

Client sessions (Raft dissertation section 6.3) give exactly-once semantics:
a client numbers its requests, and if a retried request was already applied
the cached result is returned instead of applying it twice.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class KVStateMachine:
    data: dict[str, str] = field(default_factory=dict)
    # client id -> (last applied seq, result of that request)
    sessions: dict[str, tuple[int, Any]] = field(default_factory=dict)
    applied_index: int = 0

    def apply(self, index: int, command: dict[str, Any] | None) -> Any:
        if index <= self.applied_index:
            raise ValueError(f"entry {index} applied twice")
        self.applied_index = index
        if command is None:  # leader no-op
            return None
        client, seq = command.get("client"), command.get("seq")
        if client is not None and seq is not None:
            last = self.sessions.get(client)
            if last is not None and seq <= last[0]:
                return last[1]
        result = self._execute(command)
        if client is not None and seq is not None:
            self.sessions[client] = (seq, result)
        return result

    def _execute(self, c: dict[str, Any]) -> Any:
        op, key = c["op"], c["key"]
        if op == "put":
            self.data[key] = c["value"]
            return {"ok": True}
        if op == "delete":
            existed = self.data.pop(key, None) is not None
            return {"ok": True, "existed": existed}
        if op == "cas":
            current = self.data.get(key)
            if current == c.get("expected"):
                if c["value"] is None:
                    self.data.pop(key, None)
                else:
                    self.data[key] = c["value"]
                return {"ok": True, "swapped": True}
            return {"ok": True, "swapped": False, "current": current}
        raise ValueError(f"unknown op {op!r}")

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def snapshot(self) -> dict[str, Any]:
        return {
            "data": copy.deepcopy(self.data),
            "sessions": {k: [s, r] for k, (s, r) in self.sessions.items()},
            "applied_index": self.applied_index,
        }

    def restore(self, snap: dict[str, Any] | None, index: int) -> None:
        snap = snap or {}
        self.data = dict(snap.get("data", {}))
        self.sessions = {k: (v[0], v[1]) for k, v in snap.get("sessions", {}).items()}
        self.applied_index = index
