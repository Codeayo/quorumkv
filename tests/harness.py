"""A tiny synchronous network for scripting exact Raft scenarios in tests."""

from __future__ import annotations

import random
from collections.abc import Callable

from quorumkv.kv.statemachine import KVStateMachine
from quorumkv.raft.node import Config, RaftNode
from quorumkv.raft.storage import MemoryStorage
from quorumkv.raft.types import Message, ReadState, Role


class Cluster:
    def __init__(
        self,
        n: int = 3,
        cfg: Config | None = None,
        seed: int = 1,
        node_cls: type[RaftNode] = RaftNode,
    ) -> None:
        self.ids = list(range(1, n + 1))
        self.cfg = cfg or Config()
        self.node_cls = node_cls
        self.storage = {i: MemoryStorage() for i in self.ids}
        self.rng = random.Random(seed)
        self.nodes: dict[int, RaftNode] = {}
        self.sms: dict[int, KVStateMachine] = {}
        self.down: set[int] = set()
        self.cut: set[frozenset[int]] = set()
        self.reads: dict[int, list[ReadState]] = {i: [] for i in self.ids}
        for i in self.ids:
            self.restart(i)

    def restart(self, i: int) -> None:
        self.nodes[i] = self.node_cls(
            i, self.ids, self.storage[i], self.cfg, random.Random(self.rng.random())
        )
        self.sms[i] = KVStateMachine()
        self.down.discard(i)

    def crash(self, i: int) -> None:
        self.down.add(i)

    def isolate(self, i: int) -> None:
        for j in self.ids:
            if j != i:
                self.cut.add(frozenset((i, j)))

    def heal(self) -> None:
        self.cut.clear()

    def _blocked(self, m: Message) -> bool:
        return m.dst in self.down or frozenset((m.src, m.dst)) in self.cut

    def flush(self, drop: Callable[[Message], bool] = lambda m: False, rounds: int = 200) -> None:
        """Deliver messages until the network is quiet."""
        for _ in range(rounds):
            pending: list[Message] = []
            for i in self.ids:
                if i in self.down:
                    continue
                node = self.nodes[i]
                rd = node.take_ready()
                if rd.snapshot is not None:
                    self.sms[i].restore(rd.snapshot.data, rd.snapshot.index)
                for e in rd.committed:
                    self.sms[i].apply(e.index, e.command)
                self.reads[i].extend(rd.read_states)
                pending.extend(rd.messages)
            if not pending:
                return
            for m in pending:
                if not self._blocked(m) and not drop(m):
                    self.nodes[m.dst].step(m)
        raise AssertionError("network never went quiet")

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            for i in self.ids:
                if i not in self.down:
                    self.nodes[i].tick()
            self.flush()

    def leaders(self) -> list[int]:
        return [i for i in self.ids if i not in self.down and self.nodes[i].role == Role.LEADER]

    def elect(self, max_ticks: int = 200) -> int:
        for _ in range(max_ticks):
            self.tick()
            live = self.leaders()
            if len(live) == 1:
                return live[0]
        raise AssertionError("no leader elected")

    def campaign(self, i: int) -> None:
        """Force node i to start an election right now."""
        node = self.nodes[i]
        node._campaign(pre=node.cfg.pre_vote)
        self.flush()

    def put(self, leader: int, key: str, value: str) -> tuple[int, int]:
        idx = self.nodes[leader].propose({"op": "put", "key": key, "value": value})
        self.flush()
        return idx
