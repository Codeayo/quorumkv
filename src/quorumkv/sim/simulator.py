"""Deterministic simulation testing for the Raft core.

One seed fully determines a run: message delays, drops, duplicates,
reordering, network partitions, node crashes and restarts, client timing and
operation choice all come from a single ``random.Random(seed)``. When a run
fails, re-running the seed replays the exact same schedule, which is how
bugs found here get debugged (the technique FoundationDB and TigerBeetle use).

Each run checks:

* Election safety: at most one leader per term.
* State machine safety: every node applies the same entry at each index.
* Linearizability of every client operation, with Wing & Gong search.
* Convergence and liveness: after faults stop, the cluster elects a leader,
  serves a request and every replica ends with identical data.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..check.linearizability import CheckResult, Op, check_history
from ..kv.statemachine import KVStateMachine
from ..raft.node import Config, NotLeaderError, RaftNode
from ..raft.storage import MemoryStorage
from ..raft.types import Message, Role


class SafetyViolation(AssertionError):
    pass


@dataclass
class SimConfig:
    nodes: int = 5
    clients: int = 4
    steps: int = 2_000
    keys: int = 3
    drop_rate: float = 0.05
    dup_rate: float = 0.02
    max_delay: int = 3
    partition_rate: float = 0.004
    heal_rate: float = 0.02
    crash_rate: float = 0.002
    restart_rate: float = 0.03
    snapshot_every: int = 40
    op_rate: float = 0.3
    op_deadline: int = 60
    raft: Config = field(default_factory=Config)


NodeFactory = Callable[[int, list[int], MemoryStorage, Config, random.Random], RaftNode]


def default_factory(
    node_id: int, peers: list[int], storage: MemoryStorage, cfg: Config, rng: random.Random
) -> RaftNode:
    return RaftNode(node_id, peers, storage, cfg, rng)


@dataclass
class _Attempt:
    node: int
    index: int = 0
    term: int = 0
    read_id: int | None = None
    read_index: int | None = None
    started: int = 0


@dataclass
class _ClientOp:
    client: int
    kind: str
    key: str
    command: dict[str, Any] | None
    call: float
    deadline: int
    value: Any = None
    expected: Any = None
    attempt: _Attempt | None = None


@dataclass
class SimResult:
    seed: int
    ok: bool
    ops_completed: int
    ops_indeterminate: int
    leaders_elected: int
    messages_sent: int
    messages_dropped: int
    crashes: int
    partitions: int
    snapshots_installed: int
    check: CheckResult | None
    error: str | None = None
    commit_latency_steps: list[int] = field(default_factory=list)


class Simulation:
    def __init__(
        self, seed: int, cfg: SimConfig | None = None, factory: NodeFactory = default_factory
    ) -> None:
        self.seed = seed
        self.cfg = cfg or SimConfig()
        self.rng = random.Random(seed)
        self.factory = factory
        self.ids = list(range(1, self.cfg.nodes + 1))
        self.storage = {i: MemoryStorage() for i in self.ids}
        self.nodes: dict[int, RaftNode | None] = {}
        self.sms: dict[int, KVStateMachine] = {}
        for i in self.ids:
            self._start(i)
        self.now = 0
        self._clock = 0.0
        self._queue: list[tuple[int, int, Message]] = []
        self._qseq = 0
        self.group: dict[int, int] = {i: 0 for i in self.ids}
        self.leaders_by_term: dict[int, int] = {}
        self.applied_log: dict[int, tuple[int, str]] = {}
        self.history: list[Op] = []
        self.client_ops: dict[int, _ClientOp | None] = {c: None for c in range(self.cfg.clients)}
        self.client_seq: dict[int, int] = {c: 0 for c in range(self.cfg.clients)}
        self.leader_guess: dict[int, int] = {
            c: self.rng.choice(self.ids) for c in range(self.cfg.clients)
        }
        self._read_ids = 0
        self._waiting_reads: dict[tuple[int, int], int] = {}
        self.stats = {
            "sent": 0,
            "dropped": 0,
            "crashes": 0,
            "partitions": 0,
            "snapshots": 0,
            "completed": 0,
            "indeterminate": 0,
        }
        self.latencies: list[int] = []

    # --------------------------------------------------------------- lifecycle
    def _start(self, i: int) -> None:
        node = self.factory(
            i, self.ids, self.storage[i], self.cfg.raft, random.Random(self.rng.random())
        )
        self.nodes[i] = node
        self.sms[i] = KVStateMachine()

    def _crash(self, i: int) -> None:
        self.nodes[i] = None
        self.stats["crashes"] += 1

    def _time(self) -> float:
        self._clock += 1
        return self._clock

    # ---------------------------------------------------------------- network
    def _enqueue(self, m: Message) -> None:
        self.stats["sent"] += 1
        if self.rng.random() < self.cfg.drop_rate:
            self.stats["dropped"] += 1
            return
        copies = 2 if self.rng.random() < self.cfg.dup_rate else 1
        for _ in range(copies):
            at = self.now + self.rng.randint(1, self.cfg.max_delay)
            self._qseq += 1
            heapq.heappush(self._queue, (at, self._qseq, m))

    def _deliver_due(self) -> None:
        while self._queue and self._queue[0][0] <= self.now:
            _, _, m = heapq.heappop(self._queue)
            node = self.nodes.get(m.dst)
            if node is None or self.group[m.src] != self.group[m.dst]:
                continue
            node.step(m)

    def _faults(self) -> None:
        c, rng = self.cfg, self.rng
        if rng.random() < c.partition_rate:
            self.stats["partitions"] += 1
            k = rng.randint(1, len(self.ids) - 1)
            minority = set(rng.sample(self.ids, k))
            self.group = {i: (1 if i in minority else 0) for i in self.ids}
        elif rng.random() < c.heal_rate:
            self.group = {i: 0 for i in self.ids}
        for i in self.ids:
            if self.nodes[i] is not None and rng.random() < c.crash_rate:
                self._crash(i)
            elif self.nodes[i] is None and rng.random() < c.restart_rate:
                self._start(i)

    # --------------------------------------------------------------- processing
    def _process_ready(self) -> None:
        for i in self.ids:
            node = self.nodes[i]
            if node is None or not node.has_ready():
                continue
            rd = node.take_ready()
            sm = self.sms[i]
            if rd.snapshot is not None:
                sm.restore(rd.snapshot.data, rd.snapshot.index)
                self.stats["snapshots"] += 1
            for e in rd.committed:
                payload = json.dumps(e.command, sort_keys=True)
                prior = self.applied_log.setdefault(e.index, (e.term, payload))
                if prior != (e.term, payload):
                    raise SafetyViolation(
                        f"node {i} applied {(e.term, payload)} at index {e.index}, "
                        f"another node applied {prior}"
                    )
                result = sm.apply(e.index, e.command)
                self._on_applied(i, e.index, e.term, result)
            for rs in rd.read_states:
                self._waiting_reads[(i, rs.request_id)] = rs.index
            for m in rd.messages:
                self._enqueue(m)
            if node.applied - node.log.snapshot_index >= self.cfg.snapshot_every:
                node.compact(node.applied, sm.snapshot())

    def _check_leaders(self) -> None:
        for i in self.ids:
            node = self.nodes[i]
            if node is not None and node.role == Role.LEADER:
                prior = self.leaders_by_term.setdefault(node.term, i)
                if prior != i:
                    raise SafetyViolation(f"two leaders in term {node.term}: {prior} and {i}")

    # ------------------------------------------------------------------ clients
    def _new_op(self, c: int) -> _ClientOp:
        key = f"k{self.rng.randrange(self.cfg.keys)}"
        r = self.rng.random()
        self.client_seq[c] += 1
        seq = self.client_seq[c]
        base = {"key": key, "client": f"c{c}", "seq": seq}
        call = self._time()
        deadline = self.now + self.cfg.op_deadline
        if r < 0.4:
            return _ClientOp(c, "get", key, None, call, deadline)
        if r < 0.8:
            value = f"v{c}-{seq}"
            return _ClientOp(
                c, "put", key, {"op": "put", "value": value, **base}, call, deadline, value=value
            )
        expected = self.rng.choice(
            [None]
            + [
                f"v{x}-{s}"
                for x in range(self.cfg.clients)
                for s in range(max(1, seq - 3), seq + 1)
            ]
        )
        value = f"v{c}-{seq}"
        return _ClientOp(
            c,
            "cas",
            key,
            {"op": "cas", "expected": expected, "value": value, **base},
            call,
            deadline,
            value=value,
            expected=expected,
        )

    def _try(self, op: _ClientOp) -> None:
        """Send (or resend) the op to the node this client believes leads."""
        target = self.leader_guess[op.client]
        node = self.nodes[target]
        op.attempt = None
        if node is None:
            self.leader_guess[op.client] = self.rng.choice(self.ids)
            return
        try:
            if op.kind == "get":
                self._read_ids += 1
                node.read_index(self._read_ids)
                op.attempt = _Attempt(target, read_id=self._read_ids, started=self.now)
            else:
                assert op.command is not None
                index, term = node.propose(op.command)
                op.attempt = _Attempt(target, index=index, term=term, started=self.now)
        except NotLeaderError as e:
            hint = e.leader_id
            self.leader_guess[op.client] = hint if hint is not None else self.rng.choice(self.ids)

    def _complete(self, op: _ClientOp, output: Any) -> None:
        self.history.append(
            Op(
                op.client,
                op.call,
                self._time(),
                op.kind,
                op.key,
                value=op.value,
                expected=op.expected,
                output=output,
            )
        )
        if op.attempt is not None:
            self.latencies.append(self.now - op.attempt.started)
        self.client_ops[op.client] = None
        self.stats["completed"] += 1

    def _give_up(self, op: _ClientOp) -> None:
        self.history.append(
            Op(op.client, op.call, math.inf, op.kind, op.key, value=op.value, expected=op.expected)
        )
        self.client_ops[op.client] = None
        self.stats["indeterminate"] += 1

    def _on_applied(self, node_id: int, index: int, term: int, result: Any) -> None:
        for op in self.client_ops.values():
            if op is None or op.attempt is None or op.kind == "get":
                continue
            a = op.attempt
            if a.node != node_id or a.index != index:
                continue
            if a.term != term:
                op.attempt = None  # overwritten by another leader: retry
            elif op.kind == "put":
                self._complete(op, None)
            else:
                self._complete(op, bool(result["swapped"]))

    def _drive_clients(self, accept_new: bool) -> None:
        for c in range(self.cfg.clients):
            op = self.client_ops[c]
            if op is None:
                if accept_new and self.rng.random() < self.cfg.op_rate:
                    op = self._new_op(c)
                    self.client_ops[c] = op
                    self._try(op)
                continue
            if self.now > op.deadline:
                self._give_up(op)
                continue
            a = op.attempt
            if a is None:
                self._try(op)
                continue
            node = self.nodes[a.node]
            if node is None or self.now - a.started > self.cfg.op_deadline // 3:
                self.leader_guess[c] = self.rng.choice(self.ids)
                self._try(op)
                continue
            if op.kind == "get" and a.read_id is not None:
                ri = self._waiting_reads.pop((a.node, a.read_id), None)
                if ri is not None:
                    a.read_index = ri
                if a.read_index is not None and node.applied >= a.read_index:
                    self._complete(op, self.sms[a.node].get(op.key))

    # ---------------------------------------------------------------------- run
    def step(self, faults: bool = True, accept_new: bool = True) -> None:
        self.now += 1
        if faults:
            self._faults()
        self._deliver_due()
        for i in self.ids:
            node = self.nodes[i]
            if node is not None:
                node.tick()
        self._process_ready()
        self._check_leaders()
        self._drive_clients(accept_new)
        self._process_ready()

    def _converge(self) -> None:
        """Stop faults, bring everyone back and require the cluster to recover."""
        self.group = {i: 0 for i in self.ids}
        for i in self.ids:
            if self.nodes[i] is None:
                self._start(i)
        saved_drop, saved_dup = self.cfg.drop_rate, self.cfg.dup_rate
        self.cfg.drop_rate = self.cfg.dup_rate = 0.0
        try:
            for _ in range(self.cfg.op_deadline * 2):
                self.step(faults=False, accept_new=False)
            for c in range(self.cfg.clients):
                if self.client_ops[c] is not None:
                    self._give_up(self.client_ops[c])  # type: ignore[arg-type]
            # Liveness: one fresh write must succeed within a bounded time.
            self.client_seq[0] += 1
            self.client_ops[0] = op = _ClientOp(
                0,
                "put",
                "k0",
                {
                    "op": "put",
                    "key": "k0",
                    "value": "final",
                    "client": "c0",
                    "seq": self.client_seq[0],
                },
                self._time(),
                self.now + 400,
                value="final",
            )
            self._try(op)
            while self.client_ops[0] is not None:
                if self.now > op.deadline:
                    raise SafetyViolation("cluster failed to commit a write after faults stopped")
                self.step(faults=False, accept_new=False)
            for _ in range(self.cfg.raft.election_ticks * 4):
                self.step(faults=False, accept_new=False)
        finally:
            self.cfg.drop_rate, self.cfg.dup_rate = saved_drop, saved_dup
        datas = {i: json.dumps(self.sms[i].data, sort_keys=True) for i in self.ids}
        if len(set(datas.values())) != 1:
            raise SafetyViolation(f"replicas diverged after convergence: {datas}")

    def run(self) -> SimResult:
        error: str | None = None
        check: CheckResult | None = None
        try:
            for _ in range(self.cfg.steps):
                self.step()
            self._converge()
            check = check_history(self.history)
            if not check.ok:
                error = f"history is not linearizable (key {check.key})"
        except SafetyViolation as e:
            error = str(e)
        return SimResult(
            seed=self.seed,
            ok=error is None,
            ops_completed=self.stats["completed"],
            ops_indeterminate=self.stats["indeterminate"],
            leaders_elected=len(self.leaders_by_term),
            messages_sent=self.stats["sent"],
            messages_dropped=self.stats["dropped"],
            crashes=self.stats["crashes"],
            partitions=self.stats["partitions"],
            snapshots_installed=self.stats["snapshots"],
            check=check,
            error=error,
            commit_latency_steps=self.latencies,
        )


def run_seeds(
    seeds: range | list[int],
    cfg_factory: Callable[[], SimConfig] = SimConfig,
    factory: NodeFactory = default_factory,
) -> list[SimResult]:
    return [Simulation(s, cfg_factory(), factory).run() for s in seeds]
