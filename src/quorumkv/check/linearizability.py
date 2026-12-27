"""Linearizability checker for a key-value history.

Implements the Wing & Gong search with Lowe's memoisation (the approach used
by Knossos and Porcupine). A history is split per key first: linearizability
is compositional (Herlihy & Wing), so each key is checked on its own, which
keeps the search small.

An operation whose outcome is unknown (the client timed out) gets
``ret = inf``. Such an op may be linearized at any point after its call,
including "after everything", which is the same as never taking effect.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Op:
    client: int
    call: float
    ret: float  # math.inf when the outcome is unknown
    kind: str  # "get" | "put" | "cas" | "delete"
    key: str
    value: Any = None  # put value / cas new value
    expected: Any = None  # cas expected value
    output: Any = None  # get: value read; cas: swapped bool; None if unknown

    @property
    def indeterminate(self) -> bool:
        return math.isinf(self.ret)


def _step(state: Any, op: Op) -> tuple[bool, Any]:
    """Register model. Returns (op is legal here, next state)."""
    if op.kind == "get":
        return op.output == state, state
    if op.kind == "put":
        return True, op.value
    if op.kind == "delete":
        return True, None
    if op.kind == "cas":
        swapped = state == op.expected
        if op.indeterminate:
            return True, (op.value if swapped else state)
        if op.output is not swapped:
            return False, state
        return True, (op.value if swapped else state)
    raise ValueError(op.kind)


@dataclass
class CheckResult:
    ok: bool
    key: str | None = None
    ops_checked: int = 0
    states_explored: int = 0


def check_key(ops: list[Op], initial: Any = None, max_states: int = 5_000_000) -> tuple[bool, int]:
    """Is this single-key history linearizable? Returns (ok, states explored)."""
    # Unknown reads have no effect and constrain nothing: drop them.
    ops = sorted(
        (o for o in ops if not (o.kind == "get" and o.indeterminate)), key=lambda o: o.call
    )
    n = len(ops)
    if n == 0:
        return True, 0
    full = (1 << n) - 1
    seen: set[tuple[int, Any]] = set()
    # Depth-first search over (set of linearized ops, register value).
    stack: list[tuple[int, Any]] = [(0, initial)]
    explored = 0
    while stack:
        done, state = stack.pop()
        if done == full:
            return True, explored
        explored += 1
        if explored > max_states:
            raise RuntimeError("linearizability search exceeded its budget")
        # An op can go next only if no pending op returned before it was called.
        min_ret = min(ops[i].ret for i in range(n) if not done >> i & 1)
        for i in range(n):
            if done >> i & 1:
                continue
            op = ops[i]
            if op.call > min_ret:
                break  # sorted by call time: nothing later is eligible either
            legal, nxt = _step(state, op)
            if not legal:
                continue
            key = (done | (1 << i), nxt)
            if key not in seen:
                seen.add(key)
                stack.append(key)
    return False, explored


def check_history(ops: Iterable[Op]) -> CheckResult:
    by_key: dict[str, list[Op]] = defaultdict(list)
    for o in ops:
        by_key[o.key].append(o)
    total_states = 0
    total_ops = 0
    for key, key_ops in sorted(by_key.items()):
        ok, explored = check_key(key_ops)
        total_states += explored
        total_ops += len(key_ops)
        if not ok:
            return CheckResult(False, key, total_ops, total_states)
    return CheckResult(True, None, total_ops, total_states)
