"""Deterministic simulation runs, plus proof the simulator catches real bugs.

A test suite that only ever passes proves little. The second half plants
classic Raft bugs and asserts the simulator flags them.
"""

import os

import pytest

from quorumkv.raft.node import Config, NotLeaderError, RaftNode
from quorumkv.raft.types import ReadState, Role
from quorumkv.sim.simulator import SimConfig, Simulation

SEEDS = int(os.environ.get("QKV_SIM_SEEDS", "40"))


@pytest.mark.parametrize("seed", range(SEEDS))
def test_simulation_seed_is_safe_and_linearizable(seed):
    result = Simulation(seed).run()
    assert result.ok, f"seed {seed}: {result.error}"
    assert result.ops_completed > 100


def test_same_seed_replays_identically():
    a, b = Simulation(7).run(), Simulation(7).run()
    assert (a.ops_completed, a.messages_sent, a.leaders_elected) == (
        b.ops_completed,
        b.messages_sent,
        b.leaders_elected,
    )


def test_harsh_faults_three_nodes():
    cfg = SimConfig(
        nodes=3, drop_rate=0.2, crash_rate=0.01, restart_rate=0.1, partition_rate=0.02, steps=1500
    )
    for seed in range(10):
        r = Simulation(seed, cfg).run()
        assert r.ok, f"seed {seed}: {r.error}"


# ------------------------------------------------------- planted bugs
class StaleReadNode(RaftNode):
    """Serves reads from the leader's local state without confirming leadership."""

    def read_index(self, request_id: int) -> None:
        if self.role != Role.LEADER:
            raise NotLeaderError(self.leader_id)
        self._read_states.append(ReadState(request_id, self.commit_index))


class VoteIgnoresLogNode(RaftNode):
    """Grants votes without the section 5.4.1 up-to-date check."""

    def _on_vote_request(self, m):
        real = self.log.is_up_to_date
        self.log.is_up_to_date = lambda _i, _t: True  # type: ignore[method-assign]
        try:
            super()._on_vote_request(m)
        finally:
            self.log.is_up_to_date = real  # type: ignore[method-assign]


def _bug_cfg() -> SimConfig:
    cfg = SimConfig()
    cfg.raft = Config(pre_vote=False, check_quorum=False)
    return cfg


@pytest.mark.parametrize("bug", [StaleReadNode, VoteIgnoresLogNode])
def test_simulator_catches_planted_bug(bug):
    failures = 0
    for seed in range(30):
        r = Simulation(seed, _bug_cfg(), lambda i, p, s, c, rng: bug(i, p, s, c, rng)).run()
        failures += not r.ok
    assert failures > 0, f"{bug.__name__} went undetected in 30 seeds"
