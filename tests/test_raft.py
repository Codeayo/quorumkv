import pytest
from harness import Cluster

from quorumkv.raft.node import Config, NotLeaderError
from quorumkv.raft.types import MsgType, Role


def test_single_leader_is_elected_and_replicates():
    c = Cluster(3)
    leader = c.elect()
    c.put(leader, "a", "1")
    c.tick(3)
    assert all(c.sms[i].get("a") == "1" for i in c.ids)
    assert len(c.leaders()) == 1


def test_single_node_cluster_commits_alone():
    c = Cluster(1)
    leader = c.elect()
    c.put(leader, "a", "1")
    assert c.sms[1].get("a") == "1"


def test_followers_reject_proposals_with_leader_hint():
    c = Cluster(3)
    leader = c.elect()
    follower = next(i for i in c.ids if i != leader)
    with pytest.raises(NotLeaderError) as err:
        c.nodes[follower].propose({"op": "put", "key": "a", "value": "1"})
    assert err.value.leader_id == leader


def test_leader_crash_triggers_new_election_and_keeps_committed_data():
    c = Cluster(5)
    first = c.elect()
    c.put(first, "a", "1")
    c.crash(first)
    second = c.elect()
    assert second != first
    assert c.nodes[second].term > c.nodes[first].term
    c.put(second, "b", "2")
    c.restart(first)
    c.tick(30)
    assert c.sms[first].get("a") == "1" and c.sms[first].get("b") == "2"


def test_minority_partition_cannot_commit():
    c = Cluster(5)
    leader = c.elect()
    c.isolate(leader)
    index, _term = c.nodes[leader].propose({"op": "put", "key": "x", "value": "lost"})
    c.flush()
    assert c.nodes[leader].commit_index < index


def test_divergent_uncommitted_entries_are_overwritten():
    c = Cluster(3)
    old = c.elect()
    c.isolate(old)
    c.nodes[old].propose({"op": "put", "key": "k", "value": "orphan"})
    c.flush()
    new = c.elect()
    while new == old:  # the isolated node still thinks it leads
        new = c.elect()
    c.put(new, "k", "winner")
    c.heal()
    c.tick(40)
    assert all(c.sms[i].get("k") == "winner" for i in c.ids)


def test_prevote_stops_a_rejoining_node_from_disrupting_the_leader():
    c = Cluster(3, Config(pre_vote=True, check_quorum=True))
    leader = c.elect()
    term = c.nodes[leader].term
    straggler = next(i for i in c.ids if i != leader)
    c.isolate(straggler)
    c.tick(60)  # the straggler times out repeatedly but never wins pre-votes
    c.heal()
    c.tick(10)
    assert c.nodes[leader].role == Role.LEADER
    assert c.nodes[leader].term == term


def test_without_prevote_a_rejoining_node_forces_a_new_term():
    c = Cluster(3, Config(pre_vote=False, check_quorum=False))
    leader = c.elect()
    term = c.nodes[leader].term
    straggler = next(i for i in c.ids if i != leader)
    c.isolate(straggler)
    c.tick(60)
    c.heal()
    c.tick(30)
    assert max(c.nodes[i].term for i in c.ids) > term


def test_check_quorum_makes_an_isolated_leader_step_down():
    c = Cluster(3, Config(check_quorum=True))
    leader = c.elect()
    c.isolate(leader)
    c.tick(c.cfg.election_ticks * 2 + 1)
    assert c.nodes[leader].role != Role.LEADER


def test_read_index_needs_a_quorum_of_heartbeat_acks():
    c = Cluster(3)
    leader = c.elect()
    c.put(leader, "a", "1")
    c.nodes[leader].read_index(42)
    c.flush()
    assert [r.request_id for r in c.reads[leader]] == [42]

    c.isolate(leader)
    c.nodes[leader].read_index(43)
    c.flush()
    assert all(r.request_id != 43 for r in c.reads[leader])


def test_leader_never_commits_old_term_entries_by_counting_replicas():
    """Raft paper Figure 8: an old-term entry on a majority is not yet safe.

    Node 1 leads term 1, writes an entry that reaches only node 2, then dies.
    Node 2 wins term 2 (after node 1 returns) and gets the term-1 entry onto a
    majority. Counting replicas would commit it, but a later leader could
    still erase it, so the rule is: commit only through a current-term entry.
    """
    c = Cluster(3, Config(pre_vote=False, check_quorum=False))
    n1 = c.elect()
    others = [i for i in c.ids if i != n1]
    n2, n3 = others
    # Entry reaches n2 only.
    idx, _ = c.nodes[n1].propose({"op": "put", "key": "f8", "value": "old"})
    c.flush(drop=lambda m: m.dst == n3 and m.type == MsgType.APPEND)
    assert c.nodes[n2].log.term_at(idx) == c.nodes[n1].term
    c.crash(n1)
    # n2 becomes leader; stop it from appending its own no-op so only the
    # old-term entry gets replicated, exactly the Figure 8 (c) situation.
    node2 = c.nodes[n2]
    node2._campaign(pre=False)
    c.flush(drop=lambda m: m.type == MsgType.APPEND)
    assert node2.role == Role.LEADER
    node2.log.truncate_from(node2.log.last_index)  # drop the no-op
    node2.storage.truncate_from(node2.storage.load().entries[-1].index)
    node2.progress[n3].next_index = idx
    node2._send_append(n3)
    c.flush()
    assert c.nodes[n3].log.term_at(idx) == c.nodes[n1].term  # on a majority now
    assert node2.commit_index < idx  # ...and still correctly not committed


def test_conflict_hint_skips_a_whole_term_per_round_trip():
    c = Cluster(3, Config(pre_vote=False, check_quorum=False))
    old = c.elect()
    c.isolate(old)
    for i in range(30):  # a long uncommitted tail on the deposed leader
        c.nodes[old].propose({"op": "put", "key": f"x{i}", "value": "orphan"})
    c.flush()
    new = next(i for i in c.ids if i != old)
    c.campaign(new)
    assert c.nodes[new].role == Role.LEADER
    for i in range(3):
        c.put(new, f"y{i}", "kept")

    rejects = []
    c.heal()
    c.nodes[new]._broadcast_append()
    c.flush(
        drop=lambda m: (
            rejects.append(m) is not None if m.type == MsgType.APPEND_RESP and m.reject else False
        )
    )
    # Without the hint this would take ~30 round trips (one per entry).
    assert len(rejects) <= 2
    assert c.nodes[old].log.last_index == c.nodes[new].log.last_index
    assert c.nodes[old].log.last_term == c.nodes[new].term


def test_snapshot_is_installed_on_a_lagging_follower():
    c = Cluster(3)
    leader = c.elect()
    lagger = next(i for i in c.ids if i != leader)
    c.crash(lagger)
    for i in range(30):
        c.put(leader, f"k{i}", str(i))
    node = c.nodes[leader]
    node.compact(node.applied, c.sms[leader].snapshot())
    assert node.log.snapshot_index > 0
    c.restart(lagger)
    c.tick(20)
    assert c.nodes[lagger].log.snapshot_index == node.log.snapshot_index
    assert c.sms[lagger].data == c.sms[leader].data


def test_restart_recovers_term_vote_and_log_from_storage():
    c = Cluster(3)
    leader = c.elect()
    c.put(leader, "a", "1")
    term = c.nodes[leader].term
    for i in c.ids:
        c.crash(i)
    for i in c.ids:
        c.restart(i)
        assert c.nodes[i].term == term
    leader = c.elect()
    c.tick(5)
    assert all(c.sms[i].get("a") == "1" for i in c.ids)
