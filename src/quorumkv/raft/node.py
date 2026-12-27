"""A deterministic Raft state machine with no I/O of its own.

The node never touches the network or a clock. It is driven by three inputs:

* ``tick()``: one unit of logical time has passed,
* ``step(message)``: a message arrived from a peer,
* ``propose(command)`` / ``read_index(id)``: a client request,

and it produces a :class:`Ready` batch (messages to send, entries to apply,
reads that are now safe). Durable state is written through ``Storage`` before
any message that depends on it is emitted. Keeping the core pure is what makes
the simulator in ``quorumkv.sim`` able to replay any failure from a seed.

Implemented from the Raft paper (Ongaro & Ousterhout, 2014) and the
dissertation (Ongaro, 2014): leader election with randomized timeouts,
PreVote and CheckQuorum (dissertation 9.6), log replication with the
conflict-term optimisation, the current-term commit rule (Figure 8),
snapshots with InstallSnapshot, and ReadIndex linearizable reads (6.4).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from .log import RaftLog
from .storage import Storage
from .types import Entry, HardState, Message, MsgType, ReadState, Ready, Role, Snapshot


class NotLeaderError(Exception):
    def __init__(self, leader_id: int | None) -> None:
        super().__init__(f"not the leader (leader hint: {leader_id})")
        self.leader_id = leader_id


@dataclass
class Progress:
    """Leader's view of one follower."""

    next_index: int
    match_index: int = 0
    recent_active: bool = False


@dataclass
class _PendingRead:
    index: int
    acks: set[int]


@dataclass(frozen=True)
class Config:
    election_ticks: int = 10
    heartbeat_ticks: int = 2
    max_entries_per_msg: int = 64
    pre_vote: bool = True
    check_quorum: bool = True


class RaftNode:
    def __init__(
        self,
        node_id: int,
        peers: list[int],
        storage: Storage,
        config: Config | None = None,
        rng: random.Random | None = None,
    ) -> None:
        if node_id not in peers:
            raise ValueError("peers must include this node's id")
        self.id = node_id
        self.peers = sorted(peers)
        self.storage = storage
        self.cfg = config or Config()
        self.rng = rng or random.Random()

        state = storage.load()
        self.term = state.hardstate.term
        self.voted_for = state.hardstate.voted_for
        snap = state.snapshot
        self.log = RaftLog(snap.index, snap.term, state.entries)
        # Commit index is volatile: it is relearned from the leader after a restart.
        self.commit_index = snap.index
        self.applied = snap.index

        self.role = Role.FOLLOWER
        self.leader_id: int | None = None
        self._votes: dict[int, bool] = {}
        self._election_elapsed = 0
        self._heartbeat_elapsed = 0
        self._randomized_timeout = self._new_timeout()
        self.progress: dict[int, Progress] = {}
        self._pending_reads: dict[int, _PendingRead] = {}

        self._msgs: list[Message] = []
        self._read_states: list[ReadState] = []
        self._pending_snapshot: Snapshot | None = snap if snap.index > 0 else None

    # ------------------------------------------------------------------ helpers
    @property
    def quorum(self) -> int:
        return len(self.peers) // 2 + 1

    def _others(self) -> list[int]:
        return [p for p in self.peers if p != self.id]

    def _new_timeout(self) -> int:
        e = self.cfg.election_ticks
        return e + self.rng.randrange(e)

    def _persist_hardstate(self) -> None:
        self.storage.save_hardstate(HardState(self.term, self.voted_for))

    def _send(self, m: Message) -> None:
        self._msgs.append(m)

    def _reset_timers(self) -> None:
        self._election_elapsed = 0
        self._heartbeat_elapsed = 0
        self._randomized_timeout = self._new_timeout()

    # -------------------------------------------------------------- role changes
    def _become_follower(self, term: int, leader_id: int | None) -> None:
        if term > self.term:
            self.term = term
            self.voted_for = None
            self._persist_hardstate()
        self.role = Role.FOLLOWER
        self.leader_id = leader_id
        self._pending_reads.clear()
        self._reset_timers()

    def _campaign(self, pre: bool) -> None:
        self._reset_timers()
        self.leader_id = None
        self._votes = {self.id: True}
        if pre:
            self.role = Role.PRECANDIDATE
            mtype, term = MsgType.PREVOTE, self.term + 1
        else:
            self.role = Role.CANDIDATE
            self.term += 1
            self.voted_for = self.id
            self._persist_hardstate()
            mtype, term = MsgType.VOTE, self.term
        if self._tally() is True:
            self._won_election(pre)
            return
        for p in self._others():
            self._send(
                Message(
                    mtype, self.id, p, term, index=self.log.last_index, log_term=self.log.last_term
                )
            )

    def _tally(self) -> bool | None:
        granted = sum(1 for v in self._votes.values() if v)
        rejected = len(self._votes) - granted
        if granted >= self.quorum:
            return True
        if rejected >= self.quorum:
            return False
        return None

    def _won_election(self, pre: bool) -> None:
        if pre:
            self._campaign(pre=False)
        else:
            self._become_leader()

    def _become_leader(self) -> None:
        self.role = Role.LEADER
        self.leader_id = self.id
        self._reset_timers()
        nxt = self.log.last_index + 1
        self.progress = {p: Progress(next_index=nxt) for p in self._others()}
        self._pending_reads.clear()
        # A no-op in the new term lets the leader commit entries from earlier
        # terms (Figure 8) and is required before serving ReadIndex reads.
        self._append_local([Entry(self.term, self.log.last_index + 1, None)])
        self._broadcast_append()

    # ------------------------------------------------------------------- inputs
    def tick(self) -> None:
        self._election_elapsed += 1
        if self.role == Role.LEADER:
            self._heartbeat_elapsed += 1
            if self._heartbeat_elapsed >= self.cfg.heartbeat_ticks:
                self._heartbeat_elapsed = 0
                self._broadcast_append()
            if self._election_elapsed >= self.cfg.election_ticks:
                self._election_elapsed = 0
                if self.cfg.check_quorum and not self._quorum_active():
                    # We may be on the minority side of a partition: stop
                    # acting as leader so ReadIndex can't serve stale data.
                    self._become_follower(self.term, None)
        elif self._election_elapsed >= self._randomized_timeout:
            self._campaign(pre=self.cfg.pre_vote)

    def _quorum_active(self) -> bool:
        active = 1 + sum(1 for pr in self.progress.values() if pr.recent_active)
        for pr in self.progress.values():
            pr.recent_active = False
        return active >= self.quorum

    def propose(self, command: dict[str, Any]) -> tuple[int, int]:
        """Append a client command. Returns ``(index, term)`` to wait on.

        The command is committed once an entry with that exact index *and*
        term is applied; if a different term shows up at that index the
        proposal was lost in a leader change and the client should retry.
        """
        if self.role != Role.LEADER:
            raise NotLeaderError(self.leader_id)
        entry = Entry(self.term, self.log.last_index + 1, command)
        self._append_local([entry])
        self._broadcast_append()
        return entry.index, entry.term

    def read_index(self, request_id: int) -> None:
        """Start a linearizable read; a ReadState arrives in a later Ready."""
        if self.role != Role.LEADER:
            raise NotLeaderError(self.leader_id)
        if self.log.term_at(self.commit_index) != self.term:
            # Until our no-op commits we don't know the true commit index.
            raise NotLeaderError(self.id)
        pending = _PendingRead(self.commit_index, {self.id})
        if len(pending.acks) >= self.quorum:
            self._read_states.append(ReadState(request_id, pending.index))
            return
        self._pending_reads[request_id] = pending
        for p in self._others():
            self._send_append(p, context=request_id)

    def step(self, m: Message) -> None:
        if m.dst != self.id:
            return
        if m.term > self.term:
            if m.type in (MsgType.VOTE, MsgType.PREVOTE) and self._in_lease():
                # A live leader exists; ignore disruptive candidates (9.6).
                return
            if m.type == MsgType.PREVOTE or (m.type == MsgType.PREVOTE_RESP and not m.reject):
                pass  # pre-votes use a future term without anyone adopting it
            else:
                leader = m.src if m.type in (MsgType.APPEND, MsgType.SNAPSHOT) else None
                self._become_follower(m.term, leader)
        elif m.term < self.term:
            if m.type in (MsgType.APPEND, MsgType.SNAPSHOT):
                # Tell a stale leader about the newer term so it steps down.
                self._send(Message(MsgType.APPEND_RESP, self.id, m.src, self.term, reject=True))
            elif m.type == MsgType.PREVOTE:
                self._send(Message(MsgType.PREVOTE_RESP, self.id, m.src, self.term, reject=True))
            elif m.type == MsgType.VOTE:
                self._send(Message(MsgType.VOTE_RESP, self.id, m.src, self.term, reject=True))
            return

        handler = {
            MsgType.PREVOTE: self._on_vote_request,
            MsgType.VOTE: self._on_vote_request,
            MsgType.PREVOTE_RESP: self._on_vote_response,
            MsgType.VOTE_RESP: self._on_vote_response,
            MsgType.APPEND: self._on_append,
            MsgType.SNAPSHOT: self._on_snapshot,
            MsgType.APPEND_RESP: self._on_append_response,
        }[m.type]
        handler(m)

    def _in_lease(self) -> bool:
        return (
            self.cfg.check_quorum
            and self.leader_id is not None
            and self._election_elapsed < self.cfg.election_ticks
        )

    # ------------------------------------------------------------------- voting
    def _on_vote_request(self, m: Message) -> None:
        up_to_date = self.log.is_up_to_date(m.index, m.log_term)
        if m.type == MsgType.PREVOTE:
            grant = up_to_date and m.term > self.term
            self._send(
                Message(
                    MsgType.PREVOTE_RESP,
                    self.id,
                    m.src,
                    m.term if grant else self.term,
                    reject=not grant,
                )
            )
            return
        can_vote = self.voted_for == m.src or (self.voted_for is None and self.leader_id is None)
        grant = can_vote and up_to_date
        if grant:
            self.voted_for = m.src
            self._persist_hardstate()
            self._election_elapsed = 0
        self._send(Message(MsgType.VOTE_RESP, self.id, m.src, self.term, reject=not grant))

    def _on_vote_response(self, m: Message) -> None:
        pre = m.type == MsgType.PREVOTE_RESP
        if self.role != (Role.PRECANDIDATE if pre else Role.CANDIDATE):
            return
        self._votes[m.src] = not m.reject
        result = self._tally()
        if result is True:
            self._won_election(pre)
        elif result is False:
            self._become_follower(self.term, None)

    # -------------------------------------------------------------- replication
    def _append_local(self, entries: list[Entry]) -> None:
        self.log.append(entries)
        self.storage.append(entries)
        self._maybe_commit()

    def _broadcast_append(self) -> None:
        for p in self._others():
            self._send_append(p)

    def _send_append(self, peer: int, context: int | None = None) -> None:
        pr = self.progress[peer]
        prev = pr.next_index - 1
        prev_term = self.log.term_at(prev)
        if prev_term is None:
            # Follower needs entries we already compacted: ship the snapshot.
            snap = self.storage.snapshot()
            self._send(
                Message(MsgType.SNAPSHOT, self.id, peer, self.term, snapshot=snap, context=context)
            )
            pr.next_index = snap.index + 1
            return
        entries = self.log.slice(
            pr.next_index, self.log.last_index + 1, self.cfg.max_entries_per_msg
        )
        self._send(
            Message(
                MsgType.APPEND,
                self.id,
                peer,
                self.term,
                index=prev,
                log_term=prev_term,
                entries=entries,
                commit=self.commit_index,
                context=context,
            )
        )
        if entries:
            # Optimistic pipelining; a reject or the next heartbeat repairs gaps.
            pr.next_index = entries[-1].index + 1

    def _on_append(self, m: Message) -> None:
        if self.role != Role.FOLLOWER:
            self._become_follower(m.term, m.src)
        self.leader_id = m.src
        self._election_elapsed = 0

        if m.index < self.commit_index:
            # Everything up to commit already matches the leader.
            self._send(
                Message(
                    MsgType.APPEND_RESP,
                    self.id,
                    m.src,
                    self.term,
                    index=self.commit_index,
                    context=m.context,
                )
            )
            return

        if not self.log.matches(m.index, m.log_term):
            if m.index > self.log.last_index:
                hint, hint_term = self.log.last_index + 1, None
            else:
                hint_term = self.log.term_at(m.index)
                assert hint_term is not None
                hint = self.log.first_index_of_term(hint_term, m.index)
            self._send(
                Message(
                    MsgType.APPEND_RESP,
                    self.id,
                    m.src,
                    self.term,
                    index=m.index,
                    reject=True,
                    reject_hint=hint,
                    hint_term=hint_term,
                    context=m.context,
                )
            )
            return

        conflict = self.log.find_conflict(m.entries)
        if conflict is not None:
            if conflict <= self.commit_index:
                raise AssertionError(f"leader tried to overwrite committed index {conflict}")
            if conflict <= self.log.last_index:
                self.log.truncate_from(conflict)
                self.storage.truncate_from(conflict)
            new = [e for e in m.entries if e.index >= conflict]
            self.log.append(new)
            self.storage.append(new)
        last_new = m.index + len(m.entries)
        self._commit_to(min(m.commit, last_new))
        self._send(
            Message(
                MsgType.APPEND_RESP, self.id, m.src, self.term, index=last_new, context=m.context
            )
        )

    def _on_snapshot(self, m: Message) -> None:
        if self.role != Role.FOLLOWER:
            self._become_follower(m.term, m.src)
        self.leader_id = m.src
        self._election_elapsed = 0
        snap = m.snapshot
        assert snap is not None
        if snap.index <= self.commit_index:
            pass
        elif self.log.matches(snap.index, snap.term):
            self._commit_to(snap.index)
        else:
            self.storage.save_snapshot(snap)
            self.storage.truncate_from(snap.index + 1)
            self.log.reset_to_snapshot(snap.index, snap.term)
            self.commit_index = self.applied = snap.index
            self._pending_snapshot = snap
        self._send(
            Message(
                MsgType.APPEND_RESP,
                self.id,
                m.src,
                self.term,
                index=max(self.commit_index, snap.index),
                context=m.context,
            )
        )

    def _on_append_response(self, m: Message) -> None:
        if self.role != Role.LEADER or m.src not in self.progress:
            return
        pr = self.progress[m.src]
        pr.recent_active = True

        if m.context is not None and m.context in self._pending_reads:
            pending = self._pending_reads[m.context]
            pending.acks.add(m.src)
            if len(pending.acks) >= self.quorum:
                del self._pending_reads[m.context]
                self._read_states.append(ReadState(m.context, pending.index))

        if m.reject:
            if m.index <= pr.match_index:
                return  # stale rejection
            if m.hint_term is not None:
                last = self.log.last_index_of_term(m.hint_term)
                nxt = last + 1 if last is not None else m.reject_hint
            else:
                nxt = m.reject_hint
            pr.next_index = max(pr.match_index + 1, min(nxt, m.index))
            self._send_append(m.src)
            return

        if m.index > pr.match_index:
            pr.match_index = m.index
            pr.next_index = max(pr.next_index, m.index + 1)
            self._maybe_commit()
        if pr.next_index <= self.log.last_index:
            self._send_append(m.src)

    def _maybe_commit(self) -> None:
        if self.role != Role.LEADER:
            return
        matches = sorted(
            [self.log.last_index] + [p.match_index for p in self.progress.values()], reverse=True
        )
        n = matches[self.quorum - 1]
        # Only entries from the current term are committed by counting
        # replicas; earlier ones commit indirectly (Raft paper, Figure 8).
        if n > self.commit_index and self.log.term_at(n) == self.term:
            self._commit_to(n)

    def _commit_to(self, index: int) -> None:
        if index > self.commit_index:
            self.commit_index = min(index, self.log.last_index)

    # --------------------------------------------------------------- snapshots
    def compact(self, index: int, data: dict[str, Any]) -> None:
        """The application snapshotted its state through ``index``; trim the log."""
        if index > self.applied:
            raise ValueError("cannot snapshot past the applied index")
        if index <= self.log.snapshot_index:
            return
        term = self.log.term_at(index)
        assert term is not None
        self.storage.save_snapshot(Snapshot(index, term, data))
        self.log.compact(index, term)

    # ------------------------------------------------------------------- output
    def has_ready(self) -> bool:
        return bool(
            self._msgs
            or self._read_states
            or self._pending_snapshot
            or self.commit_index > self.applied
        )

    def take_ready(self) -> Ready:
        committed: list[Entry] = []
        if self.commit_index > self.applied:
            committed = self.log.slice(self.applied + 1, self.commit_index + 1)
            self.applied = self.commit_index
        ready = Ready(self._msgs, committed, self._read_states, self._pending_snapshot)
        self._msgs, self._read_states, self._pending_snapshot = [], [], None
        return ready

    def status(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role.value,
            "term": self.term,
            "leader": self.leader_id,
            "commit": self.commit_index,
            "applied": self.applied,
            "last_index": self.log.last_index,
            "snapshot_index": self.log.snapshot_index,
        }
