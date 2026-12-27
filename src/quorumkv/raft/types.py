"""Wire and storage types shared by the Raft core, storage and transports.

Everything here is a plain dataclass that converts to and from JSON-safe dicts,
so the same objects travel over TCP, get written to the WAL and are passed
around inside the deterministic simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class MsgType(StrEnum):
    PREVOTE = "prevote"
    PREVOTE_RESP = "prevote_resp"
    VOTE = "vote"
    VOTE_RESP = "vote_resp"
    APPEND = "append"
    APPEND_RESP = "append_resp"
    SNAPSHOT = "snapshot"


class Role(StrEnum):
    FOLLOWER = "follower"
    PRECANDIDATE = "precandidate"
    CANDIDATE = "candidate"
    LEADER = "leader"


@dataclass(frozen=True)
class Entry:
    """One replicated log entry. ``command`` is None for the leader's no-op."""

    term: int
    index: int
    command: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"term": self.term, "index": self.index, "command": self.command}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Entry:
        return Entry(term=d["term"], index=d["index"], command=d.get("command"))


@dataclass(frozen=True)
class Snapshot:
    """State machine image covering every entry up to and including ``index``."""

    index: int = 0
    term: int = 0
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "term": self.term, "data": self.data}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Snapshot:
        return Snapshot(index=d["index"], term=d["term"], data=d.get("data"))


@dataclass(frozen=True)
class HardState:
    """The two fields Raft must persist before answering any RPC."""

    term: int = 0
    voted_for: int | None = None


@dataclass
class Message:
    """A single Raft RPC or response.

    One flat shape for every message type (the approach etcd/raft takes) keeps
    serialization trivial. Field meaning by type:

    * ``index``/``log_term``: candidate's last log position (votes) or the
      ``prev`` position being matched (append). In APPEND_RESP, ``index`` is
      the follower's new match index on success, or the rejected prev index.
    * ``reject_hint``/``hint_term``: conflict optimisation from the Raft paper
      (section 5.3) so the leader skips a whole term per round trip.
    * ``context``: ReadIndex round id echoed back by followers.
    """

    type: MsgType
    src: int
    dst: int
    term: int
    index: int = 0
    log_term: int = 0
    entries: list[Entry] = field(default_factory=list)
    commit: int = 0
    reject: bool = False
    reject_hint: int = 0
    hint_term: int | None = None
    snapshot: Snapshot | None = None
    context: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "src": self.src,
            "dst": self.dst,
            "term": self.term,
            "index": self.index,
            "log_term": self.log_term,
            "entries": [e.to_dict() for e in self.entries],
            "commit": self.commit,
            "reject": self.reject,
            "reject_hint": self.reject_hint,
            "hint_term": self.hint_term,
            "snapshot": self.snapshot.to_dict() if self.snapshot else None,
            "context": self.context,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Message:
        snap = d.get("snapshot")
        return Message(
            type=MsgType(d["type"]),
            src=d["src"],
            dst=d["dst"],
            term=d["term"],
            index=d.get("index", 0),
            log_term=d.get("log_term", 0),
            entries=[Entry.from_dict(e) for e in d.get("entries", [])],
            commit=d.get("commit", 0),
            reject=d.get("reject", False),
            reject_hint=d.get("reject_hint", 0),
            hint_term=d.get("hint_term"),
            snapshot=Snapshot.from_dict(snap) if snap else None,
            context=d.get("context"),
        )


@dataclass(frozen=True)
class ReadState:
    """A linearizable read is safe once the state machine has applied ``index``."""

    request_id: int
    index: int


@dataclass
class Ready:
    """Everything the node produced since the last call to ``take_ready``.

    The caller must, in this order: install ``snapshot`` (if any), apply
    ``committed`` entries to the state machine, then send ``messages``.
    Durable state has already been written to storage by the node itself,
    so messages are always sent after the data they promise is on disk.
    """

    messages: list[Message] = field(default_factory=list)
    committed: list[Entry] = field(default_factory=list)
    read_states: list[ReadState] = field(default_factory=list)
    snapshot: Snapshot | None = None

    def empty(self) -> bool:
        return not (self.messages or self.committed or self.read_states or self.snapshot)
