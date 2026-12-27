"""Durable storage for Raft: an interface, an in-memory version and a WAL on disk.

The on-disk format is deliberately simple and crash-tolerant:

* ``hardstate.json`` and ``snapshot.json`` are replaced atomically
  (write temp file, fsync, rename, fsync directory where supported).
* ``wal.log`` is an append-only sequence of records
  ``[u32 length][u32 crc32][json payload]``. Payloads are either an
  ``append`` of entries or a ``truncate`` marker. On startup records are
  replayed until the first short or corrupt record; that torn tail (from a
  crash mid-write) is cut off so new writes land on a clean boundary.
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .types import Entry, HardState, Snapshot


@dataclass
class PersistentState:
    hardstate: HardState = field(default_factory=HardState)
    snapshot: Snapshot = field(default_factory=Snapshot)
    entries: list[Entry] = field(default_factory=list)


class Storage(Protocol):
    def load(self) -> PersistentState: ...
    def save_hardstate(self, hs: HardState) -> None: ...
    def append(self, entries: list[Entry]) -> None: ...
    def truncate_from(self, index: int) -> None: ...
    def save_snapshot(self, snap: Snapshot) -> None: ...
    def snapshot(self) -> Snapshot: ...


class MemoryStorage:
    """Storage that survives a simulated crash because the simulator keeps it.

    Every write is treated as synced, matching a disk that fsyncs before the
    node sends any message that depends on it.
    """

    def __init__(self) -> None:
        self._hs = HardState()
        self._snap = Snapshot()
        self._entries: list[Entry] = []
        self.writes = 0

    def load(self) -> PersistentState:
        return PersistentState(self._hs, self._snap, list(self._entries))

    def save_hardstate(self, hs: HardState) -> None:
        self._hs = hs
        self.writes += 1

    def append(self, entries: list[Entry]) -> None:
        self._entries.extend(entries)
        self.writes += 1

    def truncate_from(self, index: int) -> None:
        self._entries = [e for e in self._entries if e.index < index]
        self.writes += 1

    def save_snapshot(self, snap: Snapshot) -> None:
        self._snap = snap
        self._entries = [e for e in self._entries if e.index > snap.index]
        self.writes += 1

    def snapshot(self) -> Snapshot:
        return self._snap


_HEADER = struct.Struct("<II")


def _fsync_dir(path: Path) -> None:
    if os.name == "nt":  # directories cannot be opened for fsync on Windows
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_json(path: Path, obj: Any, fsync: bool) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    os.replace(tmp, path)
    if fsync:
        _fsync_dir(path.parent)


def encode_record(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode()
    return _HEADER.pack(len(body), zlib.crc32(body)) + body


def decode_records(data: bytes) -> tuple[list[dict[str, Any]], int]:
    """Return valid records and the byte offset where the valid prefix ends."""
    records: list[dict[str, Any]] = []
    pos = 0
    while pos + _HEADER.size <= len(data):
        length, crc = _HEADER.unpack_from(data, pos)
        start, end = pos + _HEADER.size, pos + _HEADER.size + length
        if end > len(data):
            break
        body = data[start:end]
        if zlib.crc32(body) != crc:
            break
        try:
            records.append(json.loads(body))
        except ValueError:
            break
        pos = end
    return records, pos


class FileStorage:
    """Write-ahead log plus atomic metadata files in one directory."""

    def __init__(
        self,
        directory: str | os.PathLike[str],
        fsync: bool = True,
        compact_wal_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fsync = fsync
        self.compact_wal_bytes = compact_wal_bytes
        self._hs_path = self.dir / "hardstate.json"
        self._snap_path = self.dir / "snapshot.json"
        self._wal_path = self.dir / "wal.log"
        self.recovered_torn_bytes = 0
        self._state = self._recover()
        self._wal = open(self._wal_path, "ab")  # noqa: SIM115 - long-lived handle

    # -- recovery -----------------------------------------------------------
    def _recover(self) -> PersistentState:
        hs = HardState()
        if self._hs_path.exists():
            d = json.loads(self._hs_path.read_text(encoding="utf-8"))
            hs = HardState(term=d["term"], voted_for=d.get("voted_for"))
        snap = Snapshot()
        if self._snap_path.exists():
            snap = Snapshot.from_dict(json.loads(self._snap_path.read_text(encoding="utf-8")))
        entries: list[Entry] = []
        if self._wal_path.exists():
            data = self._wal_path.read_bytes()
            records, valid = decode_records(data)
            if valid < len(data):
                self.recovered_torn_bytes = len(data) - valid
                with open(self._wal_path, "r+b") as f:
                    f.truncate(valid)
                    if self.fsync:
                        os.fsync(f.fileno())
            for rec in records:
                if rec["op"] == "append":
                    for e in (Entry.from_dict(x) for x in rec["entries"]):
                        if entries and e.index != entries[-1].index + 1:
                            entries = [x for x in entries if x.index < e.index]
                        entries.append(e)
                elif rec["op"] == "truncate":
                    entries = [x for x in entries if x.index < rec["index"]]
        entries = [e for e in entries if e.index > snap.index]
        if entries and entries[0].index != snap.index + 1:
            raise RuntimeError("WAL does not continue from the snapshot; data is corrupt")
        return PersistentState(hs, snap, entries)

    # -- Storage protocol ---------------------------------------------------
    def load(self) -> PersistentState:
        s = self._state
        return PersistentState(s.hardstate, s.snapshot, list(s.entries))

    def save_hardstate(self, hs: HardState) -> None:
        _atomic_write_json(self._hs_path, {"term": hs.term, "voted_for": hs.voted_for}, self.fsync)
        self._state.hardstate = hs

    def _write(self, payload: dict[str, Any]) -> None:
        self._wal.write(encode_record(payload))
        self._wal.flush()
        if self.fsync:
            os.fsync(self._wal.fileno())

    def append(self, entries: list[Entry]) -> None:
        if not entries:
            return
        self._write({"op": "append", "entries": [e.to_dict() for e in entries]})
        self._state.entries.extend(entries)

    def truncate_from(self, index: int) -> None:
        self._write({"op": "truncate", "index": index})
        self._state.entries = [e for e in self._state.entries if e.index < index]

    def save_snapshot(self, snap: Snapshot) -> None:
        _atomic_write_json(self._snap_path, snap.to_dict(), self.fsync)
        self._state.snapshot = snap
        self._state.entries = [e for e in self._state.entries if e.index > snap.index]
        if self._wal_path.stat().st_size > self.compact_wal_bytes or not self._state.entries:
            self._rewrite_wal()

    def snapshot(self) -> Snapshot:
        return self._state.snapshot

    def _rewrite_wal(self) -> None:
        """Replace the WAL with only the entries the snapshot does not cover."""
        self._wal.close()
        tmp = self._wal_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            if self._state.entries:
                f.write(
                    encode_record(
                        {"op": "append", "entries": [e.to_dict() for e in self._state.entries]}
                    )
                )
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        os.replace(tmp, self._wal_path)
        if self.fsync:
            _fsync_dir(self.dir)
        self._wal = open(self._wal_path, "ab")  # noqa: SIM115 - long-lived handle

    def close(self) -> None:
        self._wal.close()
