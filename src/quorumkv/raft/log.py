"""In-memory view of the replicated log, offset by the latest snapshot."""

from __future__ import annotations

from collections.abc import Sequence

from .types import Entry


class LogCompactedError(LookupError):
    """Raised when a caller asks for entries already folded into a snapshot."""


class RaftLog:
    """Entries ``snapshot_index + 1 .. last_index``.

    ``entries[i].index == snapshot_index + 1 + i`` always holds; the snapshot
    position itself is remembered so ``term_at(snapshot_index)`` still works,
    which the consistency check needs right after compaction.
    """

    def __init__(
        self, snapshot_index: int = 0, snapshot_term: int = 0, entries: Sequence[Entry] = ()
    ) -> None:
        self.snapshot_index = snapshot_index
        self.snapshot_term = snapshot_term
        self.entries: list[Entry] = list(entries)
        for offset, e in enumerate(self.entries):
            if e.index != snapshot_index + 1 + offset:
                raise ValueError(f"non-contiguous log at {e.index}")

    @property
    def last_index(self) -> int:
        return self.entries[-1].index if self.entries else self.snapshot_index

    @property
    def last_term(self) -> int:
        return self.entries[-1].term if self.entries else self.snapshot_term

    def term_at(self, index: int) -> int | None:
        """Term of the entry at ``index``; None if beyond the log or compacted away."""
        if index == self.snapshot_index:
            return self.snapshot_term
        if index < self.snapshot_index or index > self.last_index:
            return None
        return self.entries[index - self.snapshot_index - 1].term

    def matches(self, index: int, term: int) -> bool:
        return self.term_at(index) == term

    def entry(self, index: int) -> Entry:
        if index <= self.snapshot_index:
            raise LogCompactedError(index)
        return self.entries[index - self.snapshot_index - 1]

    def slice(self, lo: int, hi: int, max_count: int | None = None) -> list[Entry]:
        """Entries with ``lo <= index < hi``."""
        if lo <= self.snapshot_index:
            raise LogCompactedError(lo)
        hi = min(hi, self.last_index + 1)
        if max_count is not None:
            hi = min(hi, lo + max_count)
        if lo >= hi:
            return []
        base = self.snapshot_index + 1
        return self.entries[lo - base : hi - base]

    def is_up_to_date(self, last_index: int, last_term: int) -> bool:
        """Raft section 5.4.1: may a candidate with this log get our vote?"""
        return (last_term, last_index) >= (self.last_term, self.last_index)

    def first_index_of_term(self, term: int, at_or_before: int) -> int:
        """Smallest index of ``term``'s run ending at ``at_or_before``."""
        i = at_or_before
        while i - 1 > self.snapshot_index and self.term_at(i - 1) == term:
            i -= 1
        return i

    def last_index_of_term(self, term: int) -> int | None:
        for e in reversed(self.entries):
            if e.term == term:
                return e.index
            if e.term < term:
                return None
        return None

    def find_conflict(self, entries: Sequence[Entry]) -> int | None:
        """Index of the first incoming entry that is new or disagrees with ours."""
        for e in entries:
            if e.index <= self.snapshot_index:
                continue
            if self.term_at(e.index) != e.term:
                return e.index
        return None

    def truncate_from(self, index: int) -> None:
        """Drop every entry with index >= ``index``."""
        if index <= self.snapshot_index:
            raise LogCompactedError(index)
        del self.entries[index - self.snapshot_index - 1 :]

    def append(self, entries: Sequence[Entry]) -> None:
        for e in entries:
            if e.index != self.last_index + 1:
                raise ValueError(f"gap: appending {e.index} after {self.last_index}")
            self.entries.append(e)

    def compact(self, index: int, term: int) -> None:
        """Forget entries up to ``index`` (now covered by a snapshot)."""
        if index <= self.snapshot_index:
            return
        if index >= self.last_index:
            self.entries = []
        else:
            self.entries = self.entries[index - self.snapshot_index :]
        self.snapshot_index, self.snapshot_term = index, term

    def reset_to_snapshot(self, index: int, term: int) -> None:
        """Discard the whole log; used when installing a leader's snapshot."""
        self.entries = []
        self.snapshot_index, self.snapshot_term = index, term
