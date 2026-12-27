import math

import pytest

from quorumkv.check.linearizability import Op, check_history
from quorumkv.kv.statemachine import KVStateMachine
from quorumkv.raft.log import LogCompactedError, RaftLog
from quorumkv.raft.storage import FileStorage, encode_record
from quorumkv.raft.types import Entry, HardState, Message, MsgType, Snapshot


# ------------------------------------------------------------------ log
def entries(*terms: int, start: int = 1) -> list[Entry]:
    return [Entry(t, start + i) for i, t in enumerate(terms)]


def test_log_terms_and_conflicts():
    log = RaftLog(entries=entries(1, 1, 2, 3))
    assert log.last_index == 4 and log.last_term == 3
    assert log.term_at(0) == 0 and log.term_at(5) is None
    assert log.find_conflict(entries(1, 1, 2, 4)) == 4
    assert log.find_conflict(entries(1, 1)) is None
    assert log.first_index_of_term(1, 2) == 1
    assert log.last_index_of_term(2) == 3


def test_log_compaction_keeps_the_boundary_term():
    log = RaftLog(entries=entries(1, 1, 2, 3))
    log.compact(3, 2)
    assert log.term_at(3) == 2 and log.term_at(4) == 3
    with pytest.raises(LogCompactedError):
        log.slice(2, 4)
    assert [e.index for e in log.slice(4, 5)] == [4]


def test_up_to_date_compares_term_before_length():
    log = RaftLog(entries=entries(1, 1, 1, 1, 2))
    assert log.is_up_to_date(1, 3)
    assert not log.is_up_to_date(9, 1)


# -------------------------------------------------------------- storage
def test_file_storage_round_trip(tmp_path):
    s = FileStorage(tmp_path, fsync=False)
    s.save_hardstate(HardState(4, 2))
    s.append(entries(1, 1, 2))
    s.truncate_from(3)
    s.append(entries(3, start=3))
    s.close()
    loaded = FileStorage(tmp_path, fsync=False).load()
    assert loaded.hardstate == HardState(4, 2)
    assert [(e.index, e.term) for e in loaded.entries] == [(1, 1), (2, 1), (3, 3)]


def test_file_storage_cuts_a_torn_tail(tmp_path):
    s = FileStorage(tmp_path, fsync=False)
    s.append(entries(1, 1))
    s.close()
    rec = encode_record({"op": "append", "entries": [Entry(1, 3).to_dict()]})
    with open(tmp_path / "wal.log", "ab") as f:
        f.write(rec[: len(rec) // 2])  # crash in the middle of a write
    s2 = FileStorage(tmp_path, fsync=False)
    assert [e.index for e in s2.load().entries] == [1, 2]
    assert s2.recovered_torn_bytes == len(rec) // 2
    s2.append(entries(2, start=3))  # new writes land on a clean boundary
    s2.close()
    assert [e.index for e in FileStorage(tmp_path, fsync=False).load().entries] == [1, 2, 3]


def test_file_storage_detects_a_corrupt_record(tmp_path):
    s = FileStorage(tmp_path, fsync=False)
    s.append(entries(1))
    s.append(entries(1, start=2))
    s.close()
    data = bytearray((tmp_path / "wal.log").read_bytes())
    data[-3] ^= 0xFF  # flip bits inside the last record
    (tmp_path / "wal.log").write_bytes(bytes(data))
    assert [e.index for e in FileStorage(tmp_path, fsync=False).load().entries] == [1]


def test_file_storage_snapshot_trims_the_wal(tmp_path):
    s = FileStorage(tmp_path, fsync=False, compact_wal_bytes=0)
    s.append(entries(1, 1, 1, 2))
    s.save_snapshot(Snapshot(3, 1, {"data": {"a": "1"}}))
    s.close()
    loaded = FileStorage(tmp_path, fsync=False).load()
    assert loaded.snapshot.index == 3
    assert [e.index for e in loaded.entries] == [4]


def test_message_serialization_round_trip():
    m = Message(
        MsgType.APPEND,
        1,
        2,
        5,
        index=3,
        log_term=4,
        entries=entries(4, start=4),
        commit=3,
        context=9,
        snapshot=Snapshot(1, 1, {"x": 1}),
    )
    assert Message.from_dict(m.to_dict()) == m


# -------------------------------------------------------- state machine
def test_client_sessions_make_retries_exactly_once():
    sm = KVStateMachine()
    cmd = {"op": "cas", "key": "k", "expected": None, "value": "1", "client": "c", "seq": 1}
    assert sm.apply(1, cmd)["swapped"] is True
    # The same request retried after a timeout must not run again.
    assert sm.apply(2, cmd)["swapped"] is True
    assert sm.get("k") == "1"


def test_state_machine_snapshot_restore():
    sm = KVStateMachine()
    sm.apply(1, {"op": "put", "key": "a", "value": "1", "client": "c", "seq": 1})
    other = KVStateMachine()
    other.restore(sm.snapshot(), 1)
    assert other.data == {"a": "1"} and other.sessions["c"][0] == 1


# ------------------------------------------------------- linearizability
def op(c, call, ret, kind, value=None, output=None, expected=None):
    return Op(c, call, ret, kind, "k", value=value, expected=expected, output=output)


def test_checker_accepts_concurrent_overlap():
    h = [op(0, 1, 4, "put", "a"), op(1, 2, 3, "get", output="a"), op(1, 5, 6, "get", output="a")]
    assert check_history(h).ok


def test_checker_rejects_stale_read():
    h = [op(0, 1, 2, "put", "a"), op(1, 3, 4, "get", output=None)]
    assert not check_history(h).ok


def test_checker_rejects_reads_going_back_in_time():
    h = [op(0, 1, 10, "put", "a"), op(1, 2, 3, "get", output="a"), op(2, 4, 5, "get", output=None)]
    assert not check_history(h).ok


def test_checker_allows_an_indeterminate_write_to_take_effect_or_not():
    lost = [op(0, 1, math.inf, "put", "a"), op(1, 2, 3, "get", output=None)]
    landed = [op(0, 1, math.inf, "put", "a"), op(1, 2, 3, "get", output="a")]
    assert check_history(lost).ok and check_history(landed).ok


def test_checker_validates_cas_results():
    good = [op(0, 1, 2, "put", "a"), op(1, 3, 4, "cas", "b", expected="a", output=True)]
    bad = [op(0, 1, 2, "put", "a"), op(1, 3, 4, "cas", "b", expected="a", output=False)]
    assert check_history(good).ok and not check_history(bad).ok
