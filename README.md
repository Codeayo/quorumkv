# QuorumKV

A distributed key-value store replicated with the **Raft** consensus
algorithm, written from scratch in Python, plus a **deterministic fault
simulator** and a **linearizability checker** that test it.

Writes survive the loss of any minority of nodes. Reads are linearizable:
a read never returns a value older than the latest acknowledged write, even
during network partitions and leader changes.

```
$ python scripts/local_cluster.py --bench
cluster up (fsync on)
2976 writes in 2.33s = 1276 ops/s; p50 25.1 ms, p99 49.9 ms

$ quorumkv sim --seeds 500
500/500 seeds passed in 87.5s; 509589 linearizable ops checked
```

## Highlights

- **Raft from the paper**: leader election, log replication with the
  conflict-term optimisation, the Figure 8 commit rule, snapshots and
  InstallSnapshot, plus PreVote, CheckQuorum and ReadIndex reads from the
  Raft dissertation.
- **Pure core, three drivers.** `RaftNode` has no sockets, threads or
  clock (the etcd/raft design), so the same code runs in the real server,
  the simulator and scripted unit tests.
- **Deterministic simulation testing.** One seed fixes every message delay,
  drop, duplicate, partition, crash and client action, so any failure replays
  exactly.
- **The tests are tested.** Planting a stale-read bug or a vote-check bug
  makes the simulator fail. In a 200-seed sweep it caught them in 89 and 196
  seeds respectively. A suite that has only ever passed proves little.
- **Crash-safe storage.** A write-ahead log with CRC32 records, atomic
  metadata writes, and torn-tail recovery.
- **Exactly-once client writes** through client sessions (sequence numbers
  deduplicated inside the state machine).
- 75 tests, strict mypy, ruff, and CI on Python 3.11 to 3.13 that also runs a
  fresh batch of simulation seeds every night.

## Architecture

```mermaid
flowchart LR
    C[Client] -- HTTP --> S1
    subgraph S1[Node 1: leader]
      H[HTTP API] --> R[RaftNode<br/>pure state machine]
      R --> W[(WAL + snapshot)]
      R --> K[KV state machine]
    end
    S1 -- AppendEntries / TCP --> S2[Node 2]
    S1 -- AppendEntries / TCP --> S3[Node 3]
```

| Path | What it is |
|---|---|
| `src/quorumkv/raft/node.py` | Raft state machine: elections, replication, commit, snapshots, ReadIndex |
| `src/quorumkv/raft/log.py` | Log with snapshot offset and conflict search |
| `src/quorumkv/raft/storage.py` | `MemoryStorage` and the on-disk WAL (`FileStorage`) |
| `src/quorumkv/kv/statemachine.py` | KV store with put/delete/CAS and client sessions |
| `src/quorumkv/sim/simulator.py` | Seeded fault simulator and invariant checks |
| `src/quorumkv/check/linearizability.py` | Wing & Gong / Lowe linearizability search |
| `src/quorumkv/server/node_server.py` | asyncio TCP transport and aiohttp API |

Design choices, trade-offs and limits are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/local_cluster.py                 # 3 nodes on ports 8001-8003
quorumkv put greeting hello
quorumkv get greeting
quorumkv cas greeting hello hi                  # compare-and-swap
curl localhost:8001/status
```

Kill the leader's process and keep issuing commands. The client follows
the new leader, and the restarted node catches up from its WAL.

### HTTP API

| Method | Path | Body |
|---|---|---|
| `GET` | `/kv/{key}` | (linearizable read) |
| `PUT` | `/kv/{key}` | `{"value": "...", "client": "id", "seq": 1}` |
| `DELETE` | `/kv/{key}` | |
| `POST` | `/kv/{key}/cas` | `{"expected": "old" or null, "value": "new"}` |
| `GET` | `/status` | node role, term, commit and applied indexes |

A follower answers `421` with the leader's URL; the bundled client follows it.

## Testing

```bash
pytest -q                          # unit, simulation, planted-bug and end-to-end tests
quorumkv sim --seeds 1000 -v       # more simulation seeds
QKV_SIM_SEEDS=200 pytest -q        # more seeds inside the test suite
```

Each simulation checks four things:

1. **Election safety**: at most one leader per term.
2. **State machine safety**: every node applies the same entry at each index.
3. **Linearizability** of all client operations (indeterminate operations
   from timed-out clients may count as applied or not).
4. **Liveness**: after faults stop, a write commits and all replicas converge.

## Performance

These were measured on a laptop with 3 local processes, 32 concurrent
clients and 100-byte values:

| fsync | throughput | p50 | p99 |
|---|---|---|---|
| on (crash safe) | 1,276 writes/s | 25.1 ms | 49.9 ms |
| off | 4,281 writes/s | 7.4 ms | 15.7 ms |

The gap is per-write fsync. Group commit is the next optimisation (see the
design notes).

## References

- D. Ongaro and J. Ousterhout, *In Search of an Understandable Consensus Algorithm*, 2014.
- D. Ongaro, *Consensus: Bridging Theory and Practice* (PhD dissertation), 2014.
- J. Wing and C. Gong, *Testing and Verifying Concurrent Objects*, 1993; G. Lowe, *Testing for Linearizability*, 2017.

## License

MIT
