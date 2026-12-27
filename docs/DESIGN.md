# QuorumKV design notes

## Goals

1. **Correct first.** Every acknowledged write survives any minority of
   crashes, and every read is linearizable (it sees the latest
   acknowledged write, never an older one).
2. **Prove it, don't claim it.** Correctness is checked by a deterministic
   simulator plus a linearizability checker, and the simulator is itself
   tested by planting known bugs and requiring that it finds them.
3. **Small enough to read.** The Raft core is one file with no I/O.

## Layers

```
 HTTP client API (aiohttp)          quorumkv/server/node_server.py
        |  propose / read_index
 RaftNode (pure state machine)      quorumkv/raft/node.py
        |  Ready{messages, committed, read_states, snapshot}
 Storage (WAL + metadata files)     quorumkv/raft/storage.py
 KV state machine + sessions        quorumkv/kv/statemachine.py
```

The same `RaftNode` runs under three drivers: the real asyncio server, the
deterministic simulator and the scripted unit-test harness. That is only
possible because the node has no sockets, threads or clock. Time is a
`tick()` call and the network is whatever the driver does with
`Ready.messages`. etcd/raft uses the same design.

## Raft features and why each exists

| Feature | Problem it solves | Where |
|---|---|---|
| Randomized election timeouts | Split votes forever | `_new_timeout` |
| Up-to-date vote check (5.4.1) | A node missing committed entries becoming leader and erasing them | `_on_vote_request` |
| Current-term commit rule (Figure 8) | An old-term entry on a majority can still be overwritten | `_maybe_commit` |
| Leader no-op on election | Lets old entries commit; needed before ReadIndex | `_become_leader` |
| Conflict-term hint (5.3) | Repairing a long divergent log one entry per round trip | `_on_append`, `_on_append_response` |
| PreVote (dissertation 9.6) | A node that rejoins after being cut off inflates the term and deposes a healthy leader | `_campaign`, `step` |
| CheckQuorum + leader lease | A leader cut off with a minority keeps serving reads | `tick`, `_in_lease` |
| ReadIndex (6.4) | Linearizable reads without writing to the log | `read_index` |
| Snapshots + InstallSnapshot | Unbounded log growth; followers too far behind to replay | `compact`, `_on_snapshot` |
| Client sessions (6.3) | A retried write applied twice | `KVStateMachine.apply` |

## Durability

`hardstate.json` (term, vote) is rewritten atomically. Entries go to an
append-only WAL whose records carry a CRC32. Recovery replays records until
the first short or corrupt one and truncates there. A crash mid-write
loses only the unacknowledged tail, never an acknowledged entry, because the
node fsyncs before it sends any message that depends on the data.

Trade-off: each `propose` fsyncs on its own. Group commit (batching entries from
one event-loop turn into a single fsync) is the obvious next optimisation;
the fsync-on/off benchmark below shows how much it could buy.

## Testing strategy

* **Unit scenarios** (`tests/test_raft.py`): elections, partitions,
  overwriting divergent logs, PreVote, CheckQuorum, ReadIndex quorum,
  Figure 8, snapshot install, restart recovery.
* **Deterministic simulation** (`quorumkv/sim`): 5 nodes, 4 concurrent
  clients, message drops, duplicates, reordering, random partitions,
  crashes with restarts from storage, snapshots. Invariants: one leader
  per term, identical entry at every applied index, linearizable client
  history, and liveness plus convergence once faults stop.
* **Checking the checker**: `tests/test_simulation.py` plants a stale-read
  bug and a vote-without-log-check bug and requires the simulator to
  report failures for each.
* **End to end** (`tests/test_server.py`): three real nodes over TCP and
  HTTP, leader killed, old leader restarted from its WAL.

## Known limits / roadmap

* Cluster membership is static (no joint consensus or single-server changes).
* No leadership transfer.
* Group commit is not implemented (see Durability).
* The simulator models fsync as always succeeding; disk faults are not injected.
* Figure 8 needs a very specific schedule; random simulation rarely
  produces it, so it is covered by a scripted test instead.
