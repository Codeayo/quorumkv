"""Runs a RaftNode over real sockets.

* Peer traffic: one TCP connection per peer, frames of ``[u32 length][json]``.
  Sending is fire-and-forget; Raft already tolerates lost messages, so a
  broken connection just drops what was in flight and reconnects lazily.
* Client traffic: an HTTP API (aiohttp). Writes go through ``propose`` and
  resolve when the entry is applied with the term it was proposed in; reads
  use ReadIndex so they are linearizable without writing to the log.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aiohttp import web

from ..kv.statemachine import KVStateMachine
from ..raft.node import Config, NotLeaderError, RaftNode
from ..raft.storage import FileStorage
from ..raft.types import Message

log = logging.getLogger("quorumkv")
_LEN = struct.Struct("<I")
MAX_FRAME = 64 * 1024 * 1024


@dataclass(frozen=True)
class PeerAddr:
    host: str
    raft_port: int
    http_port: int

    @property
    def http_url(self) -> str:
        return f"http://{self.host}:{self.http_port}"


def parse_cluster(spec: str) -> dict[int, PeerAddr]:
    """``1=127.0.0.1:7001:8001,2=...`` -> {1: PeerAddr(...)}."""
    out: dict[int, PeerAddr] = {}
    for part in spec.split(","):
        node_id, addr = part.split("=")
        host, raft_port, http_port = addr.rsplit(":", 2)
        out[int(node_id)] = PeerAddr(host, int(raft_port), int(http_port))
    return out


class ApplyMismatchError(Exception):
    """The proposed entry was replaced by a different leader's entry."""


class NodeServer:
    def __init__(
        self,
        node_id: int,
        cluster: dict[int, PeerAddr],
        data_dir: str | Path,
        tick_ms: int = 50,
        config: Config | None = None,
        fsync: bool = True,
        snapshot_every: int = 10_000,
        request_timeout: float = 5.0,
    ) -> None:
        self.id = node_id
        self.cluster = cluster
        self.tick_s = tick_ms / 1000
        self.snapshot_every = snapshot_every
        self.request_timeout = request_timeout
        self.storage = FileStorage(data_dir, fsync=fsync)
        self.node = RaftNode(
            node_id, sorted(cluster), self.storage, config or Config(), random.Random()
        )
        self.sm = KVStateMachine()
        self._waiters: dict[int, tuple[int, asyncio.Future[Any]]] = {}
        self._reads: dict[int, asyncio.Future[int]] = {}
        self._applied_event = asyncio.Event()
        self._read_seq = 0
        self._writers: dict[int, asyncio.StreamWriter] = {}
        self._inbound: set[asyncio.StreamWriter] = set()
        self._connecting: set[int] = set()
        self._tasks: list[asyncio.Task[Any]] = []
        self._raft_server: asyncio.base_events.Server | None = None
        self._runner: web.AppRunner | None = None
        self.started_at = time.time()

    # ---------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        me = self.cluster[self.id]
        self._raft_server = await asyncio.start_server(self._on_peer_conn, me.host, me.raft_port)
        app = web.Application()
        app.add_routes(
            [
                web.get("/kv/{key}", self._http_get),
                web.put("/kv/{key}", self._http_put),
                web.delete("/kv/{key}", self._http_delete),
                web.post("/kv/{key}/cas", self._http_cas),
                web.get("/status", self._http_status),
            ]
        )
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        await web.TCPSite(self._runner, me.host, me.http_port).start()
        self._tasks.append(asyncio.create_task(self._tick_loop()))
        self._drain()
        log.info("node %s listening raft=%s http=%s", self.id, me.raft_port, me.http_port)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await t
        if self._raft_server:
            self._raft_server.close()
        # Since Python 3.12 wait_closed() also waits for accepted connections,
        # so close peers' inbound streams first.
        for w in [*self._writers.values(), *self._inbound]:
            w.close()
        if self._raft_server:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._raft_server.wait_closed(), 2.0)
        if self._runner:
            await self._runner.cleanup()
        self.storage.close()

    # -------------------------------------------------------------- raft driver
    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(self.tick_s)
            self.node.tick()
            self._drain()

    def _drain(self) -> None:
        if not self.node.has_ready():
            return
        rd = self.node.take_ready()
        if rd.snapshot is not None:
            self.sm.restore(rd.snapshot.data, rd.snapshot.index)
        for e in rd.committed:
            result = self.sm.apply(e.index, e.command)
            waiter = self._waiters.pop(e.index, None)
            if waiter is not None and not waiter[1].done():
                if waiter[0] == e.term:
                    waiter[1].set_result(result)
                else:
                    waiter[1].set_exception(ApplyMismatchError())
        for rs in rd.read_states:
            fut = self._reads.pop(rs.request_id, None)
            if fut is not None and not fut.done():
                fut.set_result(rs.index)
        for m in rd.messages:
            self._send(m)
        if rd.committed or rd.snapshot:
            self._applied_event.set()
            self._applied_event = asyncio.Event()
        if self.node.applied - self.node.log.snapshot_index >= self.snapshot_every:
            self.node.compact(self.node.applied, self.sm.snapshot())

    # ------------------------------------------------------------- peer network
    def _send(self, m: Message) -> None:
        w = self._writers.get(m.dst)
        if w is None or w.is_closing():
            self._writers.pop(m.dst, None)
            if m.dst not in self._connecting:
                self._connecting.add(m.dst)
                self._tasks.append(asyncio.create_task(self._connect(m.dst)))
            return  # dropped; Raft retransmits on the next heartbeat
        body = json.dumps(m.to_dict(), separators=(",", ":")).encode()
        w.write(_LEN.pack(len(body)) + body)

    async def _connect(self, peer: int) -> None:
        addr = self.cluster[peer]
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(addr.host, addr.raft_port), timeout=1.0
            )
            self._writers[peer] = writer
        except (TimeoutError, OSError):
            await asyncio.sleep(0.2)
        finally:
            self._connecting.discard(peer)

    async def _on_peer_conn(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self._inbound.add(writer)
        try:
            while True:
                header = await reader.readexactly(_LEN.size)
                (length,) = _LEN.unpack(header)
                if length > MAX_FRAME:
                    raise ValueError("frame too large")
                body = await reader.readexactly(length)
                self.node.step(Message.from_dict(json.loads(body)))
                self._drain()
        except (asyncio.IncompleteReadError, ConnectionError, ValueError):
            pass
        finally:
            self._inbound.discard(writer)
            writer.close()

    # ------------------------------------------------------------ client paths
    async def propose(self, command: dict[str, Any]) -> Any:
        index, term = self.node.propose(command)
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._waiters[index] = (term, fut)
        self._drain()
        try:
            return await asyncio.wait_for(fut, self.request_timeout)
        finally:
            self._waiters.pop(index, None)

    async def linearizable_get(self, key: str) -> str | None:
        self._read_seq += 1
        rid = self._read_seq
        fut: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self._reads[rid] = fut
        try:
            self.node.read_index(rid)
            self._drain()
            index = await asyncio.wait_for(fut, self.request_timeout)
        finally:
            self._reads.pop(rid, None)
        deadline = time.monotonic() + self.request_timeout
        while self.node.applied < index:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            await asyncio.wait_for(self._applied_event.wait(), remaining)
        return self.sm.get(key)

    # ------------------------------------------------------------------- HTTP
    def _not_leader(self, e: NotLeaderError) -> web.Response:
        leader = e.leader_id if e.leader_id != self.id else None
        body = {
            "error": "not_leader",
            "leader": leader,
            "leader_url": self.cluster[leader].http_url if leader else None,
        }
        return web.json_response(body, status=421)

    async def _guard(self, coro: Any) -> web.Response:
        try:
            return web.json_response(await coro)
        except NotLeaderError as e:
            return self._not_leader(e)
        except ApplyMismatchError:
            return web.json_response({"error": "lost_leadership_retry"}, status=503)
        except TimeoutError:
            return web.json_response({"error": "timeout"}, status=504)

    @staticmethod
    async def _body(request: web.Request) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError as e:
            raise web.HTTPBadRequest(text="body must be JSON") from e
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="body must be a JSON object")
        return data

    @staticmethod
    def _session(body: dict[str, Any]) -> dict[str, Any]:
        return {k: body[k] for k in ("client", "seq") if k in body}

    async def _http_get(self, request: web.Request) -> web.Response:
        key = request.match_info["key"]

        async def run() -> dict[str, Any]:
            value = await self.linearizable_get(key)
            return {"key": key, "value": value, "found": value is not None}

        return await self._guard(run())

    async def _http_put(self, request: web.Request) -> web.Response:
        body = await self._body(request)
        if not isinstance(body.get("value"), str):
            raise web.HTTPBadRequest(text='"value" must be a string')
        cmd = {
            "op": "put",
            "key": request.match_info["key"],
            "value": body["value"],
            **self._session(body),
        }
        return await self._guard(self.propose(cmd))

    async def _http_delete(self, request: web.Request) -> web.Response:
        cmd = {"op": "delete", "key": request.match_info["key"]}
        return await self._guard(self.propose(cmd))

    async def _http_cas(self, request: web.Request) -> web.Response:
        body = await self._body(request)
        cmd = {
            "op": "cas",
            "key": request.match_info["key"],
            "expected": body.get("expected"),
            "value": body.get("value"),
            **self._session(body),
        }
        return await self._guard(self.propose(cmd))

    async def _http_status(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                **self.node.status(),
                "keys": len(self.sm.data),
                "uptime_s": round(time.time() - self.started_at, 1),
            }
        )
