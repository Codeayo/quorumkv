"""End-to-end: three real nodes on localhost talking TCP and HTTP."""

import asyncio
import socket

import pytest

from quorumkv.client import Client
from quorumkv.raft.types import Role
from quorumkv.server.node_server import NodeServer, PeerAddr


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def wait_for_leader(servers: dict[int, NodeServer], timeout: float = 10.0) -> int:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        leaders = [i for i, s in servers.items() if s.node.role == Role.LEADER]
        if len(leaders) == 1:
            return leaders[0]
        await asyncio.sleep(0.02)
    raise AssertionError("no leader")


@pytest.fixture
async def cluster(tmp_path):
    addrs = {i: PeerAddr("127.0.0.1", free_port(), free_port()) for i in (1, 2, 3)}
    servers: dict[int, NodeServer] = {}

    async def start(i: int) -> NodeServer:
        s = NodeServer(i, addrs, tmp_path / f"n{i}", tick_ms=10, fsync=False)
        await s.start()
        servers[i] = s
        return s

    for i in addrs:
        await start(i)
    yield addrs, servers, start
    for s in servers.values():
        await s.stop()


async def test_put_get_cas_through_any_node(cluster):
    addrs, servers, _ = cluster
    await wait_for_leader(servers)
    async with Client([a.http_url for a in addrs.values()]) as c:
        await c.put("a", "1")
        assert await c.get("a") == "1"
        assert await c.cas("a", "1", "2") is True
        assert await c.cas("a", "1", "3") is False
        assert await c.get("a") == "2"
        await c.delete("a")
        assert await c.get("a") is None


async def test_survives_leader_failure_and_restart(cluster):
    addrs, servers, start = cluster
    leader = await wait_for_leader(servers)
    urls = [a.http_url for a in addrs.values()]
    async with Client(urls) as c:
        for i in range(20):
            await c.put(f"k{i}", str(i))
        await servers.pop(leader).stop()
        await wait_for_leader(servers)
        await c.put("after", "failover")
        assert await c.get("k7") == "7"
        # The old leader rejoins from its WAL and catches up.
        restarted = await start(leader)
        for _ in range(200):
            if restarted.sm.get("after") == "failover":
                break
            await asyncio.sleep(0.02)
        assert restarted.sm.get("k19") == "19"
        assert restarted.sm.get("after") == "failover"
