"""Command line: run a node, query a cluster, run the simulator or a benchmark."""

from __future__ import annotations

import argparse
import asyncio
import logging
import statistics
import sys
import time

from .client import Client
from .server.node_server import NodeServer, parse_cluster
from .sim.simulator import SimConfig, Simulation


async def _serve(args: argparse.Namespace) -> None:
    server = NodeServer(
        args.id,
        parse_cluster(args.cluster),
        args.data,
        tick_ms=args.tick_ms,
        fsync=not args.no_fsync,
    )
    await server.start()
    try:
        await asyncio.Event().wait()
    finally:
        await server.stop()


async def _kv(args: argparse.Namespace) -> None:
    async with Client(args.urls.split(",")) as c:
        if args.cmd == "get":
            print(await c.get(args.key))
        elif args.cmd == "put":
            await c.put(args.key, args.value)
            print("OK")
        elif args.cmd == "cas":
            expected = None if args.expected == "-" else args.expected
            print("swapped" if await c.cas(args.key, expected, args.value) else "not swapped")
        elif args.cmd == "delete":
            await c.delete(args.key)
            print("OK")


def _sim(args: argparse.Namespace) -> int:
    failed = []
    t0 = time.perf_counter()
    ops = latencies = 0
    lat_all: list[int] = []
    for seed in range(args.start, args.start + args.seeds):
        cfg = SimConfig(nodes=args.nodes, steps=args.steps)
        r = Simulation(seed, cfg).run()
        ops += r.ops_completed
        lat_all.extend(r.commit_latency_steps)
        if not r.ok:
            failed.append(seed)
            print(f"seed {seed} FAILED: {r.error}")
        elif args.verbose:
            print(
                f"seed {seed} ok: {r.ops_completed} ops, {r.leaders_elected} leaders, "
                f"{r.crashes} crashes, {r.partitions} partitions"
            )
    latencies = len(lat_all)
    dt = time.perf_counter() - t0
    p50 = statistics.median(lat_all) if lat_all else 0
    print(
        f"{args.seeds - len(failed)}/{args.seeds} seeds passed in {dt:.1f}s; "
        f"{ops} linearizable ops checked; median op latency {p50} ticks over {latencies} ops"
    )
    return 1 if failed else 0


async def _bench(args: argparse.Namespace) -> None:
    urls = args.urls.split(",")
    lat: list[float] = []

    async def worker(n: int) -> None:
        async with Client(urls) as c:
            for i in range(args.ops // args.concurrency):
                t = time.perf_counter()
                await c.put(f"bench-{n}-{i % 100}", "x" * args.value_size)
                lat.append(time.perf_counter() - t)

    t0 = time.perf_counter()
    await asyncio.gather(*(worker(n) for n in range(args.concurrency)))
    dt = time.perf_counter() - t0
    lat.sort()
    print(
        f"{len(lat)} writes in {dt:.2f}s = {len(lat) / dt:.0f} ops/s; "
        f"p50 {lat[len(lat) // 2] * 1000:.1f} ms, p99 {lat[int(len(lat) * 0.99)] * 1000:.1f} ms"
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="quorumkv")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="run one cluster node")
    s.add_argument("--id", type=int, required=True)
    s.add_argument("--cluster", required=True, help="1=host:raft_port:http_port,2=...")
    s.add_argument("--data", required=True, help="directory for the WAL and snapshots")
    s.add_argument("--tick-ms", type=int, default=50)
    s.add_argument("--no-fsync", action="store_true", help="faster, NOT crash safe")

    for name in ("get", "put", "cas", "delete"):
        k = sub.add_parser(name)
        k.add_argument(
            "--urls", default="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003"
        )
        k.add_argument("key")
        if name == "put":
            k.add_argument("value")
        if name == "cas":
            k.add_argument("expected", help="'-' for 'key must not exist'")
            k.add_argument("value")

    m = sub.add_parser("sim", help="run deterministic fault simulations")
    m.add_argument("--seeds", type=int, default=100)
    m.add_argument("--start", type=int, default=0)
    m.add_argument("--nodes", type=int, default=5)
    m.add_argument("--steps", type=int, default=2000)
    m.add_argument("-v", "--verbose", action="store_true")

    b = sub.add_parser("bench", help="write throughput against a running cluster")
    b.add_argument(
        "--urls", default="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003"
    )
    b.add_argument("--ops", type=int, default=2000)
    b.add_argument("--concurrency", type=int, default=16)
    b.add_argument("--value-size", type=int, default=100)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.command == "serve":
        asyncio.run(_serve(args))
    elif args.command == "sim":
        return _sim(args)
    elif args.command == "bench":
        asyncio.run(_bench(args))
    else:
        args.cmd = args.command
        asyncio.run(_kv(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
