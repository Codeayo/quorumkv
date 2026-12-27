"""Async HTTP client that finds the leader and retries safely.

Writes carry a client id and sequence number so a retry after a timeout or
leader change is applied at most once by the state machine's session table.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import aiohttp


class QuorumKVError(Exception):
    pass


class Client:
    def __init__(self, urls: list[str], timeout: float = 10.0, attempts: int = 30) -> None:
        self.urls = urls
        self.leader_url: str | None = None
        self.timeout = timeout
        self.attempts = attempts
        self.client_id = uuid.uuid4().hex[:12]
        self._seq = 0
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> Client:
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._session:
            await self._session.close()

    async def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        assert self._session is not None, "use 'async with Client(...)'"
        last: str = "no attempts made"
        for attempt in range(self.attempts):
            base = self.leader_url or self.urls[attempt % len(self.urls)]
            try:
                async with self._session.request(method, base + path, json=body) as r:
                    data = await r.json(content_type=None)
                    if r.status == 200:
                        self.leader_url = base
                        return data
                    if r.status == 421:
                        self.leader_url = data.get("leader_url")
                        last = "not leader"
                        if self.leader_url is None:
                            await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    if r.status in (503, 504):
                        last = data.get("error", str(r.status))
                    else:
                        raise QuorumKVError(f"{r.status}: {data}")
            except (TimeoutError, aiohttp.ClientError) as e:
                last = repr(e)
            self.leader_url = None
            await asyncio.sleep(min(0.05 * (attempt + 1), 0.5))
        raise QuorumKVError(f"gave up after {self.attempts} attempts: {last}")

    def _next(self) -> dict[str, Any]:
        self._seq += 1
        return {"client": self.client_id, "seq": self._seq}

    async def get(self, key: str) -> str | None:
        data = await self._call("GET", f"/kv/{key}")
        value: str | None = data["value"]
        return value

    async def put(self, key: str, value: str) -> None:
        await self._call("PUT", f"/kv/{key}", {"value": value, **self._next()})

    async def cas(self, key: str, expected: str | None, value: str | None) -> bool:
        data = await self._call(
            "POST", f"/kv/{key}/cas", {"expected": expected, "value": value, **self._next()}
        )
        return bool(data["swapped"])

    async def delete(self, key: str) -> None:
        await self._call("DELETE", f"/kv/{key}")
