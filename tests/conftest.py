"""Test setup: no test may reach the network, and no real key is read."""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def guard(*args: object, **kwargs: object) -> None:
        raise RuntimeError("network access is disabled in unit tests")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    monkeypatch.delenv("CLAWIFI_API_KEY", raising=False)
    monkeypatch.delenv("CLAWIFI_API_BASE", raising=False)


SEARCH_PAYLOAD = {
    "success": True,
    "results": [
        {"url": f"https://example.com/{i}", "title": f"T{i}", "snippet": f"s{i}", "rank": i}
        for i in range(1, 6)
    ],
    "errors": [],
}
FETCH_PAYLOAD = {
    "success": True,
    "content_status": "ok",
    "errors": [],
    "data": {"url": "https://example.com/", "title": "Example Domain", "content_markdown": "Body"},
}


class Router:
    """Records every request and answers it like the REST API."""

    def __init__(self) -> None:
        self.rest: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.rest.append(request)
        payload = SEARCH_PAYLOAD if request.url.path == "/search/free" else FETCH_PAYLOAD
        return httpx.Response(200, json=payload)


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> Router:
    """Route the default httpx transports to in-memory fakes (no network).

    Patching the transports, not the clients, keeps every client the code builds
    a default one. The async transport also behaves like a real connection pool:
    used from a second event loop it fails with "Event loop is closed".
    """
    route = Router()

    def handle_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        request.read()
        return route(request)

    async def handle_async_request(
        self: httpx.AsyncHTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        loop = asyncio.get_running_loop()
        seen = getattr(self, "_test_loop", None)
        if seen is None:
            self._test_loop = loop  # type: ignore[attr-defined]
        elif seen is not loop:
            raise RuntimeError("Event loop is closed")
        await request.aread()
        return route(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    return route
