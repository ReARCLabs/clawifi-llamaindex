"""Without a key and without a client, a call fails clearly and sends nothing."""

from __future__ import annotations

import asyncio

import pytest

from llama_index.tools.clawifi import (
    ClawifiClientConfigError,
    ClawifiKeylessError,
    ClawifiToolSpec,
)
from tests.conftest import Router

CALLS = [
    pytest.param(lambda spec: spec.search("mcp"), id="search"),
    pytest.param(lambda spec: spec.fetch("https://example.com"), id="fetch"),
    pytest.param(lambda spec: asyncio.run(spec.asearch("mcp")), id="asearch"),
    pytest.param(lambda spec: asyncio.run(spec.afetch("https://example.com")), id="afetch"),
    pytest.param(lambda spec: spec.client, id="client"),
]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("key", [None, "", " \t "])
def test_no_key_raises_and_sends_nothing(
    call, key: str | None, router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:  # noqa: ANN001
    if key is not None:
        monkeypatch.setenv("CLAWIFI_API_KEY", key)
    with pytest.raises(ClawifiKeylessError) as info:
        call(ClawifiToolSpec(api_key=key))
    message = str(info.value)
    assert "CLAWIFI_API_KEY" in message
    assert "https://clawifi.dev/signup" in message
    assert "1,000 credits a month" in message and "no card" in message
    assert router.rest == []


async def test_no_key_through_the_tool_list(router: Router) -> None:
    tools = {t.metadata.name: t for t in ClawifiToolSpec().to_tool_list()}
    with pytest.raises(ClawifiKeylessError):
        tools["search"].call(query="mcp")
    with pytest.raises(ClawifiKeylessError):
        await tools["fetch"].acall(url="https://example.com")
    assert router.rest == []


def test_keyless_error_keeps_its_old_attributes() -> None:
    error = ClawifiKeylessError("no key")
    assert isinstance(error, ClawifiClientConfigError)
    assert (error.status, error.code, error.retry_after) == (None, None, None)
