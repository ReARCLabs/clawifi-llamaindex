"""Which client a call uses, and how specs close and copy (no network)."""

from __future__ import annotations

import asyncio
import copy
import pickle

import pytest
from clawifi import AsyncClawifi, Clawifi

from llama_index.tools.clawifi import ClawifiClientConfigError, ClawifiToolSpec
from tests.conftest import Router

URL = "https://example.com"

# Async clients must not stay bound to the first event loop --------------------------


def test_async_works_across_two_event_loops(router: Router) -> None:
    spec = ClawifiToolSpec(api_key="k")
    for _ in range(2):
        docs = asyncio.run(spec.afetch(URL))
        assert docs[0].metadata["title"] == "Example Domain"
    assert [r.url.path for r in router.rest] == ["/fetch", "/fetch"]


# One given client and no key: the other mode fails clearly ----------------------------


def test_only_sync_client_then_async_call_fails_clearly(router: Router) -> None:
    spec = ClawifiToolSpec(client=Clawifi(api_key="k"))
    with pytest.raises(ClawifiClientConfigError, match="Pass async_client too"):
        asyncio.run(spec.afetch(URL))
    assert router.rest == []


@pytest.mark.parametrize("key", [None, "  "])
def test_only_async_client_then_sync_call_fails_clearly(key: str | None, router: Router) -> None:
    spec = ClawifiToolSpec(api_key=key, async_client=AsyncClawifi(api_key="k"))
    with pytest.raises(ClawifiClientConfigError, match="Pass client too"):
        spec.search("mcp")
    assert router.rest == []


# A key builds every client that was not given ----------------------------------------


def test_api_key_builds_both_modes(router: Router) -> None:
    spec = ClawifiToolSpec(api_key="k")
    assert spec.client is spec.client  # the spec keeps the client it built
    spec.fetch(URL)
    asyncio.run(spec.afetch(URL))
    assert [r.headers["authorization"] for r in router.rest] == ["Bearer k", "Bearer k"]


def test_env_key_and_only_sync_client_async_call_uses_the_key(
    router: Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAWIFI_API_KEY", "env-key")
    asyncio.run(ClawifiToolSpec(client=Clawifi(api_key="sync")).afetch(URL))
    assert router.rest[0].headers["authorization"] == "Bearer env-key"


def test_built_clients_copy_the_given_api_base(router: Router) -> None:
    sync = Clawifi(api_key="s", api_base="https://alt2.example")
    ClawifiToolSpec(
        api_key="k", async_client=AsyncClawifi(api_key="a", api_base="https://alt.example")
    ).fetch(URL)
    asyncio.run(ClawifiToolSpec(api_key="k", client=sync).afetch(URL))
    asyncio.run(
        ClawifiToolSpec(api_key="k", client=sync, api_base="https://own.example").afetch(URL)
    )
    assert [r.url.host for r in router.rest] == ["alt.example", "alt2.example", "own.example"]
    assert all(r.headers["authorization"] == "Bearer k" for r in router.rest)


def test_max_results_can_be_set_later() -> None:
    spec = ClawifiToolSpec()
    assert spec.max_results == 5
    spec.max_results = 10
    assert spec.max_results == 10
    spec.max_results = None  # back to the default
    assert spec.max_results == 5


# Closing and copying -----------------------------------------------------------------


def test_close_then_fetch_works(router: Router) -> None:
    spec = ClawifiToolSpec(api_key="k")
    spec.fetch(URL)
    spec.close()
    assert spec.fetch(URL)[0].text.endswith("Body")
    spec.close()
    asyncio.run(spec.aclose())


COPIES = [
    pytest.param(copy.deepcopy, id="deepcopy"),
    pytest.param(lambda spec: pickle.loads(pickle.dumps(spec)), id="pickle"),
]


@pytest.mark.parametrize("make_copy", COPIES)
def test_specs_copy_fresh_and_after_a_call(make_copy, router: Router) -> None:  # noqa: ANN001
    assert make_copy(ClawifiToolSpec(max_results=7)).max_results == 7
    spec = ClawifiToolSpec(api_key="k")
    spec.fetch(URL)
    clone = make_copy(spec)
    assert clone._sync is None  # left out of the copy, rebuilt on demand
    assert clone.fetch(URL)[0].text.endswith("Body")
