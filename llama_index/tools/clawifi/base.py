"""Clawifi tool spec for LlamaIndex: web search and page reading."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, List, Optional

from llama_index.core.schema import Document
from llama_index.core.tools.tool_spec.base import BaseToolSpec

from clawifi import AsyncClawifi, Clawifi
from llama_index.tools.clawifi._auth import CLIENT_LOCK, no_key_error, resolve_key

DEFAULT_MAX_CHARS = 20_000
DEFAULT_MAX_RESULTS = 5


def _agent_text(item: dict, body: str) -> str:
    """Title, address, date and body as one text.

    An agent is given a Document's text and not its metadata, so what it needs to cite
    or open the page stands here too.
    """
    date = item.get("published_at")
    lines = [item.get("title"), item.get("url"), f"Published: {date}" if date else None]
    return "\n".join([str(line) for line in lines if line] + ([body] if body else []))


class ClawifiToolSpec(BaseToolSpec):
    """Clawifi web search and page reading.

    ``search`` calls ``POST /search/free`` and ``fetch`` calls ``POST /fetch`` through
    the official ``clawifi`` SDK. They need an API key (``api_key`` or
    ``CLAWIFI_API_KEY``) or a pre-built client; without either, a call raises
    ``ClawifiKeylessError`` before any request is sent.
    """

    spec_functions = [("search", "asearch"), ("fetch", "afetch")]

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        max_results: Optional[int] = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        api_base: Optional[str] = None,
        client: Optional[Clawifi] = None,
        async_client: Optional[AsyncClawifi] = None,
    ) -> None:
        self._api_key = api_key
        self._api_base = api_base
        # None means the default of 5.
        self._max_results: Optional[int] = max_results
        self.max_chars = max_chars
        # Clients the user passed in.
        self._client = client
        self._async_client = async_client
        # A sync client this spec built itself (lazily, on first use).
        self._sync: Optional[Clawifi] = None

    def __getstate__(self) -> dict:
        # Copies and pickles leave out the sync REST client the spec built itself;
        # they build their own when needed.
        state = self.__dict__.copy()
        state["_sync"] = None
        return state

    @property
    def max_results(self) -> int:
        """Default result count; 5 unless set."""
        return self._max_results if self._max_results is not None else DEFAULT_MAX_RESULTS

    @max_results.setter
    def max_results(self, value: Optional[int]) -> None:
        self._max_results = value

    @property
    def client(self) -> Clawifi:
        """The sync REST client: the one passed in, else one built (and kept) by the spec.

        Raises ``ClawifiClientConfigError`` when there is no key to build one with.
        """
        if self._client is not None:
            return self._client
        with CLIENT_LOCK:
            if self._sync is None:
                key = self._key()
                if key is None:
                    raise no_key_error("client", other_given=self._async_client is not None)
                self._sync = Clawifi(api_key=key, api_base=self._base_from(self._async_client))
            return self._sync

    @asynccontextmanager
    async def _async_rest(self) -> AsyncIterator[AsyncClawifi]:
        """Yield an async REST client bound to the running event loop.

        A client passed as ``async_client`` is used as is. Otherwise a new one is
        opened for this call and closed after it, so nothing stays bound to an
        event loop that ``asyncio.run`` has already closed.
        """
        if self._async_client is not None:
            yield self._async_client
            return
        key = self._key()
        if key is None:
            raise no_key_error("async_client", other_given=self._client is not None)
        client = AsyncClawifi(api_key=key, api_base=self._base_from(self._client))
        try:
            yield client
        finally:
            await client.aclose()

    def close(self) -> None:
        """Close the sync HTTP client this spec built; the next call builds a new one."""
        with CLIENT_LOCK:
            sync, self._sync = self._sync, None
        if sync is not None:
            sync.close()

    async def aclose(self) -> None:
        """Kept for symmetry: async calls already close their own clients."""

    def _key(self) -> Optional[str]:
        """The API key (argument, else CLAWIFI_API_KEY), or None; whitespace means none."""
        return resolve_key(self._api_key)

    def _base_from(self, given: Any) -> Optional[str]:
        """API base for a client built with the key: the spec's, else the given client's."""
        if self._api_base:
            return self._api_base
        return given.config.api_base if given is not None else None

    # -- search -------------------------------------------------------------

    def _search_body(self, max_results: Optional[int], time_range: Optional[str]) -> dict:
        body: dict[str, Any] = {"max_results": max_results or self.max_results}
        if time_range:
            body["time_range"] = time_range
        return body

    @staticmethod
    def _search_docs(response: dict) -> List[Document]:
        if not response.get("success", True) and not response.get("results"):
            raise RuntimeError(f"Clawifi search failed: {response.get('errors') or []}")
        docs = []
        for item in response.get("results") or []:
            if not isinstance(item, dict):
                continue
            metadata = {
                k: item[k]
                for k in ("url", "title", "rank", "published_at")
                if item.get(k) is not None
            }
            docs.append(
                Document(text=_agent_text(metadata, item.get("snippet") or ""), metadata=metadata)
            )
        return docs

    def search(
        self, query: str, max_results: Optional[int] = None, time_range: Optional[str] = None
    ) -> List[Document]:
        """
        Search the web and return results with title, url and snippet.

        Args:
            query: The search query.
            max_results: How many results to return.
            time_range: Optional recent period: "day", "week", "month" or "year".

        """
        body = self._search_body(max_results, time_range)
        return self._search_docs(self.client.search_free(query, **body))

    async def asearch(
        self, query: str, max_results: Optional[int] = None, time_range: Optional[str] = None
    ) -> List[Document]:
        """
        Search the web and return results with title, url and snippet.

        Args:
            query: The search query.
            max_results: How many results to return.
            time_range: Optional recent period: "day", "week", "month" or "year".

        """
        body = self._search_body(max_results, time_range)
        async with self._async_rest() as client:
            return self._search_docs(await client.search_free(query, **body))

    # -- fetch --------------------------------------------------------------

    def _fetch_doc(self, response: dict) -> List[Document]:
        if not response.get("success", True):
            raise RuntimeError(
                f"Clawifi could not read the page ({response.get('content_status')}): "
                f"{response.get('errors') or []}"
            )
        data = response.get("data") or {}
        content = data.get("content_markdown") or ""
        metadata = {
            "url": data.get("url") or data.get("source_url"),
            "title": data.get("title"),
            "content_status": response.get("content_status"),
        }
        if len(content) > self.max_chars:
            metadata["truncated"] = True
        metadata = {k: v for k, v in metadata.items() if v is not None}
        text = _agent_text(metadata, "\n" + content[: self.max_chars])
        if metadata.get("truncated"):
            text += f"\n\n[cut to {self.max_chars} of {len(content)} characters]"
        return [Document(text=text, metadata=metadata)]

    def fetch(self, url: str, query: Optional[str] = None) -> List[Document]:
        """
        Read a web page or PDF and return its title, url and main content as Markdown.

        Args:
            url: The URL of the page or PDF to read.
            query: Optional question; when set, only the passages that answer it are returned.

        """
        response = self.client.fetch(url, **({"query": query} if query else {}))
        return self._fetch_doc(response)

    async def afetch(self, url: str, query: Optional[str] = None) -> List[Document]:
        """
        Read a web page or PDF and return its title, url and main content as Markdown.

        Args:
            url: The URL of the page or PDF to read.
            query: Optional question; when set, only the passages that answer it are returned.

        """
        async with self._async_rest() as client:
            response = await client.fetch(url, **({"query": query} if query else {}))
        return self._fetch_doc(response)
