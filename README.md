# LlamaIndex Tools Integration: Clawifi

`ClawifiToolSpec` gives a LlamaIndex agent web search and page reading through [Clawifi](https://clawifi.dev):

- `search(query, max_results=None, time_range=None)`: web search (`POST /search/free`); one `Document` per result. Its text is what the agent reads: title, URL, date when there is one, and snippet. `url`, `title`, `rank` and `published_at` are in metadata too.
- `fetch(url, query=None)`: read a page or PDF (`POST /fetch`) as Markdown, under its title and URL; with `query`, only the passages that answer it.

Both tools have async versions and wrap the official [`clawifi`](https://pypi.org/project/clawifi/) SDK.

Source: <https://github.com/ReARCLabs/clawifi-llamaindex>

## Install

```bash
pip install llama-index-tools-clawifi
```

The agent example below also needs `pip install llama-index-llms-anthropic` and an `ANTHROPIC_API_KEY`.

## Credentials

An API key is required. Set `CLAWIFI_API_KEY`, or pass `api_key=`. A free account has 1,000 credits a month and needs no card: [sign up](https://clawifi.dev/signup). See [Authentication](https://clawifi.dev/docs/authentication).

```bash
export CLAWIFI_API_KEY="..."
```

You can create the tool spec without a key, but calling a tool raises `ClawifiKeylessError`, a subclass of `clawifi.ClawifiError`, that asks for one. No request is sent.

## Usage

```python
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.anthropic import Anthropic
from llama_index.tools.clawifi import ClawifiToolSpec

tools = ClawifiToolSpec(max_results=5).to_tool_list()
agent = FunctionAgent(tools=tools, llm=Anthropic(model="claude-sonnet-5-5"))

response = await agent.run("What changed in the latest MCP specification?")
print(response)
```

Direct calls:

```python
spec = ClawifiToolSpec()
results = spec.search("Model Context Protocol", time_range="month")
page = spec.fetch(results[0].metadata["url"], query="who maintains it?")
print(page[0].text)
```

Options: `max_results` (default `5`; you can also change `spec.max_results` later), `max_chars` (default `20000`; longer pages are cut, which the text says at its end and `truncated` in metadata), `api_base`, and pre-built `client` / `async_client`.

### Clients and sessions

- **API key:** A call needs a key or a client you pass. With neither, the call raises `ClawifiKeylessError` and sends no request. A key of only whitespace counts as no key, whether it is passed as an argument or set in `CLAWIFI_API_KEY`.
- **Sync and async:** With a key, a mode whose client you did not pass is built with that key. It uses the `api_base` of the client you did pass, unless you set `api_base` yourself. Without a key, pass both `client` and `async_client` if you call both modes; if you pass only one, calls in the other mode raise `ClawifiClientConfigError`.
- **Closing:** `close()` closes the sync HTTP client, and the next call builds a new one. `aclose()` has nothing to close. A client you pass in is never closed.

## Development

```bash
pip install -e . pytest pytest-asyncio
pytest
```

The tests mock every HTTP call.

## License

MIT
