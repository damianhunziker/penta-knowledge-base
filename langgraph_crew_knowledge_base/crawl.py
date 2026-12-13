#!/usr/bin/env python3
"""Fetch a document that only exists as a web page — through crawl4ai.

Why this module exists
----------------------
:mod:`fetch` downloads a document with ``urllib`` from an allowlisted host. That
covers the open-access PDFs, but not the two cases that kept a real discovery run
from installing anything:

* a publisher that answers **403** to a plain request (``science.org``,
  ``wiley.com``, ``rsc.org``) while a headless browser gets the article;
* a repository whose PDF link answers with an **HTML challenge page** instead of
  bytes (``pmc.ncbi.nlm.nih.gov``) — the file is behind a script.

The operator's crawler (`crawl4ai`, served by the MCP gateway) renders such a
page in a real browser and returns its markdown. That markdown is a document in
the only sense the corpus cares about: text with a source and a licence.

Security — this is a second transport, not a second allowlist
------------------------------------------------------------
The crawler runs in its own container and does its own network egress, so the
address checks in :mod:`fetch` (private ranges, DNS pinning) cannot be applied to
it. What *is* applied, and what actually keeps the reach bounded:

1. the target host must be on ``policies/knowledge-fetch.yaml`` **before** the
   crawl starts (:func:`fetch.check_url`), and
2. the URL the crawler ended up on (after its own redirects) is checked again,
   and a result that left the allowlist is thrown away and reported.

So the set of reachable hosts is the same set; only the transport changes. The
crawler is opt-in per policy (``fetch.crawl4ai.enabled``) because it is a
different kind of egress, and a policy without it fails closed with the reason.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import re
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

#: How much markdown one document may bring. A paper is far below this; the cap
#: exists so a crawled "next 400 pages" index cannot fill the vault.
DEFAULT_MAX_CHARS = 400_000

#: A page that has no readable body is a failure, not a document.
MIN_USEFUL_CHARS = 400


class CrawlUnavailable(RuntimeError):
    """The crawler is not configured, not reachable, or not enabled."""


def _run(coro_factory: Callable[[], Any]) -> Any:
    """Run a coroutine, whether or not a loop is already running.

    Discovery is async, so :func:`crawl_markdown` is often reached from inside a
    running loop — where ``asyncio.run`` raises. The client then gets its own
    loop in a worker thread instead of an event-loop error bubbling into a
    download.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(coro_factory())).result()


async def _crawl(
    url: str, *, server_url: str, tool: str, timeout_s: float
) -> Dict[str, Any]:
    """Call the crawler's MCP tool once and return its JSON payload."""
    try:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except Exception as exc:  # noqa: BLE001 - a missing client is reported
        raise CrawlUnavailable(
            f"the MCP client is not installed ({type(exc).__name__}: {exc})"
        )

    async with streamable_http_client(server_url) as streams:
        # The reader/writer pair moved between MCP versions: 2-tuple and
        # 3-tuple are both in the wild, so take what the client yields.
        read_stream, write_stream = streams[0], streams[1]
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await asyncio.wait_for(
                session.call_tool(tool, {"urls": [url]}), timeout=timeout_s
            )

    text = "".join(getattr(part, "text", "") or "" for part in result.content)
    payload = _payload_of(text)
    if not isinstance(payload, dict):
        raise CrawlUnavailable(
            f"the crawler answered with something that is not JSON ({text[:120]!r})"
        )
    return payload


def _payload_of(text: str) -> Any:
    """The JSON object a crawler answer carries.

    The tool wraps its result in prose (``Crawled 1 URLs:``). The object starts
    at the first ``{``; a broken wrapper must not be mistaken for content.
    """
    start = text.find("{")
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except ValueError:
        return None


def _first_result(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    results = payload.get("results")
    if isinstance(results, list) and results and isinstance(results[0], dict):
        return results[0]
    return None


def _markdown_of(result: Dict[str, Any]) -> str:
    """The readable text of a crawled result (crawl4ai nests it two ways)."""
    markdown = result.get("markdown")
    if isinstance(markdown, dict):
        for key in ("fit_markdown", "raw_markdown", "markdown_with_citations"):
            value = markdown.get(key)
            if isinstance(value, str) and value.strip():
                return value
    if isinstance(markdown, str) and markdown.strip():
        return markdown
    for key in ("extracted_content", "cleaned_html", "html"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def crawl_markdown(
    url: str,
    *,
    server_url: str,
    tool: str = "crawl",
    timeout_s: float = 120.0,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> Tuple[Dict[str, Any], str]:
    """Crawl ``url`` and return ``({"markdown", "final_url", "title", …}, "")``.

    ``(info, error)`` — the error names what happened, so the refusal that
    reaches the operator can say "the crawler rendered the page but it was
    empty" instead of "not downloadable".
    """
    if not server_url:
        return {}, (
            "no crawler is configured — set fetch.crawl4ai.url in "
            "policies/knowledge-fetch.yaml to read pages that are not PDFs"
        )
    try:
        payload = _run(
            lambda: _crawl(
                url, server_url=server_url, tool=tool, timeout_s=timeout_s
            )
        )
    except asyncio.TimeoutError:
        return {}, f"the crawler did not finish within {timeout_s:.0f}s"
    except CrawlUnavailable as exc:
        return {}, str(exc)
    except Exception as exc:  # noqa: BLE001 - a failed crawl is reported, not raised
        return {}, f"the crawler failed: {type(exc).__name__}: {_short(exc)}"

    if not isinstance(payload, dict):
        return {}, "the crawler answered with something that is not JSON"
    result = _first_result(payload)
    if result is None:
        return {}, f"the crawler returned no result for {url}"
    if not result.get("success"):
        detail = str(result.get("error_message") or "").strip()
        return {}, (
            f"the crawler could not render the page"
            + (f": {detail[:200]}" if detail else "")
        )
    status = result.get("status_code")
    if isinstance(status, int) and status >= 400:
        return {}, f"the crawler's request answered HTTP {status}"

    markdown = _markdown_of(result)
    if len(markdown.strip()) < MIN_USEFUL_CHARS:
        return {}, (
            f"the crawler rendered the page but found no readable text "
            f"({len(markdown.strip())} characters)"
        )
    if len(markdown) > max_chars:
        logger.warning(
            "[KNOWLEDGE_CRAWL] %s produced %d characters; keeping the first %d",
            url, len(markdown), max_chars,
        )
        markdown = markdown[:max_chars]

    metadata = result.get("metadata") or {}
    return {
        "markdown": markdown,
        "final_url": str(result.get("redirected_url") or result.get("url") or url),
        "title": str(metadata.get("title") or ""),
        "status_code": status,
        "chars": len(markdown),
        "tool": tool,
    }, ""


def _short(exc: BaseException) -> str:
    """One line of an exception, for a message an operator reads."""
    text = re.sub(r"\s+", " ", str(exc)).strip()
    return text[:200] or type(exc).__name__


__all__ = ["CrawlUnavailable", "crawl_markdown", "DEFAULT_MAX_CHARS"]
