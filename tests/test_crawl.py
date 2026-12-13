#!/usr/bin/env python3
"""The crawler transport: a second way to fetch, never a second allowlist.

Two real candidates made this necessary. ``science.org`` answered the plain
download with **403** and ``pmc.ncbi.nlm.nih.gov`` answered the PDF link with an
**HTML challenge page** — both are open access, but their bytes only exist for a
browser. The operator's ``crawl4ai`` renders the page into markdown, which is a
document like any other: it lands in ``_incoming`` and the licence gate decides.

What must never happen is a crawl becoming a hole in the egress allowlist. So
these tests pin both halves:

* the page host is checked before the crawl, and
* the URL the crawler *ended* on is checked again — off-list means the text is
  thrown away, not stored.
"""

import json

import pytest

from langgraph_crew_knowledge_base import crawl as C
from langgraph_crew_knowledge_base import fetch as F


def _policy(**overrides):
    base = dict(
        allowed_hosts=("example.org", "*.example.org", "pmc.ncbi.nlm.nih.gov",
                       "www.science.org"),
        crawl_enabled=True,
        crawl_url="http://crawler.invalid:19021/mcp",
        crawl_tool="crawl",
        crawl_timeout_s=30.0,
        crawl_max_chars=10_000,
        dest_prefix="",
    )
    base.update(overrides)
    return F.FetchPolicy(**base)


ARTICLE = "# A paper\n\n" + ("This is the body of a real article. " * 40)


def _answer(markdown=ARTICLE, *, final_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
            success=True, status=200, metadata=None):
    """What the crawler tool returns, in the shape the MCP server uses."""
    payload = {
        "success": True,
        "results": [
            {
                "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
                "success": success,
                "status_code": status,
                "error_message": "" if success else "browser crashed",
                "redirected_url": final_url,
                "metadata": metadata if metadata is not None else {"title": "A paper"},
                "markdown": {
                    "raw_markdown": markdown,
                    "fit_markdown": "",
                    "markdown_with_citations": "",
                },
            }
        ],
    }
    return "Crawled 1 URLs:\n\n" + json.dumps(payload)


class TestTheCrawlerIsCalled:
    def test_the_markdown_and_the_url_come_back(self, monkeypatch):
        seen = {}

        async def fake_crawl(url, *, server_url, tool, timeout_s):
            seen.update(url=url, server_url=server_url, tool=tool)
            return C._payload_of(_answer())

        monkeypatch.setattr(C, "_crawl", fake_crawl)

        info, error = C.crawl_markdown(
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
            server_url="http://crawler.invalid:19021/mcp",
        )

        assert error == ""
        assert info["markdown"].startswith("# A paper")
        assert info["title"] == "A paper"
        assert info["final_url"].startswith("https://pmc.ncbi.nlm.nih.gov/")
        assert seen["tool"] == "crawl"

    def test_no_crawler_configured_is_reported(self):
        info, error = C.crawl_markdown("https://example.org/x", server_url="")

        assert info == {}
        assert "no crawler is configured" in error

    def test_an_error_answer_is_reported_with_its_cause(self, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer(success=False))

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        info, error = C.crawl_markdown("https://example.org/x",
                                       server_url="http://c:1/mcp")

        assert info == {}
        assert "could not render the page" in error
        assert "browser crashed" in error

    def test_a_403_from_the_browser_is_reported_as_such(self, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer(status=403))

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        info, error = C.crawl_markdown("https://www.science.org/doi/x",
                                       server_url="http://c:1/mcp")

        assert info == {}
        assert "HTTP 403" in error

    def test_an_empty_page_is_not_a_document(self, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer(markdown="<html></html>"))

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        info, error = C.crawl_markdown("https://example.org/x",
                                       server_url="http://c:1/mcp")

        assert info == {}
        assert "no readable text" in error

    def test_a_prose_wrapper_without_json_is_a_failure(self, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of("Crawled 1 URLs: <html>oops</html>")

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        info, error = C.crawl_markdown("https://example.org/x",
                                       server_url="http://c:1/mcp")

        assert info == {}
        assert "not JSON" in error


class TestTheAllowlistStillApplies:
    def test_a_page_off_the_list_is_not_crawled(self, tmp_path, monkeypatch):
        called = []

        async def fake_crawl(url, **kwargs):
            called.append(url)
            return C._payload_of(_answer())

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(dest_prefix=str(tmp_path))

        info, error = F._crawl_open_access(
            {"landing_page_url": "https://not-allowed.invalid/paper",
             "title": "Paper"},
            policy, fallback_url="", title="Paper", attempts=[],
        )

        assert info is None
        assert called == [], "an unlisted host must never reach the browser"
        assert "not on the fetch allowlist" in error

    def test_a_redirect_off_the_list_discards_the_text(self, tmp_path, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(
                _answer(final_url="https://not-allowed.invalid/served.pdf")
            )

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(dest_prefix=str(tmp_path))

        info, error = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="Paper", attempts=[],
        )

        assert info is None, "text fetched from an unlisted host is not stored"
        assert not (tmp_path / "Knowledge").exists()
        assert "not on the allowlist" in error

    def test_a_disabled_crawler_says_so_instead_of_falling_back_silently(
        self, tmp_path, monkeypatch
    ):
        called = []

        async def fake_crawl(url, **kwargs):
            called.append(url)

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(crawl_enabled=False, dest_prefix=str(tmp_path))

        info, error = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="Paper", attempts=[],
        )

        assert info is None
        assert called == []
        assert "no crawler is enabled" in error


class TestACrawlFailureIsAFailure:
    def test_an_empty_answer_is_not_a_document_without_a_url(
        self, tmp_path, monkeypatch
    ):
        """``crawl_markdown`` answers ``({}, reason)``; that is not a result.

        It used to be indexed as one, and the lookup of ``final_url`` raised a
        KeyError out of the download path — a crash instead of a refusal.
        """
        monkeypatch.setattr(
            C, "crawl_markdown",
            lambda url, **kwargs: ({}, "the crawler failed: HTTP 500"),
        )
        policy = _policy(dest_prefix=str(tmp_path))

        info, error = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="Paper", attempts=[],
        )

        assert info is None
        assert "HTTP 500" in error
        assert not (tmp_path / "Knowledge").exists()


class TestTheCrawledTextIsStored:
    def test_the_page_lands_in_the_incoming_folder(self, tmp_path, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer())

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(dest_prefix=str(tmp_path / "incoming"))

        info, error = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="A paper", attempts=[],
        )

        assert error == ""
        assert info["kind"] == "text"
        assert info["root_ref"].endswith(".md")
        assert info["crawled_from"].startswith("https://pmc.ncbi")
        stored = open(info["path"], encoding="utf-8").read()
        assert stored.startswith("# A paper")
        assert "This is the body of a real article" in stored

    def test_the_file_is_named_after_its_content(self, tmp_path, monkeypatch):
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer())

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(dest_prefix=str(tmp_path / "incoming"))

        first, _ = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="A paper", attempts=[],
        )
        second, _ = F._crawl_open_access(
            {"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"},
            policy, fallback_url="", title="A paper", attempts=[],
        )

        assert first["sha256"] == second["sha256"], "the hash is of the content"
        assert first["path"] == second["path"], "the same page does not duplicate"


class TestTheLicenceComesFromTheRegister:
    def test_a_crawled_paper_keeps_the_licence_the_source_states(
        self, tmp_path, monkeypatch
    ):
        """The console must not report a crawl as an unlicensed document."""
        async def fake_crawl(url, **kwargs):
            return C._payload_of(_answer())

        monkeypatch.setattr(C, "_crawl", fake_crawl)
        policy = _policy(dest_prefix=str(tmp_path / "incoming"))
        record = {
            "doi": "10.1073/pnas.2320242121",
            "is_oa": True,
            "oa_status": "hybrid",
            "license": "cc-by",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "pdf_urls": [],
            "landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
            "source": "openalex",
        }

        crawled, error = F._crawl_open_access(
            record, policy, fallback_url="", title="Paper", attempts=[],
        )
        assert error == ""

        enriched = F._enrich_open_access(crawled, "10.1073/pnas.2320242121",
                                         policy, [], record=record)
        assert enriched["license"] == "cc-by"
        assert enriched["license_authority"] == "openalex"
        assert enriched["kind"] == "text"


class TestTheRunReachesTheCrawlerOnlyAfterThePdfs:
    def test_a_crawled_candidate_is_installed_like_a_download(self, monkeypatch):
        """``fetch_document`` falls through to the crawler when no PDF answers."""
        from langgraph_crew_knowledge_base import decisions

        calls = []

        def fake_fetch(decision):
            calls.append(decision.title)
            return decision, "", {
                "status": "downloaded",
                "root_ref": "project-vault:Knowledge/_incoming/x.md",
                "kind": "text",
                "license": "cc-by",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_authority": "openalex",
            }

        installed = []

        def fake_install(decision, *, license, license_url, approval_id):
            installed.append((decision.source, license))
            return {"status": "indexed", "book_id": "b1", "chunks": 5}

        monkeypatch.setattr(decisions, "_fetch", fake_fetch)
        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")

        report = {
            "round2_web": {
                "candidates": [
                    {"title": "PMC paper", "url": "https://doi.org/10.1/x",
                     "license": "CC-BY-4.0",
                     "license_url": "https://creativecommons.org/licenses/by/4.0/"}
                ],
                "needs_decision": [],
            },
            "round3_installed": {"chunked": [], "assigned": [], "skipped": []},
        }

        import asyncio

        summary = asyncio.run(
            decisions.settle_open_decisions(report, ask_human=False)
        )

        assert calls == ["PMC paper"]
        assert installed and installed[0][1] == "cc-by"
        assert summary["auto_installed"] == 1


class TestThePayloadParser:
    @pytest.mark.parametrize(
        "text",
        ["", "no braces at all", "Crawled 1 URLs:\n\n{broken"],
    )
    def test_a_payload_that_is_not_json_is_none(self, text):
        assert C._payload_of(text) is None

    def test_the_markdown_falls_back_through_the_nested_keys(self):
        result = {"markdown": {"raw_markdown": "", "fit_markdown": "",
                               "markdown_with_citations": "cited"}}
        assert C._markdown_of(result) == "cited"

    def test_a_plain_string_markdown_is_accepted(self):
        assert C._markdown_of({"markdown": "plain"}) == "plain"
