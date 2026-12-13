#!/usr/bin/env python3
"""A DOI is not a document: resolve it, then take the copy that exists.

The report that started this shipped twelve candidates whose "direct links" were
``doi.org`` links to publisher landing pages. Ten of them answered 403 or an HTML
challenge page, so a download step that trusted the link downloaded nothing and
reported twelve downloads. The fix has three parts, and each is pinned here:

* the DOI is resolved through the open-access register, which also states the
  **licence** (the authority, not the scout's guess);
* the deposited full text (Europe PMC JATS) is tried when every PDF link refuses;
* a work that is not open access is refused, not retried.

The last one matters most: ``is_oa: false`` means there is no legal copy, and
downloading one anyway would be a licence violation dressed up as diligence.
"""

import json

import pytest

from langgraph_crew_knowledge_base import fetch as F

DOI = "10.1073/pnas.2320242121"


class _Response:
    def __init__(self, body: bytes, content_type: str,
                 url: str = "https://example.org/"):
        self._body = body
        self._pos = 0
        self.headers = {"Content-Type": content_type}
        self.url = url

    def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._body):
            return b""
        end = len(self._body) if size is None or size < 0 else self._pos + size
        block = self._body[self._pos:end]
        self._pos += len(block)
        return block

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


WORK = {
    "doi": f"https://doi.org/{DOI}",
    "title": "Active matter in a box",
    "open_access": {"is_oa": True, "oa_status": "hybrid",
                    "oa_url": "https://example.org/paper.pdf"},
    "primary_location": {"license": "cc-by",
                         "landing_page_url": f"https://doi.org/{DOI}"},
    "best_oa_location": {"pdf_url": "https://example.org/paper.pdf"},
    "locations": [
        {"pdf_url": "https://example.org/paper.pdf",
         "landing_page_url": f"https://doi.org/{DOI}"},
        {"pdf_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11067030/pdf/x.pdf",
         "landing_page_url": "https://www.example.org/article"},
    ],
    "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11067030"},
}


def _policy(**overrides):
    values = dict(
        allowed_hosts=("example.org", "*.example.org", "api.openalex.org",
                       "pmc.ncbi.nlm.nih.gov", "www.ebi.ac.uk"),
        allow_http=False,
        max_bytes=10_000_000,
        timeout_s=5,
        dest_prefix="project-vault:Knowledge/_incoming",
        resolve_dns=False,
        origin="policy",
        source_file=str(F.POLICY_FILE),
        crawl_enabled=False,
    )
    values.update(overrides)
    return F.FetchPolicy(**values)


@pytest.fixture
def vault(tmp_path, monkeypatch):
    from langgraph_crew_knowledge_base import ingest as I

    monkeypatch.setattr(I, "_get_vault_path_for_root", lambda name: str(tmp_path))
    monkeypatch.setattr(I, "_host_path", lambda p: p)
    return tmp_path


class TestDoiDiscovery:
    @pytest.mark.parametrize(
        "value, expected",
        [
            ("https://doi.org/10.1126/sciadv.adj7867", "10.1126/sciadv.adj7867"),
            ("doi:10.1073/pnas.2320242121", "10.1073/pnas.2320242121"),
            ("https://www.science.org/doi/pdf/10.1126/science.adc9150?download=true",
             "10.1126/science.adc9150"),
            ("10.1002/adma.74080.", "10.1002/adma.74080"),
            ("https://example.org/report.pdf", ""),
            ("", ""),
        ],
    )
    def test_a_doi_is_found_in_a_url_or_a_string(self, value, expected):
        assert F.doi_of(value) == expected

    def test_the_deed_url_is_built_from_the_family(self):
        assert F.licence_deed("cc-by") == "https://creativecommons.org/licenses/by/4.0/"
        assert F.licence_deed("cc-by-nc") == (
            "https://creativecommons.org/licenses/by-nc/4.0/"
        )
        assert F.licence_deed("cc-by-sa-3.0") == (
            "https://creativecommons.org/licenses/by-sa/3.0/"
        )
        assert F.licence_deed("closed") == ""


class TestTheRegisterIsTheAuthority:
    def test_the_licence_and_the_pdf_come_from_the_register(self, monkeypatch):
        _serve(monkeypatch, _Response(json.dumps(WORK).encode(), "application/json"))

        record, error = F.resolve_open_access(DOI, policy=_policy())

        assert error == ""
        assert record["license"] == "cc-by"
        assert record["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
        assert record["is_oa"] is True
        assert record["oa_status"] == "hybrid"
        assert record["pdf_urls"][0] == "https://example.org/paper.pdf"
        assert record["source"] == "openalex"

    def test_the_pmcid_comes_from_the_ids_or_from_a_pdf_link(self):
        assert F._pmcid_of(WORK) == "PMC11067030"
        no_ids = {**WORK, "ids": {}}
        assert F._pmcid_of(no_ids) == "PMC11067030"

    def test_a_doi_redirector_is_not_crawled(self):
        """``doi.org`` is a redirect, not a page — the crawler must not try it."""
        pages = F._landing_pages(WORK)
        assert all("doi.org" not in page for page in pages)
        assert "https://www.example.org/article" in pages

    def test_a_missing_resolver_is_reported_not_guessed(self, monkeypatch):
        _serve(monkeypatch, _Response(b"{}", "application/json"))
        record, error = F.resolve_open_access(
            "https://example.org/report.pdf", policy=_policy()
        )
        assert record == {}
        assert "no DOI" in error

    def test_a_404_is_a_document_nobody_deposited(self, monkeypatch):
        class Opener:
            def open(self, request, timeout=None):
                raise F.urllib.error.HTTPError(
                    "https://api.openalex.org/x", 404, "Not Found", {}, None
                )

        monkeypatch.setattr(F.urllib.request, "build_opener",
                            lambda *args, **kwargs: Opener())
        record, error = F.resolve_open_access("10.9999/nothing", policy=_policy())

        assert record == {}
        assert "not registered" in error


class _Opener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        return self.response


def _serve(monkeypatch, response) -> _Opener:
    """Answer the next ``urllib`` request with ``response`` (no network)."""
    opener = _Opener(response)
    monkeypatch.setattr(F.urllib.request, "build_opener",
                        lambda *args, **kwargs: opener)
    return opener


class TestTheDownloadChain:
    def test_a_closed_work_is_refused_before_any_download(self, vault, monkeypatch):
        closed = {**WORK,
                  "open_access": {"is_oa": False, "oa_status": "closed"}}
        monkeypatch.setattr(
            F, "resolve_open_access",
            lambda value, *, policy=None: (
                {"doi": DOI, "is_oa": False, "oa_status": "closed",
                 "license": "", "license_url": "", "pdf_urls": [],
                 "landing_pages": [], "source": "openalex"}, ""
            ),
        )
        downloads = []
        monkeypatch.setattr(
            F, "_download",
            lambda url, **kw: (downloads.append(url) or (None, "should not run")),
        )

        info, error = F.fetch_document(
            f"https://doi.org/{DOI}", policy=_policy()
        )

        assert info is None
        assert downloads == [], "no request for a work that is not open access"
        assert "not open access (closed)" in error

    def test_the_first_working_pdf_wins(self, vault, monkeypatch):
        monkeypatch.setattr(
            F, "resolve_open_access",
            lambda value, *, policy=None: (
                {"doi": DOI, "is_oa": True, "oa_status": "gold",
                 "license": "cc-by",
                 "license_url": "https://creativecommons.org/licenses/by/4.0/",
                 "pdf_urls": ["https://example.org/a.pdf", "https://example.org/b.pdf"],
                 "landing_pages": [], "source": "openalex"}, ""
            ),
        )
        seen = []

        def fake_download(url, **kwargs):
            seen.append(url)
            if url.endswith("a.pdf"):
                return None, "'example.org' answered HTTP 403 (Forbidden)"
            kwargs["attempts"].append({"url": url, "error": "ok"})
            return {"url": url, "final_url": url, "root_ref": "project-vault:Knowledge/_incoming/b.pdf",
                    "path": str(vault / "b.pdf"), "bytes": 10, "sha256": "x",
                    "kind": "pdf", "content_type": "application/pdf",
                    "policy": "policy"}, ""

        monkeypatch.setattr(F, "_download", fake_download)

        info, error = F.fetch_document(f"https://doi.org/{DOI}", policy=_policy())

        assert error == ""
        assert seen == ["https://example.org/a.pdf", "https://example.org/b.pdf"]
        assert info["license"] == "cc-by"
        assert info["license_authority"] == "openalex"
        assert info["resolved_from"] == DOI

    def test_the_deposited_full_text_is_tried_when_no_pdf_answers(
        self, vault, monkeypatch
    ):
        jats = (
            b"<article><front><article-meta><title-group>"
            b"<article-title>Title</article-title></title-group></article-meta></front>"
            b"<body><sec><title>Intro</title><p>"
            + b"real prose " * 40
            + b"</p></sec></body></article>"
        )
        monkeypatch.setattr(
            F, "resolve_open_access",
            lambda value, *, policy=None: (
                {"doi": DOI, "is_oa": True, "oa_status": "hybrid",
                 "license": "cc-by",
                 "license_url": "https://creativecommons.org/licenses/by/4.0/",
                 "pdf_urls": ["https://example.org/a.pdf"],
                 "landing_pages": [], "pmcid": "PMC11067030",
                 "source": "openalex"}, ""
            ),
        )
        monkeypatch.setattr(F, "_download", lambda url, **kw: (None, "403"))
        _serve(monkeypatch, _Response(jats, "application/xml"))

        info, error = F.fetch_document(f"https://doi.org/{DOI}", policy=_policy())

        assert error == ""
        assert info["kind"] == "text"
        assert info["full_text_from"].endswith("PMC11067030/fullTextXML")
        stored = open(info["path"], encoding="utf-8").read()
        assert "real prose" in stored

    def test_every_attempt_is_named_in_the_refusal(self, vault, monkeypatch):
        monkeypatch.setattr(
            F, "resolve_open_access",
            lambda value, *, policy=None: (
                {"doi": DOI, "is_oa": True, "oa_status": "hybrid",
                 "license": "cc-by", "license_url": "https://c/",
                 "pdf_urls": ["https://example.org/a.pdf"],
                 "landing_pages": [], "pmcid": "",
                 "source": "openalex"}, ""
            ),
        )
        monkeypatch.setattr(F, "_download",
                            lambda url, **kw: (None, "'example.org' answered HTTP 403 (Forbidden)"))

        info, error = F.fetch_document(f"https://doi.org/{DOI}", policy=_policy())

        assert info is None
        assert "403" in error
        assert "deposited full text" in error
        assert "no crawler is enabled" in error
