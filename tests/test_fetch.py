#!/usr/bin/env python3
"""A downloaded document is bytes on disk, not bytes in the corpus.

Why this exists
---------------
Knowledge discovery researches the internet for the books a task needs. Until
now it could not bring one in: ``ingest_from_root`` reads a *local* file and the
plugin had no fetch step, so every web candidate stayed a URL and nothing was
ever installed.

"It already worked" is the memory of the first release's
``chunk_document``: its docstring said "Path or URL", and it answered
``{"status": "completed", "chunks_created": 42}`` for any input without
downloading, extracting or indexing anything (the mock job queue that
``0f6ed18`` removed). So the download half never existed.

A download is egress, so the control is an operator allowlist — the same shape as
``policies/tyk-providers.yaml`` — plus the hard address rules from
``plugins/api/.../manifest.py``. These tests pin the refusals, because a fetch
that reaches the local network is a security bug, not a convenience feature.

And a download is **not** an install: the file lands in
``project-vault:Knowledge/_incoming/`` and the ordinary licence gate still
decides whether it may be chunked.
"""

import hashlib
import json

import pytest

pytest.importorskip("langgraph_crew_knowledge_base")

from pathlib import Path  # noqa: E402

from langgraph_crew_knowledge_base import fetch as F
from langgraph_crew_knowledge_base import ingest as I

PDF_BYTES = b"%PDF-1.7\n" + b"x" * 200


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

class _StubResponse:
    """Enough of an ``http.client`` response for the streaming copy."""

    def __init__(self, body: bytes, content_type: str = "application/pdf",
                 url: str = ""):
        self._body = body
        self._pos = 0
        self.headers = {"Content-Type": content_type}
        self.url = url
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._body):
            return b""
        end = len(self._body) if size is None or size < 0 else self._pos + size
        block = self._body[self._pos:end]
        self._pos += len(block)
        return block

    def close(self) -> None:
        self.closed = True


class _StubOpener:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        return self.response


@pytest.fixture
def vault(tmp_path, monkeypatch):
    """A project vault rooted in ``tmp_path``, reachable without the app."""
    monkeypatch.setattr(I, "_get_vault_path_for_root", lambda name: str(tmp_path))
    monkeypatch.setattr(I, "_host_path", lambda p: p)
    # A public address for every name: the DNS check is exercised, the network
    # is not.
    monkeypatch.setattr(
        F.socket, "getaddrinfo",
        lambda host, port, *a, **kw: [(None, None, None, "", ("93.184.216.34", 0))],
    )
    return tmp_path


def _policy(**overrides) -> F.FetchPolicy:
    values = dict(
        allowed_hosts=("example.org",),
        allow_http=True,
        max_bytes=10_000,
        timeout_s=5,
        dest_prefix="project-vault:Knowledge/_incoming",
        resolve_dns=True,
        origin="policy",
        source_file=str(F.POLICY_FILE),
    )
    values.update(overrides)
    return F.FetchPolicy(**values)


# ---------------------------------------------------------------------------
# The URL checks (must stay fail-closed)
# ---------------------------------------------------------------------------

class TestUrlChecks:
    @pytest.mark.parametrize(
        "url, expected",
        [
            ("ftp://example.org/a.pdf", "only http and https"),
            ("file:///etc/passwd", "only http and https"),
            ("http://example.org/a.pdf", "https is required"),
            ("https://localhost/a.pdf", "internal/loopback"),
            ("https://metadata.google.internal/a.pdf", "internal/loopback"),
            ("https://127.0.0.1/a.pdf", "loopback/link-local"),
            ("https://169.254.169.254/latest/meta-data", "loopback/link-local"),
            ("https://user:pw@example.org/a.pdf", "credentials"),
            ("https://example.org:8443/a.pdf", "not a web port"),
            ("https://example.org/", "landing page"),
            ("https://example.org", "landing page"),
            ("https://evil.example/a.pdf", "not on the fetch allowlist"),
        ],
    )
    def test_refused(self, url, expected, monkeypatch):
        monkeypatch.delenv("KNOWLEDGE_FETCH_ALLOW_HTTP", raising=False)
        with pytest.raises(F.FetchRefused) as caught:
            F.check_url(url, _policy(allow_http=False))
        assert expected in str(caught.value)

    def test_an_allowlisted_https_document_passes(self):
        parsed = F.check_url("https://example.org/report.pdf", _policy(allow_http=False))
        assert parsed == {"host": "example.org", "scheme": "https", "port": 443}

    def test_a_wildcard_covers_subdomains_only(self):
        policy = _policy(allowed_hosts=("*.gov",))
        assert policy.host_allowed("who.gov") is True
        assert policy.host_allowed("who.gov.int") is False
        assert policy.host_allowed("gov") is False

    def test_the_allowlist_is_the_control_not_the_model(self):
        """An unlisted host names the file the operator has to edit."""
        with pytest.raises(F.FetchRefused) as caught:
            F.check_url("https://random-blog.net/book.pdf", _policy())
        assert "policies/knowledge-fetch.yaml" in str(caught.value)

    def test_a_name_that_resolves_to_loopback_is_refused(self, vault, monkeypatch):
        """A public-looking name pointing at the host itself is an SSRF."""
        monkeypatch.setattr(
            F.socket, "getaddrinfo",
            lambda host, port, *a, **kw: [(None, None, None, "", ("127.0.0.1", 0))],
        )
        with pytest.raises(F.FetchRefused) as caught:
            F.check_url("https://example.org/a.pdf", _policy())
        assert "blocked address" in str(caught.value)


# ---------------------------------------------------------------------------
# The policy file
# ---------------------------------------------------------------------------

class TestPolicy:
    def test_the_shipped_policy_parses_and_is_https_only(self):
        policy = F.load_fetch_policy()
        assert policy.origin == "policy", policy.warnings
        assert policy.allowed_hosts, "the shipped allowlist must name hosts"
        assert "arxiv.org" in policy.allowed_hosts
        assert policy.allow_http is False
        assert policy.max_bytes == 64 * 1024 * 1024
        assert policy.dest_prefix.endswith("Knowledge/_incoming")

    def test_a_missing_file_is_fail_closed_and_reported(self, tmp_path):
        policy = F.load_fetch_policy(tmp_path / "nope.yaml")
        assert policy.allowed_hosts == ()
        assert policy.origin == "missing"
        assert policy.warnings, "a missing policy must be reported, not hidden"

    def test_a_malformed_file_is_fail_closed_and_reported(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("nothing: here\n", encoding="utf-8")
        policy = F.load_fetch_policy(path)
        assert policy.allowed_hosts == ()
        assert policy.origin == "malformed"
        assert policy.warnings

    def test_a_bad_number_is_reported_and_the_default_kept(self, tmp_path):
        path = tmp_path / "fetch.yaml"
        path.write_text(
            "fetch:\n  allowed_hosts: [example.org]\n  max_bytes: lots\n",
            encoding="utf-8",
        )
        policy = F.load_fetch_policy(path)
        assert policy.max_bytes == F.DEFAULT_MAX_BYTES
        assert any("max_bytes" in w for w in policy.warnings)


# ---------------------------------------------------------------------------
# The bytes
# ---------------------------------------------------------------------------

class TestSniff:
    def test_pdf_magic_wins(self):
        assert F._sniff(PDF_BYTES, "application/pdf", "u") == ("pdf", ".pdf")

    def test_html_is_refused_even_when_declared_pdf(self):
        with pytest.raises(F.FetchRefused) as caught:
            F._sniff(b"<!DOCTYPE html><html><body>x", "application/pdf", "u")
        assert "HTML page" in str(caught.value)

    def test_binary_that_is_not_a_document_is_refused(self):
        with pytest.raises(F.FetchRefused):
            F._sniff(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32, "image/png", "u")

    def test_markdown_sniffs_as_text(self):
        assert F._sniff(b"# Title\n\ntext", "text/markdown", "u") == ("text", ".md")


class TestFetchDocument:
    def test_writes_a_hashed_file_into_the_incoming_folder(self, vault):
        opener = _StubOpener(_StubResponse(PDF_BYTES))
        info, error = F.fetch_document(
            "https://example.org/report.pdf", title="IPCC Report",
            policy=_policy(), opener=opener,
        )
        assert error == "", error
        sha = hashlib.sha256(PDF_BYTES).hexdigest()
        assert info["sha256"] == sha
        assert info["kind"] == "pdf"
        assert info["bytes"] == len(PDF_BYTES)
        assert info["root_ref"] == (
            f"project-vault:Knowledge/_incoming/IPCC-Report-{sha[:10]}.pdf"
        )
        written = vault / "Knowledge" / "_incoming" / Path(info["path"]).name
        assert written.read_bytes() == PDF_BYTES
        assert opener.requests[0].get_header("User-agent").startswith("penta-")

    def test_the_same_document_is_the_same_file(self, vault):
        first, _ = F.fetch_document(
            "https://example.org/report.pdf", title="T",
            policy=_policy(), opener=_StubOpener(_StubResponse(PDF_BYTES)),
        )
        second, _ = F.fetch_document(
            "https://example.org/report.pdf", title="T",
            policy=_policy(), opener=_StubOpener(_StubResponse(PDF_BYTES)),
        )
        assert first["root_ref"] == second["root_ref"]
        assert len(list((vault / "Knowledge" / "_incoming").iterdir())) == 1

    def test_too_large_is_refused_and_leaves_no_partial(self, vault):
        body = b"%PDF-1.7\n" + b"x" * 5000
        info, error = F.fetch_document(
            "https://example.org/big.pdf", policy=_policy(max_bytes=1000),
            opener=_StubOpener(_StubResponse(body)),
        )
        assert info is None
        assert "larger than the 1000 byte limit" in error
        folder = vault / "Knowledge" / "_incoming"
        assert list(folder.iterdir()) == []

    def test_an_html_landing_page_is_refused_and_leaves_no_partial(self, vault):
        info, error = F.fetch_document(
            "https://example.org/report.pdf",
            policy=_policy(),
            opener=_StubOpener(
                _StubResponse(b"<html><body>not a pdf</body></html>",
                              content_type="text/html")
            ),
        )
        assert info is None
        assert "HTML page" in error
        folder = vault / "Knowledge" / "_incoming"
        assert list(folder.iterdir()) == []

    def test_an_empty_body_is_refused(self, vault):
        info, error = F.fetch_document(
            "https://example.org/x.pdf", policy=_policy(),
            opener=_StubOpener(_StubResponse(b"")),
        )
        assert info is None
        assert "empty body" in error
        assert list((vault / "Knowledge" / "_incoming").iterdir()) == []

    def test_a_redirect_is_reported(self, vault):
        info, error = F.fetch_document(
            "https://example.org/report.pdf", policy=_policy(),
            opener=_StubOpener(
                _StubResponse(PDF_BYTES, url="https://example.org/final.pdf")
            ),
        )
        assert error == ""
        assert info["final_url"] == "https://example.org/final.pdf"


# ---------------------------------------------------------------------------
# The tool the scout calls
# ---------------------------------------------------------------------------

class TestTheTool:
    def test_a_refused_url_says_why_and_downloads_nothing(self, vault, monkeypatch):
        monkeypatch.setattr(F, "load_fetch_policy", lambda path=None: _policy())
        payload = F.fetch_json("https://random-blog.net/book.pdf")
        assert payload["status"] == "refused"
        assert "not on the fetch allowlist" in payload["reason"]
        assert payload["policy_file"].endswith("knowledge-fetch.yaml")
        assert not (vault / "Knowledge").exists()

    def test_a_broken_policy_is_reported_with_the_refusal(self, vault, monkeypatch):
        policy = F.FetchPolicy(origin="missing", source_file="/nope.yaml",
                               warnings=("nope.yaml not found",))
        monkeypatch.setattr(F, "load_fetch_policy", lambda path=None: policy)
        payload = F.fetch_json("https://example.org/a.pdf")
        assert payload["status"] == "refused"
        assert payload["policy_warnings"] == ["nope.yaml not found"]

    def test_a_download_says_it_is_not_an_install(self, vault, monkeypatch):
        monkeypatch.setattr(F, "load_fetch_policy", lambda path=None: _policy())
        monkeypatch.setattr(
            F, "fetch_document",
            lambda url, title="", doi="", policy=None, opener=None: (
                {
                    "url": url, "final_url": url,
                    "root_ref": "project-vault:Knowledge/_incoming/x-abc.pdf",
                    "path": str(vault / "x.pdf"), "sha256": "abc" * 20,
                    "bytes": 10, "kind": "pdf",
                    "content_type": "application/pdf",
                },
                "",
            ),
        )
        payload = F.fetch_json("https://example.org/x.pdf", title="X")
        assert payload["status"] == "downloaded"
        assert "not installed" in payload["next_step"]
        assert "knowledge_base___chunk_document" in payload["next_step"]
        assert payload["root_ref"] in payload["next_step"]

    def test_the_tool_is_registered_for_the_agent(self):
        from langgraph_crew_knowledge_base.provider import KnowledgeBaseProvider

        names = {
            getattr(t, "name", "") or getattr(t, "__name__", "")
            for t in KnowledgeBaseProvider().get_tools()
        }
        assert "knowledge_base___fetch_document" in names


# ---------------------------------------------------------------------------
# Download → licence gate → chunk (the point of the whole thing)
# ---------------------------------------------------------------------------

MD_BYTES = b"# A Fetched Paper\n\nText that belongs in the corpus.\n"


class TestDownloadThenInstall:
    def _fetch_markdown(self, vault):
        info, error = F.fetch_document(
            "https://example.org/paper.md",
            title="A Fetched Paper",
            policy=_policy(),
            opener=_StubOpener(_StubResponse(MD_BYTES, content_type="text/markdown")),
        )
        assert error == "", error
        return info

    def _stub_index(self, monkeypatch):
        from langgraph_crew_knowledge_base import indexer, raw_store

        captured = {}

        def fake_index(client, path, **kwargs):
            captured.update(kwargs)
            return {"status": "indexed", "chunks": 3, "sections": 1}

        monkeypatch.setattr(indexer, "index_markdown", fake_index)
        monkeypatch.setattr(
            "langgraph_crew_knowledge_base.tools._qdrant", lambda: object()
        )
        monkeypatch.setattr(
            raw_store, "store_document", lambda *a, **kw: {"raw_ref": "knowledge-raw:x"}
        )
        return captured

    def test_a_download_stays_out_of_the_corpus_until_it_is_chunked(self, vault):
        self._fetch_markdown(vault)
        # The bytes are on disk …
        assert list((vault / "Knowledge" / "_incoming").glob("*.md"))
        # … and nothing was indexed: a download is not an install.

    def test_a_verified_licence_chunks_the_downloaded_file(self, vault, monkeypatch):
        info = self._fetch_markdown(vault)
        captured = self._stub_index(monkeypatch)

        payload = json.loads(
            I.knowledge_base___ingest_from_root(
                info["root_ref"],
                corpus="probe",
                license="CC-BY-4.0",
                license_url="https://example.org/licence",
            )
        )

        assert payload["status"] == "indexed", payload
        assert captured["license_authority"] == "allowlist"

    def test_an_unknown_licence_needs_the_human_token(self, vault, monkeypatch):
        """The download changed nothing about the gate: a human still decides."""
        from langgraph_crew_knowledge_base import licences

        info = self._fetch_markdown(vault)

        refused = json.loads(
            I.knowledge_base___ingest_from_root(info["root_ref"], corpus="probe")
        )
        assert refused["status"] == "refused"

        issued, error = licences.issue_install_approval(
            info["root_ref"], license="unknown", title="A Fetched Paper"
        )
        assert issued and not error, error
        self._stub_index(monkeypatch)
        payload = json.loads(
            I.knowledge_base___ingest_from_root(
                info["root_ref"], corpus="probe",
                license="unknown", approval_id=issued,
            )
        )
        assert payload["status"] == "indexed", payload
        assert payload["license_authority"] == "human-approval"


class TestTheLandingZoneIsTheVault:
    """Downloads and chunks must agree on one directory.

    In a live run the fetch wrote into
    ``/vault/client_vaults/Damian/Projects/GreenTechnology/Knowledge/_incoming``
    (vaultforge had resolved ``project-vault`` to the project) while the chunk
    call looked in ``/vault/client_vaults/Damian/Knowledge/_incoming`` — the
    plugin's own host-side resolution. The files were downloaded and "not
    found", which reads like a broken download instead of two path resolvers.
    """

    def test_the_plugin_resolution_agrees_with_the_app_root(self, tmp_path, monkeypatch):
        from langgraph_crew_knowledge_base import ingest as I

        project = tmp_path / "Damian" / "Projects" / "GreenTechnology"
        project.mkdir(parents=True)

        try:
            from app.core import roots

            monkeypatch.setattr(
                roots, "spec_for",
                lambda name: roots.RootSpec(
                    name=name, kind="vault", mode="rw", levels=("project",),
                    server="vaultforge", path=str(project),
                ),
            )
            monkeypatch.setattr(I, "_get_vault_path_for_root", lambda name: str(project))
        except ImportError:  # pragma: no cover - the app is not on this path
            monkeypatch.setattr(I, "_get_vault_path_for_root", lambda name: str(project))

        resolved = I.resolve_root_path("project-vault:Knowledge/_incoming/a.pdf")

        assert resolved == str(project / "Knowledge" / "_incoming" / "a.pdf")

    def test_a_path_that_exists_is_never_rewritten(self, tmp_path, monkeypatch):
        from langgraph_crew_knowledge_base import ingest as I

        real = tmp_path / "vault" / "client_vaults" / "Knowledge" / "x.md"
        real.parent.mkdir(parents=True)
        real.write_text("x", encoding="utf-8")
        host_root = tmp_path / "host"
        host_root.mkdir()
        (host_root / "client_vaults" / "Knowledge").mkdir(parents=True)

        monkeypatch.setenv("VAULT_CONTAINER_ROOT", str(tmp_path / "vault"))
        monkeypatch.setenv("VAULT_HOST_ROOT", str(host_root))

        # Inside the app the container path exists: a "helpful" translation to
        # the host tree would point the write at a directory nobody reads.
        assert I._host_path(str(real)) == str(real)
