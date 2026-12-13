#!/usr/bin/env python3
"""Download one document from an allowlisted host, so it can be installed.

Why this exists
---------------
Knowledge discovery researches the internet for the books a task needs — and
then had no way to bring one in: :func:`ingest.knowledge_base___ingest_from_root`
reads a *local* file, and the plugin has no fetch step. So a found PDF stayed a
URL, and the run installed nothing.

That gap used to be covered by a lie. The first release's
``knowledge_base___chunk_document`` documented its argument as "Path or URL" and
answered ``{"status": "completed", "chunks_created": 42}`` for any input — a mock
that never downloaded, extracted or indexed anything (see ``0f6ed18``, which
removed the fake job queue). "It already worked" is the memory of that answer.

The control is an egress allowlist, not a per-file question
-----------------------------------------------------------
``plugins/api/.../manifest.py`` established the pattern for outbound calls: an
operator-maintained ``allowed_hosts`` list in a policy file, hard-blocked
addresses (loopback, link-local, metadata, internal names), and private ranges
tolerated only for allowlisted names because the host's egress proxy answers
every public name from ``198.18.0.0/15``. This module applies exactly those
rules to a document fetch, with ``policies/knowledge-fetch.yaml`` as the list.

An empty list is fail-closed: nothing can be fetched until an operator names a
host. That is the same contract as ``policies/tyk-providers.yaml`` — a new
egress destination is the operator's decision, never the model's.

What it does NOT do
-------------------
It does not decide licensing. A download lands in
``project-vault:Knowledge/_incoming/`` — visible to the operator, **not** in the
corpus — and the ordinary licence gate
(:func:`licences.require_install_authority`) still decides whether it may be
chunked. Downloading is therefore not a way around the gate; it is the step that
gives a human something concrete to approve.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: The policy file (the plugin root carries ``policies/``).
PLUGIN_DIR = Path(__file__).resolve().parent.parent
POLICY_FILE = PLUGIN_DIR / "policies" / "knowledge-fetch.yaml"

#: Where a download lands. Not indexed — the licence gate decides that.
DEFAULT_DEST_PREFIX = "project-vault:Knowledge/_incoming"

#: 64 MiB: a report or a book, not a disk image.
DEFAULT_MAX_BYTES = 64 * 1024 * 1024

#: Read size for the streaming copy.
CHUNK = 64 * 1024

#: Document types this pipeline can extract text from.
SNIFFED_KINDS = ("pdf", "epub", "text")

#: Hosts that are never acceptable, whatever the allowlist says. Same set the
#: API provider policy blocks: an allowlist typo must not reach the metadata
#: service or the host itself.
BLOCKED_HOSTS = {"localhost", "localhost.localdomain", "host.docker.internal"}
BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".docker.internal")

#: The egress proxy's DNS interception range; a public name legitimately
#: resolves here (see ``plugins/api/.../manifest.py``).
PROXY_RANGE = ipaddress.ip_network("198.18.0.0/15")

#: Ports a document may be fetched from. Anything else is a deliberate choice an
#: operator would have to make in code, not a URL the model picked.
ALLOWED_PORTS = (80, 443)


class FetchRefused(ValueError):
    """The URL may not be fetched. The message is safe to show."""


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FetchPolicy:
    """Operator policy for document downloads (``policies/knowledge-fetch.yaml``)."""

    allowed_hosts: Tuple[str, ...] = ()
    allow_http: bool = False
    max_bytes: int = DEFAULT_MAX_BYTES
    timeout_s: int = 60
    max_redirects: int = 3
    dest_prefix: str = DEFAULT_DEST_PREFIX
    resolve_dns: bool = True
    allow_private_for_allowlisted: bool = True
    allowed_content_types: Tuple[str, ...] = (
        "application/pdf",
        "application/epub+zip",
        "text/markdown",
        "text/plain",
        "application/octet-stream",
    )
    #: The operator's crawler (``crawl4ai``): a second TRANSPORT for pages that
    #: are not PDFs or that refuse a plain request. It is opt-in — a policy
    #: without it fails closed with the reason — because the browser does its own
    #: egress, so the address checks below cannot be applied to it. The
    #: ALLOWLIST still is: the target host and the crawler's final URL must both
    #: be listed, so the set of reachable hosts does not widen.
    crawl_enabled: bool = False
    crawl_url: str = ""
    crawl_tool: str = "crawl"
    crawl_timeout_s: float = 120.0
    crawl_max_chars: int = 400_000

    #: Read from the file so the operator can tell whether an edit was seen.
    origin: str = "default"
    source_file: str = ""
    #: Problems found while loading, kept for the caller to report.
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def host_allowed(self, host: str) -> bool:
        """True when ``host`` is on the allowlist (exact or ``*.`` pattern)."""
        host = (host or "").lower().rstrip(".")
        if not host:
            return False
        for pattern in self.allowed_hosts:
            pattern = str(pattern).lower().strip().rstrip(".")
            if not pattern:
                continue
            pattern = pattern.lstrip(".")
            if pattern.startswith("*."):
                suffix = pattern[1:]
                if host.endswith(suffix) and host != suffix.lstrip("."):
                    return True
            elif host == pattern:
                return True
        return False


def load_fetch_policy(path: Optional[Path] = None) -> FetchPolicy:
    """Read the fetch policy (policy file > defaults).

    A missing or malformed file is reported, never silently replaced: an
    operator who adds a host must be able to tell whether it was read.
    """
    file_path = Path(path) if path is not None else POLICY_FILE
    warnings: List[str] = []
    values: Dict[str, Any] = {}

    if not file_path.exists():
        warnings.append(
            f"{file_path.name} not found — document downloads are disabled "
            "(empty allowlist)"
        )
        return FetchPolicy(origin="missing", source_file=str(file_path),
                           warnings=tuple(warnings))

    try:
        import yaml

        data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
        block = data.get("fetch") if isinstance(data, dict) else None
        if not isinstance(block, dict):
            warnings.append(
                f"{file_path.name} has no `fetch:` block — document downloads "
                "are disabled (empty allowlist)"
            )
            return FetchPolicy(origin="malformed", source_file=str(file_path),
                               warnings=tuple(warnings))
        values = block
    except Exception as exc:  # noqa: BLE001 - a broken policy is reported
        logger.warning("[KNOWLEDGE_FETCH] cannot read %s: %s", file_path, exc)
        warnings.append(f"{file_path.name} could not be parsed: {exc}")
        return FetchPolicy(origin="error", source_file=str(file_path),
                           warnings=tuple(warnings))

    allowed = values.get("allowed_hosts")
    if not isinstance(allowed, (list, tuple)):
        allowed = ()
        warnings.append(
            "fetch.allowed_hosts is missing — nothing can be downloaded until "
            "an operator lists a host"
        )
    else:
        allowed = tuple(str(item).strip() for item in allowed if str(item).strip())

    def _int(key: str, default: int) -> int:
        raw = values.get(key)
        if raw is None:
            return default
        try:
            parsed = int(raw)
        except (TypeError, ValueError):
            warnings.append(f"fetch.{key}={raw!r} is not an integer — using {default}")
            return default
        if parsed <= 0:
            warnings.append(f"fetch.{key}={raw!r} must be positive — using {default}")
            return default
        return parsed

    content_types = values.get("allowed_content_types")
    if isinstance(content_types, (list, tuple)) and content_types:
        content_types = tuple(str(item).strip().lower() for item in content_types)
    else:
        content_types = FetchPolicy.allowed_content_types

    crawl_block = values.get("crawl4ai")
    if not isinstance(crawl_block, dict):
        crawl_block = {}
    crawl_enabled = bool(crawl_block.get("enabled", False))
    crawl_url = str(crawl_block.get("url") or "").strip()
    if crawl_enabled and not crawl_url:
        crawl_enabled = False
        warnings.append(
            "fetch.crawl4ai.enabled is true but fetch.crawl4ai.url is empty — "
            "pages that are not PDFs cannot be fetched"
        )

    policy = FetchPolicy(
        allowed_hosts=allowed,
        crawl_enabled=crawl_enabled,
        crawl_url=crawl_url,
        crawl_tool=str(crawl_block.get("tool") or "crawl"),
        crawl_timeout_s=float(crawl_block.get("timeout_s") or 120),
        crawl_max_chars=int(crawl_block.get("max_chars") or 400_000),
        allow_http=bool(values.get("allow_http", False)),
        max_bytes=_int("max_bytes", DEFAULT_MAX_BYTES),
        timeout_s=_int("timeout_s", 60),
        max_redirects=_int("max_redirects", 3),
        dest_prefix=str(values.get("dest_prefix") or DEFAULT_DEST_PREFIX),
        resolve_dns=bool(values.get("resolve_dns", True)),
        allow_private_for_allowlisted=bool(
            values.get("allow_private_for_allowlisted", True)
        ),
        allowed_content_types=content_types,
        origin="policy",
        source_file=str(file_path),
        warnings=tuple(warnings),
    )
    for warning in policy.warnings:
        logger.warning("[KNOWLEDGE_FETCH] %s", warning)
    return policy


# ---------------------------------------------------------------------------
# Address checks (the same four rules as the API provider egress guard)
# ---------------------------------------------------------------------------

def _hard_blocked_ip(value: str) -> bool:
    """Addresses that are never acceptable (real SSRF targets)."""
    try:
        ip = ipaddress.ip_address(str(value).strip("[]"))
    except ValueError:
        return False
    return any((ip.is_loopback, ip.is_link_local, ip.is_multicast, ip.is_unspecified))


def _soft_blocked_ip(value: str) -> bool:
    """Private/benchmark ranges — tolerated for allowlisted hosts only."""
    try:
        ip = ipaddress.ip_address(str(value).strip("[]"))
    except ValueError:
        return False
    return any((ip.is_private, ip.is_reserved)) and not _hard_blocked_ip(value)


def check_url(url: str, policy: Optional[FetchPolicy] = None) -> Dict[str, Any]:
    """Refuse a URL that is not a fetchable document. Returns what was parsed.

    Raises :class:`FetchRefused` with a message that names the next step: an
    unlisted host is an operator decision (edit the policy), a blocked address is
    final, and a non-http scheme is not a document.
    """
    active = policy or load_fetch_policy()
    text = str(url or "").strip()
    if not text:
        raise FetchRefused("no URL given")
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError as exc:
        raise FetchRefused(f"'{text[:80]}' is not a URL: {exc}") from exc

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise FetchRefused(
            f"scheme '{scheme or '(none)'}' is not fetchable — only http and "
            "https name a document on the internet"
        )
    if scheme == "http" and not active.allow_http:
        raise FetchRefused(
            f"'{text[:80]}' uses http; https is required (fetch.allow_http is "
            "false in policies/knowledge-fetch.yaml)"
        )
    if parsed.username or parsed.password:
        raise FetchRefused(
            "the URL carries credentials — a document link must not need them"
        )

    host = (parsed.hostname or "").lower()
    if not host:
        raise FetchRefused(f"'{text[:80]}' has no host")
    if host in BLOCKED_HOSTS or host.endswith(BLOCKED_HOST_SUFFIXES):
        raise FetchRefused(f"host '{host}' is internal/loopback and never fetched")
    if _hard_blocked_ip(host):
        # Before the allowlist: "loopback" is the truth even for a listed host.
        raise FetchRefused(f"host '{host}' is a loopback/link-local address")
    try:
        port = parsed.port
    except ValueError as exc:
        raise FetchRefused(f"'{text[:80]}' has an invalid port: {exc}") from exc
    if port is not None and port not in ALLOWED_PORTS:
        raise FetchRefused(
            f"port {port} is not a web port — only {', '.join(map(str, ALLOWED_PORTS))}"
        )
    path = parsed.path or ""
    if path in ("", "/") and not parsed.query:
        raise FetchRefused(
            f"'{text[:80]}' points at a landing page, not a document — use the "
            "direct link to the file"
        )

    if not active.host_allowed(host):
        raise FetchRefused(
            f"host '{host}' is not on the fetch allowlist "
            f"({', '.join(active.allowed_hosts) or 'empty'}) — an operator adds "
            "it to policies/knowledge-fetch.yaml; the model may not widen its "
            "own reach"
        )
    _check_addresses(host, active)
    return {"host": host, "scheme": scheme, "port": port or (443 if scheme == "https" else 80)}


def _check_addresses(host: str, policy: FetchPolicy) -> None:
    """Block loopback/link-local/metadata, wherever the name resolves."""
    if _hard_blocked_ip(host):
        raise FetchRefused(f"host '{host}' is a loopback/link-local address")
    if not policy.resolve_dns:
        logger.warning(
            "[KNOWLEDGE_FETCH] DNS check disabled by policy — only the "
            "allowlist stands between this fetch and the local network"
        )
        return
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise FetchRefused(f"cannot resolve '{host}': {exc}") from exc
    private_ok = policy.allow_private_for_allowlisted and policy.host_allowed(host)
    for info in infos:
        address = str(info[4][0])
        if _hard_blocked_ip(address):
            raise FetchRefused(
                f"'{host}' resolves to a blocked address ({address})"
            )
        if _soft_blocked_ip(address) and not private_ok:
            raise FetchRefused(
                f"'{host}' resolves to a non-public address ({address})"
            )


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------

class _GuardedRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only after the new URL passed the same checks."""

    def __init__(self, policy: FetchPolicy) -> None:
        self.policy = policy
        super().__init__()

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        _check_addresses(urllib.parse.urlsplit(newurl).hostname or "", self.policy)
        check_url(newurl, self.policy)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _sniff(head: bytes, header_type: str, header_name: str) -> Tuple[str, str]:
    """``(kind, extension)`` from the bytes, not from the header's word.

    A server calls a landing page ``application/pdf`` often enough that the
    header alone cannot be trusted; the magic bytes can.
    """
    lowered = head[:1024].lower()
    if head.startswith(b"%PDF-"):
        return "pdf", ".pdf"
    if head[:4] == b"PK\x03\x04" and b"application/epub+zip" in head[:200]:
        return "epub", ".epub"
    if b"<html" in lowered or b"<!doctype html" in lowered or b"<head" in lowered:
        raise FetchRefused(
            f"'{header_name}' answered with an HTML page ({header_type or 'no type'}), "
            "not a document — find the direct link to the file"
        )
    declared = (header_type or "").split(";")[0].strip().lower()
    if declared.startswith("text/") or declared in (
        "application/octet-stream",
        "application/x-markdown",
        "",
    ):
        try:
            head.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FetchRefused(
                f"'{header_name}' is binary but not a PDF or EPUB "
                f"({header_type or 'no type'})"
            ) from exc
        return "text", ".md"
    raise FetchRefused(
        f"'{header_name}' is '{header_type}', which this pipeline cannot read "
        "(PDF, EPUB, markdown, plain text)"
    )


def _slug(text: str, limit: int = 60) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text or "")).strip("-._")
    return cleaned[:limit].rstrip("-._") or "document"


def _response_meta(response: Any, url: str) -> Tuple[str, str]:
    """``(declared content-type, final url)`` of a response."""
    try:
        header_type = str(response.headers.get("Content-Type") or "")
    except Exception:  # noqa: BLE001 - a minimal response may carry none
        header_type = ""
    final_url = str(getattr(response, "url", "") or url)
    if final_url != url:
        # The redirect chain was checked hop by hop; the operator should still be
        # able to see where a document URL ended up.
        logger.info("[KNOWLEDGE_FETCH] %s redirected to %s", url, final_url)
    return header_type, final_url


def _warn_declared_type(
    policy: FetchPolicy, header_type: str, kind: str, url: str
) -> None:
    """Report a declared type that is not allowlisted but sniffs as a document."""
    declared = (header_type or "").split(";")[0].strip().lower()
    if declared and declared not in policy.allowed_content_types:
        logger.warning(
            "[KNOWLEDGE_FETCH] %s declared '%s', which is not on the "
            "content-type allowlist — accepting it because the bytes are a %s",
            url, header_type, kind,
        )


def _write_stream(
    response: Any,
    head: bytes,
    partial: str,
    policy: FetchPolicy,
    url: str,
) -> Tuple[str, int]:
    """Write ``head`` + the rest of the body to ``partial``. ``(sha256, bytes)``.

    Every block goes through the same size check — including the first one. The
    first read can already be the whole body (a 5 MB report fits in the 64 KiB
    read buffer and then some), and checking only the *later* blocks let exactly
    that case through the limit.
    """
    digest = hashlib.sha256()
    written = 0
    with open(partial, "wb") as handle:
        block = head
        while block:
            written += len(block)
            if written > policy.max_bytes:
                raise FetchRefused(
                    f"'{url}' is larger than the {policy.max_bytes} byte limit "
                    "(fetch.max_bytes)"
                )
            digest.update(block)
            handle.write(block)
            block = response.read(CHUNK)
    return digest.hexdigest(), written


def _discard(path: str) -> None:
    """Remove a partial download (best effort — it is a ``.part`` file)."""
    try:
        os.unlink(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Open access: a DOI is not a document
# ---------------------------------------------------------------------------

#: A DOI, from a ``doi.org`` link or from a publisher URL that carries one
#: (``science.org/doi/pdf/10.1126/…``).
DOI_PATTERN = re.compile(r"(10\.\d{4,9}/[^\s?#&<>\"']+)")

#: Hosts that only redirect to a publisher's landing page.
DOI_HOSTS = ("doi.org", "dx.doi.org")

#: The metadata resolver. It answers JSON, never a document, and it is the
#: authority for the licence: the licence a *model* claims is a claim, the one
#: OpenAlex reports comes from the depositor.
OPENALEX_WORK = "https://api.openalex.org/works/doi:"

#: The full text of a deposited article, as XML. This is the answer when every
#: PDF link serves a browser challenge: the article is open access and complete,
#: it is just not a PDF.
EUROPEPMC_FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"

#: Where a Creative Commons licence is stated. OpenAlex reports the family
#: (``cc-by-nc``); the deed URL is what a later reader can check.
CC_DEEDS = {
    "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "public-domain": "https://creativecommons.org/publicdomain/mark/1.0/",
}


def doi_of(value: str) -> str:
    """The DOI a URL or string names, or ``''`` when it names none."""
    text = str(value or "").strip()
    if not text:
        return ""
    match = DOI_PATTERN.search(text)
    if not match:
        return ""
    return match.group(1).rstrip(".,);").strip()


def licence_deed(licence: str) -> str:
    """The URL that states ``licence`` (``cc-by-nc`` → the CC deed)."""
    key = str(licence or "").strip().lower()
    if not key:
        return ""
    if key in CC_DEEDS:
        return CC_DEEDS[key]
    if key.startswith("cc-"):
        parts = key.split("-")
        # cc-by-4.0 → by/4.0 ; cc-by-nc-3.0 → by-nc/3.0
        version = next((p for p in parts if re.fullmatch(r"[0-9][0-9.]*", p)), "4.0")
        family = [p for p in parts[1:] if p != version]
        if not family:
            return ""
        return f"https://creativecommons.org/licenses/{'-'.join(family)}/{version}/"
    return ""


def _pmcid_of(payload: Dict[str, Any]) -> str:
    """The PMC id OpenAlex knows for a work (``ids.pmcid``), or ``''``.

    It comes back as a URL (``https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1``),
    so only the id is kept: the id is what the full-text service addresses.
    """
    ids = payload.get("ids") or {}
    raw = str(ids.get("pmcid") or payload.get("pmcid") or "").strip()
    match = re.search(r"(PMC\d+)", raw)
    if match:
        return match.group(1)
    # Some records carry no ``ids.pmcid`` yet point their PDF at PMC
    # (``…/articles/PMC13496060/pdf/…``). The link is the proof the deposit
    # exists, so the id is read from it rather than the paper being dropped.
    for location in payload.get("locations") or []:
        if not isinstance(location, dict):
            continue
        for value in (location.get("pdf_url"), location.get("landing_page_url")):
            found = re.search(r"(PMC\d+)", str(value or ""))
            if found:
                return found.group(1)
    return ""


def _landing_pages(payload: Dict[str, Any]) -> List[str]:
    """Every publisher page for a work, best first, DOI redirectors removed.

    A ``doi.org`` link is not a page to render: it forwards to the publisher,
    and the crawler would spend its budget on a redirect the allowlist refuses
    anyway. The publisher URLs the register knows are what a browser can use.
    """
    pages: List[str] = []
    for location in [payload.get("primary_location") or {}] + [
        item for item in (payload.get("locations") or []) if isinstance(item, dict)
    ]:
        page = str(location.get("landing_page_url") or "").strip()
        if not page or page in pages:
            continue
        host = (urllib.parse.urlsplit(page).hostname or "").lower()
        if host in DOI_HOSTS:
            continue
        pages.append(page)
    return pages


def _pdf_candidates(record: Dict[str, Any]) -> List[str]:
    """Every open-access PDF URL OpenAlex knows, best first, without repeats."""
    urls: List[str] = []
    best = ((record.get("best_oa_location") or {}).get("pdf_url")) or ""
    if best:
        urls.append(best)
    for location in record.get("locations") or []:
        if not isinstance(location, dict):
            continue
        pdf = location.get("pdf_url") or ""
        if pdf and pdf not in urls:
            urls.append(pdf)
    oa_url = ((record.get("open_access") or {}).get("oa_url")) or ""
    if oa_url.lower().endswith(".pdf") and oa_url not in urls:
        urls.append(oa_url)
    return urls


def resolve_open_access(
    doi_or_url: str, *, policy: Optional[FetchPolicy] = None
) -> Tuple[Dict[str, Any], str]:
    """What a DOI actually is: open access, which licence, where the PDF is.

    ``(record, error)``. The record is
    ``{"doi", "title", "is_oa", "oa_status", "license", "license_url",
    "pdf_urls", "source"}`` and the error names the reason when the resolver
    could not be asked — a missing key, not a missing document.

    The resolver host has to be on the same allowlist as document hosts: a
    lookup is egress too. A DOI nobody has deposited answers 404; that is a
    licence we cannot establish, not an outage.
    """
    active = policy or load_fetch_policy()
    doi = doi_of(doi_or_url)
    if not doi:
        return {}, f"no DOI in {doi_or_url!r}"

    work_url = f"{OPENALEX_WORK}{urllib.parse.quote(doi, safe='/.:')}"
    try:
        check_url(work_url, active)
    except FetchRefused as exc:
        return {}, f"the open-access resolver is not reachable: {exc}"

    request = urllib.request.Request(
        work_url,
        headers={
            "User-Agent": "penta-knowledge-scout/1.0 (document ingest; +https://openalex.org)",
            "Accept": "application/json",
        },
    )
    try:
        build = urllib.request.build_opener(_GuardedRedirects(active))
        with build.open(request, timeout=active.timeout_s) as response:
            raw = response.read(4 * 1024 * 1024)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return {}, f"'{doi}' is not registered with the open-access resolver (HTTP 404)"
        return {}, f"the open-access resolver answered HTTP {exc.code} for '{doi}'"
    except urllib.error.URLError as exc:
        return {}, f"cannot reach the open-access resolver: {exc.reason}"
    except Exception as exc:  # noqa: BLE001 - a failed lookup is reported
        return {}, f"open-access lookup failed: {type(exc).__name__}: {exc}"

    try:
        payload = json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001 - a broken answer is not a licence
        return {}, f"the open-access resolver sent something that is not JSON ({exc})"
    if not isinstance(payload, dict):
        return {}, "the open-access resolver sent an unexpected payload"

    licence = str(
        ((payload.get("primary_location") or {}).get("license")) or ""
    ).strip().lower()
    open_access = payload.get("open_access") or {}
    record = {
        "doi": str(payload.get("doi") or doi).replace("https://doi.org/", ""),
        "title": str(payload.get("title") or payload.get("display_name") or ""),
        "is_oa": bool(open_access.get("is_oa")),
        "oa_status": str(open_access.get("oa_status") or ""),
        "license": licence,
        "license_url": licence_deed(licence),
        "pdf_urls": _pdf_candidates(payload),
        "landing_page_url": str(
            ((payload.get("primary_location") or {}).get("landing_page_url")) or ""
        ),
        "pmcid": _pmcid_of(payload),
        "landing_pages": _landing_pages(payload),
        "source": "openalex",
    }
    return record, ""


def fetch_document(
    url: str,
    *,
    title: str = "",
    doi: str = "",
    policy: Optional[FetchPolicy] = None,
    opener: Optional[Any] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Download ``url`` into the incoming folder. ``(info, error)``.

    The file lands in ``fetch.dest_prefix`` (``project-vault:Knowledge/_incoming``
    by default), named after the title and the content hash, and nothing is
    indexed: the licence gate still has to accept it.

    A DOI is not a document: ``https://doi.org/10.1126/sciadv.adj7867`` answers
    with the publisher's landing page, which is an HTML page and often a 403.
    When the URL names a DOI the download is resolved through the open-access
    resolver instead — it names the licence and every open-access PDF, and each
    of those is tried until one answers with real bytes. That is what makes a
    found paper installable instead of "found but not downloadable".
    """
    active = policy or load_fetch_policy()
    doi_value = doi_of(doi) or doi_of(url)
    attempts: List[Dict[str, str]] = []

    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    direct = not (doi_value and host in DOI_HOSTS)

    if direct:
        info, error = _download(url, active=active, title=title, opener=opener,
                                attempts=attempts, fallback_title=title)
        if info is not None:
            return _enrich_open_access(info, doi_value, active, attempts), ""
    else:
        # doi.org is a redirector, not a document: it answers with the
        # publisher's landing page (or a 403). Resolve it instead of fetching it.
        error = f"'{host}' is a DOI redirector — resolved to an open-access PDF"

    if not doi_value:
        return None, error

    record, resolver_error = resolve_open_access(doi_value, policy=active)
    if not record:
        attempts.append({"url": f"doi:{doi_value}", "error": resolver_error})
        return None, f"{error} · open access: {resolver_error}"

    if not record.get("is_oa"):
        return None, (
            f"{error} · '{doi_value}' is not open access "
            f"({record.get('oa_status') or 'closed'}) — there is no legal copy "
            "to download"
        )

    for candidate in record.get("pdf_urls") or []:
        info, error = _download(
            candidate, active=active,
            title=title or record.get("title", ""),
            opener=opener, attempts=attempts,
            fallback_title=record.get("title", ""),
        )
        if info is not None:
            info["resolved_from"] = doi_value
            return _enrich_open_access(info, doi_value, active, attempts,
                                       record=record), ""

    # No PDF answered. The article is often deposited as XML in Europe PMC (the
    # PMC PDF link serves a browser challenge, while the REST service answers the
    # whole article). That is the cheapest real copy — try it before a browser.
    full_text, pmc_error = _fetch_deposited_fulltext(
        record, active, title=title or record.get("title", ""), attempts=attempts
    )
    if full_text is not None:
        full_text["resolved_from"] = doi_value
        return _enrich_open_access(full_text, doi_value, active, attempts,
                                   record=record), ""

    # No PDF answered. The article may still be open access as a web page (a
    # repository behind a challenge, a publisher that refuses a plain request).
    # The crawler renders it; the licence still comes from the register, so the
    # gate is not relaxed by the change of transport.
    crawled, crawl_error = _crawl_open_access(
        record, active, fallback_url=url if direct else "", title=title,
        attempts=attempts,
    )
    if crawled is not None:
        crawled["resolved_from"] = doi_value
        return _enrich_open_access(crawled, doi_value, active, attempts,
                                   record=record), ""

    return None, (
        f"{error} · open access: {len(record.get('pdf_urls') or [])} PDF "
        f"location(s) known for {doi_value} and none answered with a document "
        f"({_attempts_summary(attempts)})"
        + (f" · deposited full text: {pmc_error}" if pmc_error else "")
        + (f" · crawler: {crawl_error}" if crawl_error else "")
    )


def _fetch_deposited_fulltext(
    record: Dict[str, Any],
    policy: FetchPolicy,
    *,
    title: str,
    attempts: List[Dict[str, str]],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Fetch and convert the deposited XML of an article. ``(info, error)``.

    Only the id the register names is used — the URL is built here, from the
    policy-checked host, so a response cannot steer the request elsewhere. The
    licence is not read: it comes from the register, exactly as for a PDF.
    """
    pmcid = str(record.get("pmcid") or "").strip()
    if not pmcid:
        return None, "the register names no deposited full text for this work"

    url = EUROPEPMC_FULLTEXT.format(pmcid=urllib.parse.quote(pmcid, safe=""))
    try:
        check_url(url, policy)
    except FetchRefused as exc:
        attempts.append({"url": url, "error": str(exc)})
        return None, f"the full-text service is not reachable: {exc}"

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "penta-knowledge-scout/1.0 (document ingest)",
            "Accept": "application/xml, text/xml",
        },
    )
    try:
        build = urllib.request.build_opener(_GuardedRedirects(policy))
        with build.open(request, timeout=policy.timeout_s) as response:
            raw = response.read(policy.max_bytes + 1)
    except urllib.error.HTTPError as exc:
        attempts.append({"url": url, "error": f"HTTP {exc.code}"})
        if exc.code == 404:
            return None, f"no deposited full text for {pmcid} (HTTP 404)"
        return None, f"the full-text service answered HTTP {exc.code} for {pmcid}"
    except Exception as exc:  # noqa: BLE001 - a failed lookup is reported
        attempts.append({"url": url, "error": f"{type(exc).__name__}"})
        return None, f"cannot reach the full-text service: {type(exc).__name__}: {exc}"

    if len(raw) > policy.max_bytes:
        return None, (
            f"the deposited full text is larger than the {policy.max_bytes} byte "
            "limit (fetch.max_bytes)"
        )
    if not raw.lstrip().startswith(b"<"):
        attempts.append({"url": url, "error": "not XML"})
        return None, f"the full-text service answered with something that is not XML for {pmcid}"

    from langgraph_crew_knowledge_base.jats import jats_to_markdown

    converted, error = jats_to_markdown(raw)
    if not converted:
        attempts.append({"url": url, "error": error})
        return None, error

    stored, error = _write_text_document(
        converted["markdown"],
        url=url,
        title=title or str(converted.get("title") or ""),
        policy=policy,
    )
    if not stored:
        attempts.append({"url": url, "error": error})
        return None, error
    stored["full_text_from"] = url
    return stored, ""


def _crawl_open_access(
    record: Dict[str, Any],
    policy: FetchPolicy,
    *,
    fallback_url: str,
    title: str,
    attempts: List[Dict[str, str]],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Render the article page with the crawler. ``(info, error)``.

    Only pages on the allowlist are crawled, and the URL the crawler *ended* on
    is checked again — a redirect off the list discards the result and says so.
    Nothing is crawled when the policy has not enabled the crawler: a silently
    missing transport is exactly the kind of fallback this repo forbids.
    """
    if not policy.crawl_enabled:
        return None, (
            "not attempted — no crawler is enabled in "
            "policies/knowledge-fetch.yaml (fetch.crawl4ai)"
        )

    pages: List[str] = []
    for landing in list(record.get("landing_pages") or []) + [
        str(record.get("landing_page_url") or ""), fallback_url
    ]:
        landing = str(landing or "").strip()
        if not landing or landing in pages:
            continue
        if (urllib.parse.urlsplit(landing).hostname or "").lower() in DOI_HOSTS:
            # Not a page: the crawler would follow the same redirect the
            # allowlist refuses. Say so instead of burning a crawl on it.
            attempts.append(
                {"url": landing, "error": "crawl skipped: DOI redirector, not a page"}
            )
            continue
        pages.append(landing)
    if not pages:
        return None, "the register names no landing page to render"

    from langgraph_crew_knowledge_base.crawl import crawl_markdown

    last_error = ""
    for page in pages:
        try:
            check_url(page, policy)
        except FetchRefused as exc:
            attempts.append({"url": page, "error": f"crawl refused: {exc}"})
            last_error = str(exc)
            continue
        info, error = crawl_markdown(
            page,
            server_url=policy.crawl_url,
            tool=policy.crawl_tool,
            timeout_s=policy.crawl_timeout_s,
            max_chars=policy.crawl_max_chars,
        )
        if not info:
            # ``crawl_markdown`` returns ``({}, reason)`` on failure: an empty
            # dict is a failure, not a document without a URL.
            attempts.append({"url": page, "error": f"crawl: {error}"})
            last_error = error
            continue
        try:
            check_url(info["final_url"], policy)
        except FetchRefused as exc:
            # The browser followed a redirect to a host the operator did not
            # allow. The bytes are thrown away, not stored.
            attempts.append(
                {"url": info["final_url"], "error": f"crawl ended off-list: {exc}"}
            )
            last_error = (
                f"the crawler ended on a host that is not on the allowlist "
                f"({info['final_url']})"
            )
            continue
        stored, error = _write_text_document(
            info["markdown"],
            url=info["final_url"],
            title=title or info.get("title") or record.get("title", ""),
            policy=policy,
        )
        if not stored:
            attempts.append({"url": page, "error": f"store: {error}"})
            last_error = error
            continue
        stored["crawled_from"] = page
        return stored, ""
    return None, last_error or "no page could be rendered"


def _write_text_document(
    markdown: str,
    *,
    url: str,
    title: str,
    policy: FetchPolicy,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Store crawled text in the incoming folder as a markdown document.

    Named like a download (title + content hash) and kept out of the corpus the
    same way: the licence gate decides, not this function.
    """
    body = markdown if markdown.endswith("\n") else markdown + "\n"
    if title:
        body = f"# {title.strip()}\n\n{body}"
    payload = body.encode("utf-8")
    if len(payload) > policy.max_bytes:
        return None, (
            f"the rendered page is {len(payload)} bytes, above the "
            f"{policy.max_bytes} byte limit (fetch.max_bytes)"
        )
    try:
        from langgraph_crew_knowledge_base.ingest import resolve_root_path

        dest_dir = resolve_root_path(policy.dest_prefix)
    except Exception as exc:  # noqa: BLE001 - an unresolvable vault is reported
        return None, f"cannot resolve '{policy.dest_prefix}': {exc}"

    sha = hashlib.sha256(payload).hexdigest()
    stem = _slug(title or Path(urllib.parse.urlsplit(url).path).stem)
    leaf = f"{stem}-{sha[:10]}.md"
    os.makedirs(dest_dir, exist_ok=True)
    try:
        with open(os.path.join(dest_dir, leaf), "wb") as handle:
            handle.write(payload)
    except Exception as exc:  # noqa: BLE001 - a failed write is reported
        return None, f"cannot write the rendered page: {type(exc).__name__}: {exc}"

    logical = f"{policy.dest_prefix.rstrip('/')}/{leaf}"
    logger.warning(
        "[KNOWLEDGE_FETCH] crawled %s (%d characters) to %s — nothing is indexed "
        "until the licence gate accepts it", url, len(body), logical,
    )
    return {
        "url": url,
        "final_url": url,
        "root_ref": logical,
        "path": os.path.join(dest_dir, leaf),
        "bytes": len(payload),
        "sha256": sha,
        "kind": "text",
        "content_type": "text/markdown",
        "policy": policy.origin,
    }, ""


def _attempts_summary(attempts: List[Dict[str, str]]) -> str:
    """``host: reason`` for each attempt, for the refusal message."""
    parts = []
    for attempt in attempts:
        host = urllib.parse.urlsplit(attempt.get("url") or "").hostname or ""
        reason = (attempt.get("error") or "").strip()
        parts.append(f"{host or attempt.get('url', '')}: {reason[:120]}")
    return "; ".join(parts)


def _enrich_open_access(
    info: Dict[str, Any],
    doi_value: str,
    policy: FetchPolicy,
    attempts: List[Dict[str, str]],
    *,
    record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach the licence the source states, so the gate does not trust a claim.

    A licence a model reports is a claim; the one the depositor registered is
    the authority. When the resolver cannot be asked, the licence stays empty
    and the payload says so — the gate then decides on what is actually known.
    """
    if not doi_value:
        info["license"] = ""
        info["license_url"] = ""
        info["license_authority"] = ""
        return info
    if record is None:
        record, resolver_error = resolve_open_access(doi_value, policy=policy)
        if not record:
            logger.warning(
                "[KNOWLEDGE_FETCH] downloaded %s but could not establish its "
                "licence: %s", info.get("url"), resolver_error,
            )
            info["license"] = ""
            info["license_url"] = ""
            info["license_authority"] = ""
            info["license_note"] = resolver_error
            return info
    info["doi"] = record.get("doi") or doi_value
    info["license"] = record.get("license", "")
    info["license_url"] = record.get("license_url", "")
    info["license_authority"] = record.get("source", "") if record.get("license") else ""
    info["oa_status"] = record.get("oa_status", "")
    if record.get("title") and not info.get("title"):
        info["title"] = record["title"]
    if attempts:
        info["attempts"] = list(attempts)
    return info


def _download(
    url: str,
    *,
    active: FetchPolicy,
    title: str,
    opener: Optional[Any],
    attempts: List[Dict[str, str]],
    fallback_title: str = "",
) -> Tuple[Optional[Dict[str, Any]], str]:
    """One download attempt. ``(info, error)``; the error is also recorded."""
    info, error = _download_once(
        url, active=active, title=title or fallback_title, opener=opener
    )
    if info is None:
        attempts.append({"url": url, "error": error})
    return info, error


def _download_once(
    url: str,
    *,
    active: FetchPolicy,
    title: str,
    opener: Optional[Any],
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Download one URL (no open-access fallback). ``(info, error)``."""
    try:
        parsed = check_url(url, active)
    except FetchRefused as exc:
        return None, str(exc)

    try:
        from langgraph_crew_knowledge_base.ingest import resolve_root_path

        dest_dir = resolve_root_path(active.dest_prefix)
    except Exception as exc:  # noqa: BLE001 - no destination, no download
        return None, (
            f"cannot resolve the download folder '{active.dest_prefix}': {exc} "
            "— set fetch.dest_prefix in policies/knowledge-fetch.yaml"
        )
    if not dest_dir:
        return None, f"cannot resolve the download folder '{active.dest_prefix}'"

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "penta-knowledge-scout/1.0 (document ingest)",
            "Accept": "application/pdf, application/epub+zip, text/markdown, "
                      "text/plain;q=0.9",
        },
    )
    build = opener if opener is not None else urllib.request.build_opener(
        _GuardedRedirects(active)
    )

    try:
        response = build.open(request, timeout=active.timeout_s)
    except FetchRefused as exc:
        return None, str(exc)
    except urllib.error.HTTPError as exc:
        return None, f"'{parsed['host']}' answered HTTP {exc.code} ({exc.reason})"
    except urllib.error.URLError as exc:
        return None, f"cannot reach '{parsed['host']}': {exc.reason}"
    except Exception as exc:  # noqa: BLE001 - a refused fetch is reported
        return None, f"fetch failed: {type(exc).__name__}: {exc}"

    os.makedirs(dest_dir, exist_ok=True)
    partial = os.path.join(dest_dir, f".part-{os.getpid()}-{id(response)}")
    try:
        header_type, final_url = _response_meta(response, url)
        head = response.read(CHUNK)
        if not head:
            return None, f"'{url}' answered with an empty body"
        kind, extension = _sniff(head, header_type, final_url)
        _warn_declared_type(active, header_type, kind, url)
        digest, written = _write_stream(response, head, partial, active, url)
        if written == 0:
            _discard(partial)
            return None, f"'{url}' answered with an empty body"
        sha = digest
        stem = _slug(title or Path(urllib.parse.urlsplit(url).path).stem)
        leaf = f"{stem}-{sha[:10]}{extension}"
        os.replace(partial, os.path.join(dest_dir, leaf))
    except FetchRefused as exc:
        _discard(partial)
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 - a failed download is reported
        _discard(partial)
        return None, f"download failed: {type(exc).__name__}: {exc}"
    finally:
        try:
            response.close()
        except Exception:  # noqa: BLE001 - nothing to do about it
            pass

    logical = f"{active.dest_prefix.rstrip('/')}/{leaf}"
    logger.warning(
        "[KNOWLEDGE_FETCH] downloaded %s (%s, %d bytes) to %s — nothing is "
        "indexed until the licence gate accepts it",
        url, kind, written, logical,
    )
    return {
        "url": url,
        "final_url": final_url,
        "root_ref": logical,
        "path": os.path.join(dest_dir, leaf),
        "bytes": written,
        "sha256": sha,
        "kind": kind,
        "content_type": header_type,
        "policy": active.origin,
    }, ""


def knowledge_base___fetch_document(url: str, title: str = "") -> str:
    """
    Download one document from the internet into the vault, ready to install.

    This is the missing half of knowledge discovery: the scout can research the
    web, and this call brings the document it found into
    ``project-vault:Knowledge/_incoming/`` so it can be chunked.

    **A download is not an install.** The file is written to the vault and is
    *not* indexed: the licence gate
    (``knowledge_base___ingest_from_root`` / ``knowledge_base___chunk_document``)
    still has to accept it, so the next step is one of

    * ``chunk_document(root_ref, corpus, license=…, license_url=…)`` when the
      licence is on the verified allowlist; or
    * ``approve_install(source=root_ref, …)`` → ``ask_human`` → retry with the
      token → ``chunk_document(…, approval_id=…)`` when it is not.

    Only hosts on the operator's egress allowlist
    (``policies/knowledge-fetch.yaml``) are fetched, https and port 443/80 only,
    no credentials, and loopback/link-local/metadata addresses are refused
    whatever the list says. A refused URL names the file to edit — the model may
    not widen its own reach.

    Args:
        url: The direct link to the document (``.pdf``, ``.epub``, ``.md``,
            ``.txt``) — not a landing page.
        title: Title used for the file name. The content hash is appended, so a
            second fetch of the same document is the same file.

    Returns:
        JSON string: ``{status, root_ref, sha256, bytes, kind, url}`` on
        success, or ``{status: "refused"|"error", reason}`` with the next step.
    """
    payload = fetch_json(url, title=title)
    return json.dumps(payload, indent=2)


def fetch_json(url: str, *, title: str = "", doi: str = "") -> Dict[str, Any]:
    """The dict behind :func:`knowledge_base___fetch_document`."""
    policy = load_fetch_policy()
    doi_value = doi_of(doi) or doi_of(url)
    try:
        check_url(url, policy)
    except FetchRefused as exc:
        # A DOI link may legally point at a host that is not on the document
        # allowlist: the resolver names a PDF on a host that is. The download
        # path decides; only a URL that is not even a DOI is refused here.
        if not doi_value:
            return {
                "status": "refused",
                "url": url,
                "reason": str(exc),
                "policy_file": policy.source_file,
                # Never let a missing/malformed policy look like a broken document.
                "policy_warnings": list(policy.warnings),
            }

    info, error = fetch_document(url, title=title, doi=doi_value, policy=policy)
    if info is None:
        return {
            "status": "error",
            "url": url,
            "reason": error,
            "doi": doi_value,
            "policy_file": policy.source_file,
            "policy_warnings": list(policy.warnings),
        }
    payload = {
        "status": "downloaded",
        "url": info["url"],
        "final_url": info["final_url"],
        "root_ref": info["root_ref"],
        "path": info["path"],
        "sha256": info["sha256"],
        "bytes": info["bytes"],
        "kind": info["kind"],
        "content_type": info["content_type"],
        # The licence the SOURCE states, not the one a model remembered: this is
        # what the install gate accepts, and what gets recorded per chunk.
        "license": info.get("license", ""),
        "license_url": info.get("license_url", ""),
        "license_authority": info.get("license_authority", ""),
        "doi": info.get("doi", ""),
        "oa_status": info.get("oa_status", ""),
        "title": info.get("title", title),
        "resolved_from": info.get("resolved_from", ""),
        "policy_file": policy.source_file,
        "policy_warnings": list(policy.warnings),
        "next_step": (
            "downloaded, not installed — chunk it with "
            f"knowledge_base___chunk_document(source_path='{info['root_ref']}', …) "
            f"and pass license='{info.get('license') or '<licence>'}' + "
            "license_url (or knowledge_base___approve_install for this exact "
            "root_ref when the source states no licence at all)"
        ),
    }
    if info.get("license_note"):
        # Visibly degraded: the file is here, the licence could not be checked.
        payload["license_note"] = info["license_note"]
    if info.get("attempts"):
        payload["attempts"] = info["attempts"]
    return payload


__all__ = [
    "FetchPolicy",
    "FetchRefused",
    "check_url",
    "doi_of",
    "fetch_document",
    "fetch_json",
    "knowledge_base___fetch_document",
    "licence_deed",
    "load_fetch_policy",
    "resolve_open_access",
]
