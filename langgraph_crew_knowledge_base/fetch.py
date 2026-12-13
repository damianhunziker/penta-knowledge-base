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

    policy = FetchPolicy(
        allowed_hosts=allowed,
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


def fetch_document(
    url: str,
    *,
    title: str = "",
    policy: Optional[FetchPolicy] = None,
    opener: Optional[Any] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Download ``url`` into the incoming folder. ``(info, error)``.

    The file lands in ``fetch.dest_prefix`` (``project-vault:Knowledge/_incoming``
    by default), named after the title and the content hash, and nothing is
    indexed: the licence gate still has to accept it.
    """
    active = policy or load_fetch_policy()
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


def fetch_json(url: str, *, title: str = "") -> Dict[str, Any]:
    """The dict behind :func:`knowledge_base___fetch_document`."""
    policy = load_fetch_policy()
    try:
        check_url(url, policy)
    except FetchRefused as exc:
        return {
            "status": "refused",
            "url": url,
            "reason": str(exc),
            "policy_file": policy.source_file,
            # Never let a missing/malformed policy look like a broken document.
            "policy_warnings": list(policy.warnings),
        }

    info, error = fetch_document(url, title=title, policy=policy)
    if info is None:
        return {
            "status": "error",
            "url": url,
            "reason": error,
            "policy_file": policy.source_file,
            "policy_warnings": list(policy.warnings),
        }
    return {
        "status": "downloaded",
        "url": info["url"],
        "final_url": info["final_url"],
        "root_ref": info["root_ref"],
        "path": info["path"],
        "sha256": info["sha256"],
        "bytes": info["bytes"],
        "kind": info["kind"],
        "content_type": info["content_type"],
        "policy_file": policy.source_file,
        "policy_warnings": list(policy.warnings),
        "next_step": (
            "downloaded, not installed — chunk it with "
            f"knowledge_base___chunk_document(source_path='{info['root_ref']}', …) "
            "and pass license + license_url, or run knowledge_base___approve_install "
            "for this exact root_ref and retry with the approval_id"
        ),
    }


__all__ = [
    "FetchPolicy",
    "FetchRefused",
    "check_url",
    "fetch_document",
    "fetch_json",
    "knowledge_base___fetch_document",
    "load_fetch_policy",
]
