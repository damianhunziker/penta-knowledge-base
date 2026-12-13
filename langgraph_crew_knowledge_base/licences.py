#!/usr/bin/env python3
"""The licence gate for installing a document into the corpus.

Why this exists
---------------
``AGENTS.md`` has always said *"License-first for chunking. Never chunk without
a verified license. Unknown = ask the user."* That rule lived **only in the
scout's prompt**: :func:`knowledge_base___ingest_from_root` took no licence
argument at all, so nothing was enforced, nothing was recorded, and a scout that
ignored the instruction installed whatever it liked. Worse, a licence it *could
not* verify did not reach a human at all — discovery wrote it into
``needs_decision`` and the executor rendered that list into the **worker's
prompt**, so the run continued without the books (see the report in
``docs/`` and the finding format below).

Two halves, exactly like the MCP install policy
-----------------------------------------------
``policies/mcp-install.yaml`` splits an install into a *decision* and an
*install*:

* the **decision** is a tool call (``discovery___approve_mcp_install``) and a
  policy rule with ``enforce: ask`` forces a human confirmation through
  :mod:`app.core.policies.approvals`;
* the **install** is not a tool call, so it is guarded by a one-shot token that
  the decision issued and the installer redeems.

This module is the same split for the corpus:

* ``knowledge_base___approve_install`` is the decision tool. It is gated by
  ``policies/knowledge-install.yaml`` (``enforce: ask`` → ``ask_human``), and
  its body only *issues* a token.
* :func:`require_install_authority` is the install gate, called by the one
  write path (:func:`ingest.knowledge_base___ingest_from_root`). It accepts
  either an allowlisted licence **with** a licence URL, or a token issued for
  exactly this source.

Fail-closed by construction: no allowlist match and no valid token means no
chunk. A token cannot be fabricated by the model (it is 24 bytes of
:mod:`secrets`, held in the process that issued it), and it is bound to one
subject with a TTL and a use count.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: Approval kind issued at the HITL prompt. Same word the MCP installer uses
#: for a human-approved install, so one approvals store answers both.
TOKEN_KIND = "human"

#: Where the policy lives (the plugin root carries ``policies/``).
PLUGIN_DIR = Path(__file__).resolve().parent.parent
POLICY_FILE = PLUGIN_DIR / "policies" / "knowledge-install.yaml"

#: Licence families that are safe to ingest without asking a human.
#:
#: ``cc-by`` and ``cc-by-sa`` are *families*: a version suffix matches
#: (``cc-by-4.0``, ``cc-by-sa-3.0``) but another restriction never does —
#: ``cc-by-nc-4.0`` is NOT ``cc-by`` and would be refused.
CC_FAMILIES: Tuple[str, ...] = ("cc-by-sa", "cc-by")

#: Licences that match exactly (no version suffix interpretation).
EXACT_LICENCES: Tuple[str, ...] = (
    "cc0",
    "cc0-1.0",
    "public-domain",
    "pddl",
    "mit",
    "apache-2.0",
)

DEFAULT_VERIFIED_LICENCES: Tuple[str, ...] = CC_FAMILIES + EXACT_LICENCES

#: Token lifetime/uses defaults; the policy file may override them.
DEFAULT_APPROVAL_TTL_SECONDS = 3 * 86400
DEFAULT_APPROVAL_MAX_USES = 5


# ---------------------------------------------------------------------------
# Normalisation and matching
# ---------------------------------------------------------------------------

def normalise(value: Any) -> str:
    """Canonical form of a licence string (``"CC BY-SA 4.0"`` → ``cc-by-sa-4.0``)."""
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return re.sub(r"[^a-z0-9.]+", "-", text).strip("-")


def _matches(normalised: str, entry: str) -> bool:
    """True when ``normalised`` is ``entry``, or ``entry`` + a version suffix.

    The suffix must be a version number. That is what keeps ``cc-by-nc-4.0``
    and ``cc-by-nd-4.0`` out of the ``cc-by`` family: their suffix is another
    restriction, not a version.
    """
    if not normalised or not entry:
        return False
    if normalised == entry:
        return True
    if entry in CC_FAMILIES and normalised.startswith(entry + "-"):
        rest = normalised[len(entry) + 1:]
        return bool(re.fullmatch(r"[0-9][0-9.]*", rest))
    return False


def is_verified(license: Any, verified: Optional[List[str]] = None) -> bool:
    """True when ``license`` is one an operator allowed to be ingested."""
    n = normalise(license)
    if not n:
        return False
    entries = verified if verified is not None else load_install_policy().verified_licences
    return any(_matches(n, normalise(entry)) for entry in entries)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstallPolicy:
    """The ``install:`` block of ``policies/knowledge-install.yaml``."""

    verified_licences: List[str] = field(
        default_factory=lambda: list(DEFAULT_VERIFIED_LICENCES)
    )
    approval_ttl_seconds: int = DEFAULT_APPROVAL_TTL_SECONDS
    approval_max_uses: int = DEFAULT_APPROVAL_MAX_USES
    #: An allowlisted licence still needs a URL that states it. Without one the
    #: claim cannot be checked later, so it goes to a human instead.
    require_license_url: bool = True
    #: Whether DISCOVERY stops to ask about a document it could not verify.
    #: Default off: the run is unattended, so a question installs nothing and
    #: reports "awaiting a human". A licence it cannot verify is recorded with
    #: the reason instead, and the licence gate stays closed either way.
    ask_human: bool = False
    #: Where the values came from (``policy``/``env``/``default``) — reported so
    #: an operator can tell a missing policy file from a policy that says this.
    origin: str = "default"


def _env_licences() -> Optional[List[str]]:
    raw = os.getenv("KNOWLEDGE_VERIFIED_LICENCES", "").strip()
    if not raw:
        return None
    entries = [part.strip() for part in raw.split(",") if part.strip()]
    return entries or None


def load_install_policy(path: Optional[Path] = None) -> InstallPolicy:
    """Read the install policy (env > policy file > defaults).

    A missing or malformed file is **reported**, never silently replaced by the
    defaults: an operator who edits the allowlist must be able to tell whether
    the edit was read.
    """
    file_path = Path(path) if path is not None else POLICY_FILE
    licences: Optional[List[str]] = None
    ttl = DEFAULT_APPROVAL_TTL_SECONDS
    max_uses = DEFAULT_APPROVAL_MAX_USES
    require_url = True
    asks_human = False
    origin = "default"

    if file_path.exists():
        try:
            import yaml

            data = yaml.safe_load(file_path.read_text(encoding="utf-8")) or {}
            block = data.get("install") if isinstance(data, dict) else None
            if isinstance(block, dict):
                raw = block.get("verified_licences")
                if isinstance(raw, (list, tuple)) and raw:
                    licences = [str(item) for item in raw]
                for key, cast in (
                    ("approval_ttl_seconds", int),
                    ("approval_max_uses", int),
                ):
                    value = block.get(key)
                    if value is not None:
                        try:
                            cast_value = cast(value)
                        except (TypeError, ValueError):
                            logger.warning(
                                "[KNOWLEDGE_LICENCE] %s: install.%s=%r is not an "
                                "integer — using the default %s",
                                file_path.name, key, value,
                                DEFAULT_APPROVAL_TTL_SECONDS
                                if key == "approval_ttl_seconds"
                                else DEFAULT_APPROVAL_MAX_USES,
                            )
                            continue
                        if key == "approval_ttl_seconds":
                            ttl = cast_value
                        else:
                            max_uses = cast_value
                if isinstance(block.get("require_license_url"), bool):
                    require_url = bool(block["require_license_url"])
                if isinstance(block.get("ask_human"), bool):
                    asks_human = bool(block["ask_human"])
                origin = "policy"
            else:
                logger.warning(
                    "[KNOWLEDGE_LICENCE] %s has no `install:` block — using the "
                    "built-in licence allowlist",
                    file_path,
                )
        except Exception as exc:  # noqa: BLE001 - a broken policy must not remove the gate
            logger.error(
                "[KNOWLEDGE_LICENCE] could not read %s (%s) — using the built-in "
                "licence allowlist",
                file_path, exc,
            )
    else:
        logger.warning(
            "[KNOWLEDGE_LICENCE] no install policy at %s — using the built-in "
            "licence allowlist",
            file_path,
        )

    env = _env_licences()
    if env is not None:
        licences = env
        origin = "env"

    return InstallPolicy(
        verified_licences=licences or list(DEFAULT_VERIFIED_LICENCES),
        approval_ttl_seconds=ttl,
        approval_max_uses=max_uses,
        require_license_url=require_url,
        ask_human=asks_human,
        origin=origin,
    )


# ---------------------------------------------------------------------------
# Token subject
# ---------------------------------------------------------------------------

def approval_subject(source: Any) -> str:
    """Canonical identity of the document a human approved.

    The same helper runs at issue time and at redemption time, so the two can
    only agree when they name the same document. A vault root ref
    (``project-vault:Knowledge/x.pdf``) is already canonical and is kept as
    written; a local path is resolved, so passing ``/a/b.pdf`` and
    ``/a/../a/b.pdf`` is one approval and not two.
    """
    text = str(source or "").strip()
    if not text:
        return ""
    normalised = text.replace("\\", "/")
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", normalised):
        return normalised
    try:
        if os.path.exists(normalised):
            return os.path.realpath(normalised)
    except OSError:  # noqa: BLE001 - a path that cannot be resolved stays as written
        pass
    return normalised


# ---------------------------------------------------------------------------
# Issue / redeem
# ---------------------------------------------------------------------------

def issue_install_approval(
    source: Any,
    *,
    license: str = "",
    license_url: str = "",
    title: str = "",
    reason: str = "",
    policy: Optional[InstallPolicy] = None,
) -> Tuple[Optional[str], str]:
    """Issue a one-shot token for installing ``source``. ``(token, error)``.

    Only reachable through ``knowledge_base___approve_install``, which the
    policy gates behind a human confirmation.
    """
    subject = approval_subject(source)
    if not subject:
        return None, "source is required: name the document a human is approving"
    active = policy or load_install_policy()
    try:
        from app.core.policies import approvals
    except Exception as exc:  # noqa: BLE001 - no registry, no install
        return None, f"approval registry unavailable ({type(exc).__name__}: {exc})"

    try:
        token = approvals.issue(
            TOKEN_KIND,
            subject,
            ttl=active.approval_ttl_seconds,
            max_uses=active.approval_max_uses,
            meta={
                "source": subject,
                "title": str(title or ""),
                "license": str(license or ""),
                "license_url": str(license_url or ""),
                "reason": str(reason or ""),
                "issuer": "knowledge_base___approve_install",
            },
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"could not register the approval ({type(exc).__name__}: {exc})"
    return token, ""


def redeem_install_approval(
    approval_id: str, source: Any
) -> Optional[Dict[str, Any]]:
    """Redeem ``approval_id`` for ``source``; return its metadata or ``None``."""
    if not approval_id:
        return None
    subject = approval_subject(source)
    if not subject:
        return None
    try:
        from app.core.policies import approvals
    except Exception as exc:  # noqa: BLE001 - fail closed
        logger.error("[KNOWLEDGE_LICENCE] approval registry unavailable: %s", exc)
        return None
    try:
        meta = approvals.token_meta(str(approval_id)) or {}
        if not approvals.redeem(str(approval_id), TOKEN_KIND, subject):
            logger.warning(
                "[KNOWLEDGE_LICENCE] approval %r for %s is unknown, expired, "
                "already used or was issued for another document",
                str(approval_id)[:12], subject,
            )
            return None
    except Exception as exc:  # noqa: BLE001 - fail closed
        logger.error("[KNOWLEDGE_LICENCE] approval redemption failed: %s", exc)
        return None
    return meta


# ---------------------------------------------------------------------------
# The install gate
# ---------------------------------------------------------------------------

def requirement_text(source: str, license: str, license_url: str = "") -> str:
    """What the caller must do next — used in every refusal message."""
    return (
        "A document may only enter the corpus with a verified licence.\n"
        f"   document : {source or '<unnamed>'}\n"
        f"   licence  : {license or '<none stated>'}\n"
        f"   us       : {license_url or '<no licence URL>'}\n"
        "\n"
        "Two ways forward:\n"
        "  1. The licence is known and allowed (CC-BY, CC-BY-SA, CC0, MIT,\n"
        "     Apache-2.0, public domain): call again with `license` and\n"
        "     `license_url` naming where the licence is stated.\n"
        "  2. The licence is unclear: ask the human, then\n"
        "     `knowledge_base___approve_install(source, title, license)`\n"
        "     (a policy asks them to confirm that exact call) and pass the\n"
        "     returned token as `approval_id`.\n"
        "\n"
        "Do not install it any other way — `needs_decision` is for reporting\n"
        "a decision that is still open, not for installing."
    )


def require_install_authority(
    source: Any,
    *,
    license: str = "",
    license_url: str = "",
    approval_id: str = "",
    policy: Optional[InstallPolicy] = None,
) -> Dict[str, Any]:
    """Decide whether ``source`` may be written to the corpus.

    Returns ``{ok, license, license_url, authority, reason, receipt}``.
    ``authority`` is ``allowlist``, ``human-approval`` or ``""`` (refused).
    """
    active = policy or load_install_policy()
    license_text = str(license or "").strip()
    url_text = str(license_url or "").strip()
    subject = approval_subject(source)

    verified = is_verified(license_text, active.verified_licences)
    if verified and (url_text or not active.require_license_url):
        return {
            "ok": True,
            "license": license_text,
            "license_url": url_text,
            "authority": "allowlist",
            "reason": "licence is on the verified allowlist",
            "receipt": {},
        }

    if verified and active.require_license_url and not url_text:
        # Reported, then falls through to the token path: a human may still
        # approve it, but the claim is not silently trusted.
        logger.warning(
            "[KNOWLEDGE_LICENCE] %s claims %s but names no licence URL — a human "
            "must approve the install",
            subject or "<unnamed>", license_text,
        )

    meta = redeem_install_approval(str(approval_id or ""), source)
    if meta is not None:
        approved_license = str(meta.get("license") or "").strip()
        return {
            "ok": True,
            "license": license_text or approved_license,
            "license_url": url_text or str(meta.get("license_url") or ""),
            "authority": "human-approval",
            "reason": "a human approved installing this document",
            "receipt": {
                "approved_title": str(meta.get("title") or ""),
                "approved_license": approved_license,
                "approved_reason": str(meta.get("reason") or ""),
                "issuer": str(meta.get("issuer") or ""),
            },
        }

    return {
        "ok": False,
        "license": license_text,
        "license_url": url_text,
        "authority": "",
        "reason": (
            "no verified licence and no approval token for this document"
            if approval_id
            else "no verified licence (and no approval token was given)"
        ),
        "receipt": {},
    }


def refusal_payload(
    source: str, decision: Dict[str, Any]
) -> Dict[str, Any]:
    """The JSON body a refused ingest returns (names the next call)."""
    return {
        "status": "refused",
        "reason": "licence-gate",
        "source": source,
        "license": decision.get("license", ""),
        "license_url": decision.get("license_url", ""),
        "detail": decision.get("reason", ""),
        "message": requirement_text(
            source, decision.get("license", ""), decision.get("license_url", "")
        ),
    }


__all__ = [
    "CC_FAMILIES",
    "DEFAULT_APPROVAL_MAX_USES",
    "DEFAULT_APPROVAL_TTL_SECONDS",
    "DEFAULT_VERIFIED_LICENCES",
    "EXACT_LICENCES",
    "InstallPolicy",
    "POLICY_FILE",
    "TOKEN_KIND",
    "approval_subject",
    "is_verified",
    "issue_install_approval",
    "load_install_policy",
    "normalise",
    "redeem_install_approval",
    "refusal_payload",
    "require_install_authority",
    "requirement_text",
]
