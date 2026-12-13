#!/usr/bin/env python3
"""An open licence decision is put to the HUMAN, never to the worker.

The install routine
-------------------
``policies/mcp-install.yaml`` established it and ``policies/knowledge-install.yaml``
mirrors it — it is the routine every install-class decision in this codebase
uses:

1. the **decision** is a tool call (``…___approve_install``) and a policy rule
   with ``enforce: ask`` refuses it, recording the exact call
   (``approvals.record_pending``);
2. the human is asked once (``workspace___ask_human``); an affirmative answer
   releases *that* call (``approvals.maybe_approve_from_answer``);
3. the released call issues a one-shot token (``approvals.issue``);
4. the **install** is not a tool call, so it redeems the token
   (``approvals.redeem``) before it writes.

The scout is supposed to run that inline. When it does not — it ran out of
turns, it answered without asking, the run was cut short — discovery used to
hand ``needs_decision`` to the **worker**, which cannot decide a licence and is
told not to install. The operator, who can decide it, never saw the question.

This module runs the same routine from Python, once per still-open candidate, at
the end of the discovery run. It is deliberately **not** a second gate: the gate
stays in :func:`licences.require_install_authority` on the one write path, and
the approval is the same one ``ask_human`` records for an ``enforce: ask`` rule.
Nothing here can install unless ``approvals.is_approved`` says yes for that exact
call — so a HITL *timeout* (which answers ``"approve"`` so an unattended run can
continue) cannot install anything either.

What it will not do
-------------------
It does not install anything a human did not approve. The one thing it *does*
do on its own is the download: a candidate that only exists as a URL is fetched
from a host the operator allowlisted (``policies/knowledge-fetch.yaml``) into
``project-vault:Knowledge/_incoming/``, and **that** file is what the question
names and what the approval is bound to. A download is egress, not a licence, so
a refused host or a refused file leaves the decision open **with the reason** —
it never becomes an install.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: The tool a human's approval is bound to. ``policies/knowledge-install.yaml``
#: refuses it until a human answered, which is what makes this the same routine
#: the scout uses.
APPROVAL_TOOL = "knowledge_base___approve_install"

#: Where a document that is not in the vault yet has to be placed, for the
#: report to name (`project-vault:Knowledge/<file>`).
DEFAULT_VAULT_HINT = "project-vault:Knowledge/"

#: The egress policy that decides which hosts a download may reach. Named in a
#: refusal so the operator knows which file to edit.
FETCH_POLICY_HINT = "policies/knowledge-fetch.yaml"

#: The licence policy. Named when the source states a licence that is not on the
#: allowlist, so the operator knows which line to add.
INSTALL_POLICY_HINT = "policies/knowledge-install.yaml"

#: Last-resort corpus label when neither the candidate nor the report names one.
#: A document needs one: an empty label makes its ``kb_ref`` unreadable.
FALLBACK_CORPUS = "general"

#: Candidate keys that mean "this document is already here, so it can be
#: installed". ``url``/``source_url`` are deliberately *not* in this list.
_LOCAL_KEYS = ("source", "source_path", "root_ref", "path", "file")

AskFn = Callable[[str, Dict[str, Any]], Awaitable[str]]


# ---------------------------------------------------------------------------
# The decision, as this module reads it
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OpenDecision:
    """One candidate whose licence is not settled."""

    title: str = ""
    url: str = ""
    source: str = ""
    license: str = ""
    license_url: str = ""
    corpus: str = ""
    question: str = ""
    reason: str = ""

    @property
    def label(self) -> str:
        return self.title or self.source or self.url or "<unnamed document>"

    @property
    def installable(self) -> bool:
        """True when the document is on disk, so an approval can install it."""
        return _resolves(self.source)


def _text(value: Any) -> str:
    return str(value or "").strip()


def _resolves(source: str) -> bool:
    """True when ``source`` names a document this process can read.

    Uses the ingest path's own resolver, so "installable" here means exactly
    what the install would mean — not a second notion of where files live.
    """
    if not source:
        return False
    try:
        from langgraph_crew_knowledge_base.ingest import resolve_root_path

        path = resolve_root_path(source)
    except Exception as exc:  # noqa: BLE001 - unknown root is not installable
        logger.warning(
            "[KNOWLEDGE_DECISION] cannot resolve %r (%s) — treating it as "
            "not installable", source, exc,
        )
        return False
    return bool(path) and os.path.isfile(path)


def view_of(item: Dict[str, Any], *, corpus: str = "") -> OpenDecision:
    """The fields of a ``needs_decision`` entry, whatever the scout wrote."""
    source = ""
    for key in _LOCAL_KEYS:
        source = _text(item.get(key))
        if source:
            break
    url = _text(item.get("url") or item.get("source_url") or item.get("link"))
    return OpenDecision(
        title=_text(item.get("title") or item.get("name")),
        url=url,
        source=source,
        license=_text(item.get("license") or item.get("licence")),
        license_url=_text(item.get("license_url") or item.get("licence_url")),
        corpus=_text(item.get("corpus")) or _text(corpus),
        question=_text(item.get("question")),
        reason=_text(item.get("reason") or item.get("why")),
    )


def _asked(item: Dict[str, Any]) -> bool:
    """True when a human was already asked about this candidate.

    One question per candidate per run: an item the scout asked about must not
    be asked again here. The explicit flag is the contract; an answer that is
    not the "no answer" placeholder also counts, so a report written before the
    flag existed does not get the same question twice.
    """
    value = item.get("asked")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "ja"}
    answer = _text(item.get("answer")).lower()
    return bool(answer) and not answer.startswith("no answer")


#: Public name for :func:`_asked` — the console renderer classifies the same
#: items and must apply the same rule.
was_asked = _asked


# ---------------------------------------------------------------------------
# The question
# ---------------------------------------------------------------------------

def question_for(decision: OpenDecision) -> str:
    """What the operator is asked, with everything needed to decide it."""
    lines = ["Install this document into the knowledge corpus?", ""]
    lines.append(f"  document : {decision.title or '<unnamed>'}")
    if decision.source:
        lines.append(f"  source   : {decision.source}")
    if decision.url:
        lines.append(f"  url      : {decision.url}")
    lines.append(f"  licence  : {decision.license or 'unclear — nothing found'}")
    lines.append(
        f"  stated at: {decision.license_url or 'not found'}"
    )
    if decision.reason:
        lines.append(f"  why      : {decision.reason}")
    lines.append("")
    if not decision.installable:
        lines.append(
            f"  note: the file is not in the vault yet — place it under "
            f"{DEFAULT_VAULT_HINT} and the install is one call."
        )
    lines.append(
        "Reply \"ja\" (with the licence if you know it, e.g. \"ja, CC-BY-4.0\") "
        "to install, \"nein\" to skip it."
    )
    return "\n".join(lines)


def _context_for(decision: OpenDecision) -> Dict[str, Any]:
    return {
        "type": "knowledge_licence_decision",
        "title": decision.title,
        "source": decision.source,
        "url": decision.url,
        "license": decision.license,
        "license_url": decision.license_url,
        "reason": decision.reason,
    }


def _approval_args(decision: OpenDecision) -> Dict[str, Any]:
    """The arguments the human's approval is bound to.

    Must match what ``knowledge_base___approve_install`` would receive, because
    ``approvals`` keys an approval by ``(scope, tool, sha256(args))``.
    """
    return {
        "source": decision.source or decision.url,
        "title": decision.title,
        "license": decision.license,
        "license_url": decision.license_url,
        "reason": decision.reason or "licence unclear — reported by discovery",
    }


def _fetch(decision: OpenDecision) -> Tuple[Optional[OpenDecision], str, Dict[str, Any]]:
    """Bring a URL candidate into the vault. ``(decision, error, fetch_record)``.

    A licence question about a document nobody can read is not a decision, so a
    candidate that only exists as a URL is downloaded first — into
    ``project-vault:Knowledge/_incoming/``, from a host the operator allowlisted.
    The returned decision names the downloaded file, so the question and the
    approval are both about something concrete.

    On failure the decision is returned unchanged with the reason: an unlisted
    host, a landing page or a size limit is a boundary, and the operator is told
    which one.
    """
    if decision.installable or not decision.url:
        return decision, "", {}

    try:
        from langgraph_crew_knowledge_base.fetch import fetch_json
    except Exception as exc:  # noqa: BLE001 - no module, no download, reported
        return decision, f"the fetch step is unavailable ({exc})", {}

    try:
        payload = fetch_json(decision.url, title=decision.title)
    except Exception as exc:  # noqa: BLE001 - a fetch must not break the run
        logger.warning(
            "[KNOWLEDGE_DECISION] fetching %s raised %s: %s",
            decision.url, type(exc).__name__, exc,
        )
        return decision, f"{type(exc).__name__}: {exc}", {}

    record = {
        "title": _text(payload.get("title")) or decision.title,
        "url": decision.url,
        "status": _text(payload.get("status")) or "error",
        "root_ref": _text(payload.get("root_ref")),
        "sha256": _text(payload.get("sha256")),
        "bytes": payload.get("bytes"),
        "reason": _text(payload.get("reason")),
        # The licence the SOURCE states (resolver), not the one a model claimed.
        # This is what the install gate accepts and what is recorded per chunk.
        "license": _text(payload.get("license")),
        "license_url": _text(payload.get("license_url")),
        "license_authority": _text(payload.get("license_authority")),
        "doi": _text(payload.get("doi")),
        "oa_status": _text(payload.get("oa_status")),
        "license_note": _text(payload.get("license_note")),
    }
    if record["status"] != "downloaded":
        logger.warning(
            "[KNOWLEDGE_DECISION] could not fetch %s: %s",
            decision.url, record["reason"] or record["status"],
        )
        return decision, record["reason"] or record["status"], record

    return replace(decision, source=record["root_ref"]), "", record


def _note_fetch(report: Dict[str, Any], record: Dict[str, Any]) -> None:
    """Record a download in ``round3_installed.fetched`` (created when absent)."""
    round3 = report.get("round3_installed")
    if not isinstance(round3, dict):
        round3 = {}
        report["round3_installed"] = round3
    fetched = round3.get("fetched")
    if not isinstance(fetched, list):
        fetched = []
        round3["fetched"] = fetched
    fetched.append(record)


# ---------------------------------------------------------------------------
# Candidates the scout found and did not install
# ---------------------------------------------------------------------------

def _norm(text: Any) -> str:
    return " ".join(str(text or "").split()).lower()


def _already_installed(report: Dict[str, Any]) -> set:
    """Titles/ids the report says are already in the corpus.

    A candidate that shows up under ``round3_installed.chunked`` was installed
    by the scout and must not be installed a second time.
    """
    round3 = report.get("round3_installed")
    done = set()
    if isinstance(round3, dict):
        for entry in round3.get("chunked") or []:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("status") or "").strip().lower() not in ("indexed", "ok"):
                continue
            for key in ("title", "book_id"):
                if _norm(entry.get(key)):
                    done.add(_norm(entry[key]))
    return done


#: Reasons the scout may use to say "do NOT install this candidate".
#: An explicit code is the only way to opt a candidate out: a free-text reason
#: cannot be trusted to mean a disqualifier — "the worker can search the web
#: anyway" reads like a reason and is exactly the excuse that emptied the corpus.
SKIP_REASON_CODES = ("duplicate", "paywalled", "wrong_document", "out_of_scope")


def _explicit_skips(report: Dict[str, Any]) -> Dict[str, str]:
    """Candidates the scout deliberately rejected, keyed by title/url.

    Only entries that name a ``reason_code`` from :data:`SKIP_REASON_CODES`
    count. Everything else under ``round3_installed.skipped`` is advice, and a
    candidate it does not disable is still installed by the run.
    """
    round3 = report.get("round3_installed")
    if not isinstance(round3, dict):
        return {}
    skips: Dict[str, str] = {}
    for entry in round3.get("skipped") or []:
        if not isinstance(entry, dict):
            continue
        code = _text(entry.get("reason_code") or entry.get("skip_code"))
        if code not in SKIP_REASON_CODES:
            continue
        for key in ("title", "url", "source_url"):
            if _norm(entry.get(key)):
                skips[_norm(entry[key])] = code
    return skips


def candidate_decisions(
    report: Dict[str, Any], *, corpus: str = ""
) -> List[OpenDecision]:
    """The web candidates the scout found but left uninstalled.

    This is the step that was missing between the runs: discovery would report
    twelve papers that answer the task, decide that "the worker will find them
    on the web anyway", and hand the task on with an empty corpus. The worker
    cannot install anything (the licence gate refuses it), so the material was
    lost in the handoff.

    Every candidate that the report does not already show as installed becomes a
    decision here — installed directly when its licence is on the allowlist, put
    to the human when it is not.
    """
    round2 = report.get("round2_web")
    if not isinstance(round2, dict):
        return []
    candidates = round2.get("candidates")
    if not isinstance(candidates, list):
        return []

    done = _already_installed(report)
    rejected = set(_explicit_skips(report))
    asked = {
        _norm(item.get("title") or item.get("url") or item.get("source_url"))
        for item in (round2.get("needs_decision") or [])
        if isinstance(item, dict)
    }

    found: List[OpenDecision] = []
    seen: set = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        decision = view_of(
            {
                **candidate,
                # A candidate names its link as `source_url`; the decision shape
                # calls it `url`.
                "url": candidate.get("url") or candidate.get("source_url"),
            },
            corpus=corpus,
        )
        keys = {_norm(decision.title), _norm(decision.url)}
        if not (keys - {""}):
            continue
        if keys & done or keys & asked or keys & rejected or keys & seen:
            # ``rejected`` is the ONE escape hatch, and it needs a reason code (a
            # duplicate, a paywall, the wrong document). A free-text reason does
            # not disable a candidate: "the worker will search the web anyway"
            # is a sentence, not a disqualifier.
            continue
        seen |= keys
        found.append(decision)
    return found


def _auto_installable(decision: OpenDecision) -> bool:
    """True when the licence settles it without a human.

    Same rule the write path applies: an allowlisted licence **and** the URL
    that states it (``knowledge_base___ingest_from_root`` refuses a claim it
    cannot substantiate).
    """
    from langgraph_crew_knowledge_base import licences

    try:
        return bool(
            decision.license
            and decision.license_url
            and licences.is_verified(decision.license)
        )
    except Exception as exc:  # noqa: BLE001 - unknown is not installable
        logger.warning(
            "[KNOWLEDGE_DECISION] cannot check the licence of %s (%s) — a human "
            "decides", decision.label, exc,
        )
        return False


def _item_of(decision: OpenDecision, **extra: Any) -> Dict[str, Any]:
    """A ``needs_decision`` entry for a decision this module constructed."""
    item = {
        "title": decision.title,
        "url": decision.url or None,
        "source": decision.source or None,
        "license": decision.license,
        "license_url": decision.license_url,
        "reason": decision.reason,
        "asked": False,
        "from": "web_candidate",
    }
    item.update({k: v for k, v in extra.items() if v})
    return {k: v for k, v in item.items() if v is not None}


# ---------------------------------------------------------------------------
# The two steps that act
# ---------------------------------------------------------------------------

def _install(
    decision: OpenDecision, *, license: str, license_url: str, approval_id: str
) -> Dict[str, Any]:
    """Install through the one write path (which redeems the token itself)."""
    from langgraph_crew_knowledge_base.ingest import (
        knowledge_base___ingest_from_root,
    )

    try:
        raw = knowledge_base___ingest_from_root(
            root_ref=decision.source,
            corpus=decision.corpus or FALLBACK_CORPUS,
            title=decision.title or None,
            license=license,
            license_url=license_url,
            approval_id=approval_id,
            background=True,
        )
    except Exception as exc:  # noqa: BLE001 - one bad document must not stop the rest
        logger.warning(
            "[KNOWLEDGE_DECISION] installing %s raised %s: %s",
            decision.label, type(exc).__name__, exc,
        )
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning(
            "[KNOWLEDGE_DECISION] install of %s answered with non-JSON: %s",
            decision.label, str(raw)[:200],
        )
        return {"status": "error", "message": str(raw)[:500]}
    return payload if isinstance(payload, dict) else {"status": "error"}


def _assign(book_id: str, *, agent: str, customer: str, project: str) -> str:
    """Bind the new title to the agent that runs the task. Returns a note."""
    if not book_id or not agent:
        return "" if not agent else "not assigned: the chunk returned no book_id"
    try:
        from langgraph_crew_knowledge_base.tools import (
            knowledge_base___assign_to_agent,
        )

        knowledge_base___assign_to_agent(
            agent_id=agent,
            book_ids=[book_id],
            assigned_by="knowledge_discovery",
            scope="project",
            customer=customer,
            project=project,
        )
    except Exception as exc:  # noqa: BLE001 - a failed binding is reported
        logger.warning(
            "[KNOWLEDGE_DECISION] installed %s but could not assign it to %s: %s",
            book_id, agent, exc,
        )
        return f"not assigned ({type(exc).__name__}: {exc})"
    return f"assigned to {agent} (project scope)"


def _answer_provenance() -> Tuple[bool, str]:
    """``(not_a_human_answer, why)`` for the answer that just came back.

    Unknown is treated as "no human answered": the cost of a missed install is a
    second question, the cost of installing on a timer's word is a document
    nobody reviewed.
    """
    try:
        from tools.ask_human_tool import _last_answer_was_auto

        if bool(_last_answer_was_auto()):
            return True, (
                "the HITL timeout answered for nobody — a timed-out question is "
                "not an approval"
            )
        return False, ""
    except Exception as exc:  # noqa: BLE001 - fail closed
        logger.warning(
            "[KNOWLEDGE_DECISION] cannot tell whether a human answered (%s) — "
            "refusing to install", exc,
        )
        return True, f"could not verify that a human answered ({exc})"


def _licence_from_answer(answer: str) -> str:
    """The licence the human named in their answer (``"ja, CC-BY-4.0"``).

    Only a licence the install policy itself accepts is taken from the answer:
    the operator's words are the decision, but a licence that is not on the
    allowlist must not become an allowlisted one by being typed. The full
    answer is kept with the install record either way.
    """
    from langgraph_crew_knowledge_base import licences

    for token in str(answer or "").replace(",", " ").split():
        candidate = token.strip(".!?:;()[]'\"`")
        if candidate and licences.is_verified(candidate):
            return candidate
    return ""


def corpus_from_report(report: Dict[str, Any]) -> str:
    """The corpus this run used, when the report says so.

    A decision inherited from the scout may not name its corpus. Installing into
    a differently-named one would create a second, parallel corpus for the same
    book, so the report is asked first.
    """
    installed = report.get("round3_installed")
    if isinstance(installed, dict):
        for entry in installed.get("chunked") or []:
            if isinstance(entry, dict) and str(entry.get("corpus") or "").strip():
                return str(entry["corpus"]).strip()
    existing = report.get("round1_existing")
    if isinstance(existing, dict):
        for entry in existing.get("found") or []:
            ref = str(entry.get("kb_ref") or "") if isinstance(entry, dict) else ""
            if ref.startswith("knowledge_base:") and "/" in ref:
                return ref.split(":", 1)[1].split("/", 1)[0]
    return ""


async def _default_ask(question: str, context: Dict[str, Any]) -> str:
    """The human, through the same entry point the agent's tool uses."""
    from tools.ask_human_tool import ask_human_async

    return await ask_human_async(question, context)


# ---------------------------------------------------------------------------
# The routine
# ---------------------------------------------------------------------------

def _policy_asks_human() -> bool:
    """Whether discovery stops to ask. Default: it does not.

    An unattended run that blocks on a question installs nothing and reports
    "awaiting a human" — which is how a report full of papers and an empty
    corpus were produced. The licence gate still decides what may be installed;
    this switch only decides whether "undecided" becomes a question or a note.
    """
    try:
        from langgraph_crew_knowledge_base import licences

        return bool(licences.load_install_policy().ask_human)
    except Exception as exc:  # noqa: BLE001 - an unreadable policy does not ask
        logger.warning(
            "[KNOWLEDGE_DECISION] cannot read the licence policy (%s) — "
            "discovery will not ask", exc,
        )
        return False


def _approvals():
    """The approvals store, or ``None`` when it is unavailable (fail closed)."""
    try:
        from app.core.policies import approvals

        return approvals
    except Exception as exc:  # noqa: BLE001 - no store, no approval, no install
        logger.error(
            "[KNOWLEDGE_DECISION] approvals unavailable (%s) — no decision can "
            "be settled", exc,
        )
        return None


def _carries_doi(decision: OpenDecision) -> bool:
    """True when the candidate names a DOI, so the source can state a licence.

    A scout's ``"license": "CC-BY-4.0"`` is a claim; the register entry behind
    the DOI is the authority. That is worth a lookup even when the claim looks
    unusable — it was wrong twice in one real report (``cc-by-nc`` claimed as
    ``cc-by-4.0``, and a closed paper claimed as open access).
    """
    from langgraph_crew_knowledge_base.fetch import doi_of

    return bool(doi_of(decision.url) or doi_of(decision.license_url))


def _auto_install(
    report: Dict[str, Any],
    decision: OpenDecision,
    *,
    agent: str,
    customer: str,
    project: str,
    summary: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Fetch and install one candidate without asking. Leftover item on failure.

    The licence used is the one the SOURCE states (the open-access register),
    not the one the scout claimed: the gate must not accept a model's memory.
    When the source states no usable licence, nothing is installed — and that
    is reported with the licence it did find, never turned into a question.
    """
    from langgraph_crew_knowledge_base import licences

    corpus = decision.corpus or FALLBACK_CORPUS
    decision, fetch_error, fetch_record = _fetch(decision)
    if not fetch_error and _indexed_title(corpus, decision.title or _title_of(fetch_record)):
        # The scout installed it before answering (round 3), so it is already
        # chunked and assigned. Fetching it again would add a second book for
        # the same paper — two copies of one title answer every query twice.
        summary["already_installed"] += 1
        logger.warning(
            "[KNOWLEDGE_DECISION] %r is already indexed in %s — not chunked "
            "again", decision.title or _title_of(fetch_record), corpus,
        )
        return None

    if fetch_record:
        _note_fetch(report, fetch_record)
    if fetch_error:
        summary["not_fetchable"] += 1
        return _item_of(
            decision,
            reason="not downloaded",
            detail=(
                f"not downloaded: {fetch_error} — an operator can allow the host "
                f"in {FETCH_POLICY_HINT} or place the file under "
                f"{DEFAULT_VAULT_HINT}"
            ),
        )
    if fetch_record:
        summary["fetched"] += 1

    record = fetch_record or {}
    license = record.get("license") or decision.license
    license_url = record.get("license_url") or decision.license_url
    authority = record.get("license_authority") or ""
    if not authority and decision.license:
        # No register answered: the licence is the scout's claim. The gate still
        # has to accept it, and the install record says where it came from — an
        # unverifiable claim must never look like a verified one.
        authority = "candidate-claim (no source to verify it)"

    if not license or not licences.is_verified(license):
        # The register answered and its answer is not installable. Saying so is
        # the whole point: "12 candidates, 0 installed" must never be silent.
        summary["not_installable"] += 1
        if record.get("doi") or record.get("oa_status"):
            summary["not_open_access"] += 1
        return _item_of(
            decision,
            license=license,
            license_url=license_url,
            reason="licence not verified",
            detail=(
                f"downloaded, not installed: the source states "
                f"{license or 'no licence'}"
                + (f" (open access: {record.get('oa_status')})"
                   if record.get("oa_status") else "")
                + f" — not on the verified allowlist in "
                f"{INSTALL_POLICY_HINT}; the file is under "
                f"{record.get('root_ref') or DEFAULT_VAULT_HINT}"
            ),
        )

    payload = _install(
        decision,
        license=license,
        license_url=license_url,
        approval_id="",
    )
    status = _text(payload.get("status")) or _text(payload.get("error")) or "error"
    book_id = _text(payload.get("book_id"))
    install_record = _install_record(
        decision, payload, license=license,
        license_url=license_url, answer="",
        by=f"knowledge_discovery (licence: {authority or 'allowlist'})",
    )
    _append_install(report, install_record)

    if status != "indexed":
        summary["failed"] += 1
        logger.warning(
            "[KNOWLEDGE_DECISION] automatic install of %s returned %r: %s",
            decision.label, status, _text(payload.get("error")) or _text(payload.get("reason")),
        )
        return _item_of(
            decision,
            detail=(
                "not installed automatically: "
                f"{_text(payload.get('error')) or _text(payload.get('reason')) or status}"
            ),
        )

    summary["auto_installed"] += 1
    note = _assign(book_id, agent=agent, customer=customer, project=project)
    if note:
        install_record["assignment"] = note
    return None


def _indexed_title(corpus: str, title: str) -> str:
    """The ``book_id`` a title is already indexed under, or ``""``.

    The scout installs in round 3; the run's own candidate pass then sees the
    same title in ``round2_web.candidates`` and must not fetch and chunk it a
    second time. Comparing titles is what makes that check possible before a
    download — the file it would fetch has a content-hash name, so a path check
    cannot see it.
    """
    wanted = _norm(title)
    if not wanted or not corpus:
        return ""
    try:
        from langgraph_crew_knowledge_base.indexer import COLLECTION
        from langgraph_crew_knowledge_base.tools import _qdrant
        from qdrant_client import models as qm

        client = _qdrant()
        points, _ = client.scroll(
            collection_name=COLLECTION,
            scroll_filter=qm.Filter(must=[
                qm.FieldCondition(key="corpus", match=qm.MatchValue(value=corpus))
            ]),
            limit=4096,
            with_payload=["book_id", "title"],
            with_vectors=False,
        )
    except Exception as exc:  # noqa: BLE001 - unseen corpus must not block a fetch
        logger.warning(
            "[KNOWLEDGE_DECISION] cannot check whether %r is already in %s (%s) "
            "— installing it again", title, corpus, exc,
        )
        return ""
    for point in points:
        payload = point.payload or {}
        if _norm(payload.get("title")) == wanted or _norm(payload.get("book_id")) == wanted:
            return _text(payload.get("book_id"))
    return ""


def _title_of(record: Optional[Dict[str, Any]]) -> str:
    """The title a fetch answer states (the register's, when it has one)."""
    return _text((record or {}).get("title"))


def _install_record(
    decision: OpenDecision,
    payload: Dict[str, Any],
    *,
    license: str,
    license_url: str,
    answer: str,
    by: str,
) -> Dict[str, Any]:
    """What ``round3_installed`` records for one install."""
    return {
        "title": decision.title or _text(payload.get("book_id")),
        "book_id": _text(payload.get("book_id")),
        "corpus": decision.corpus,
        "source": decision.source,
        "url": decision.url,
        "status": _text(payload.get("status")) or _text(payload.get("error")) or "error",
        "license": payload.get("license") or license,
        "license_url": payload.get("license_url") or license_url,
        "license_authority": payload.get("license_authority", ""),
        "chunks": payload.get("chunks"),
        "answer": answer,
        "installed_by": by,
    }


async def settle_open_decisions(
    report: Dict[str, Any],
    *,
    ask: Optional[AskFn] = None,
    ask_human: Optional[bool] = None,
    agent: str = "",
    customer: str = "",
    project: str = "",
    corpus: str = "",
) -> Dict[str, Any]:
    """Install what the run can, and record what it could not.

    Discovery runs unattended: it does **not** stop to ask. A licence the source
    states and the policy accepts is installed; anything else is recorded with
    the reason (`asked: false`) so the operator sees it afterwards, instead of a
    run that blocks on a question nobody is watching. ``ask_human=True`` (or
    ``install.ask_human: true`` in ``policies/knowledge-install.yaml``) restores
    the interactive question for callers that have a human at the prompt.

    Mutates ``report`` in place: an installed candidate leaves
    ``round2_web.needs_decision`` and appears in ``round3_installed``.

    Returns a summary, also stored under ``report["_meta"]["decisions"]``.
    """
    summary: Dict[str, Any] = {
        "asked": 0,
        "installed": 0,
        "declined": 0,
        "unanswered": 0,
        "already_asked": 0,
        "not_installable": 0,
        "not_open_access": 0,
        "not_fetchable": 0,
        "already_installed": 0,
        "fetched": 0,
        "auto_installed": 0,
        "candidates": 0,
        "skipped_by_scout": 0,
        "failed": 0,
        "kept": 0,
    }

    section = report.get("round2_web")
    items = section.get("needs_decision") if isinstance(section, dict) else None
    if not isinstance(items, list):
        items = []
    items = list(items)

    approvals = _approvals()
    ask_fn: AskFn = ask or _default_ask
    base_corpus = _text(corpus) or corpus_from_report(report)
    still_open: List[Any] = []

    # ── First: the candidates the scout found but did not install ──────
    # A report full of papers that answer the task and an empty corpus was the
    # handoff defect: the worker cannot install (the gate refuses it), so the
    # material died between the runs. A candidate whose licence is on the
    # allowlist is installed here, without a question; everything else joins
    # the decisions below, so a human still decides it.
    candidates = candidate_decisions(report, corpus=base_corpus)
    summary["candidates"] = len(candidates)
    # Candidates the scout rejected with a reason code (a duplicate, a paywall,
    # the wrong paper). Counted so the report shows what was deliberately left
    # out instead of quietly installing or quietly dropping it.
    summary["skipped_by_scout"] = len(_explicit_skips(report))
    for decision in candidates:
        if not _auto_installable(decision) and not _carries_doi(decision):
            # Neither a licence the policy accepts nor a DOI that could state a
            # better one: nothing to download, nothing to check. Recorded, not
            # asked — the scout's own wording cannot lower the gate. The count is
            # made where the item is written, so it is not doubled here.
            items.append(
                _item_of(
                    decision,
                    reason="licence not verified",
                    detail=(
                        "not installed: no licence on the candidate and no DOI to "
                        f"check it against — add the licence to "
                        f"{INSTALL_POLICY_HINT} to install it automatically"
                    ),
                )
            )
            continue
        leftover = _auto_install(
            report,
            decision,
            agent=agent,
            customer=customer,
            project=project,
            summary=summary,
        )
        if leftover is not None:
            # Not asked: either the host is not allowlisted or the install
            # failed. Both are reported with the reason, and asking a human
            # about a document the run cannot install would be noise.
            still_open.append(leftover)

    if (
        not items
        and not still_open
        and not summary["auto_installed"]
        and not summary["skipped_by_scout"]
    ):
        # Nothing to ask, nothing installed and nothing deliberately rejected: an
        # empty pass leaves no trace, so a report without a web round does not
        # grow an empty decisions block.
        return summary

    # ── Does this run ask at all? ──────────────────────────────────────
    # Discovery is unattended: a question nobody answers is worse than a
    # recorded "not installed, because …". ``install.ask_human: true`` in the
    # licence policy (or an explicit ``ask_human=True``) turns the question
    # back on for a caller that does have a human at the prompt.
    if ask_human is None:
        ask_human = _policy_asks_human()

    if not ask_human:
        for item in items:
            if not isinstance(item, dict):
                still_open.append(item)
                summary["kept"] += 1
                continue
            if _asked(item):
                # The scout asked before it answered; keep what it was told.
                still_open.append(item)
                summary["already_asked"] += 1
                continue
            still_open.append(
                {
                    **item,
                    "asked": False,
                    "detail": item.get("detail") or (
                        "not installed: no licence the policy accepts, and this "
                        "run does not ask. Add it to "
                        f"{INSTALL_POLICY_HINT} or install it by hand."
                    ),
                }
            )
            summary["not_installable"] += 1
        return _finish(report, still_open, summary, section)

    for item in items:
        if not isinstance(item, dict):
            # An older payload may hold a string. Keep it; it is not ours to drop.
            still_open.append(item)
            summary["kept"] += 1
            continue

        if _asked(item):
            # One question per candidate: the scout already put this one.
            still_open.append(item)
            summary["already_asked"] += 1
            continue

        decision = view_of(item, corpus=base_corpus)
        if approvals is None:
            still_open.append(
                {
                    **item,
                    "asked": False,
                    "answer": "not asked: the approval store is unavailable",
                }
            )
            summary["failed"] += 1
            continue

        # A licence question about a document nobody can read is not a decision.
        # A candidate that only exists as a URL is fetched first — allowlisted
        # hosts only — so the human is asked about a file the install can use.
        decision, fetch_error, fetch_record = _fetch(decision)
        if fetch_record:
            _note_fetch(report, fetch_record)
        if fetch_error:
            summary["not_fetchable"] += 1
            still_open.append(
                {
                    **item,
                    "asked": False,
                    "detail": (
                        f"not downloaded: {fetch_error} — an operator can allow "
                        f"the host in {FETCH_POLICY_HINT} or place the file under "
                        f"{DEFAULT_VAULT_HINT}; nothing was asked, because the "
                        "install could not run either way"
                    ),
                }
            )
            continue
        if fetch_record:
            summary["fetched"] += 1

        args = _approval_args(decision)
        try:
            # Step 1: the exact call a "yes" will release (what the policy's
            # ``enforce: ask`` wrapper records when it refuses the tool call).
            approvals.record_pending(APPROVAL_TOOL, args)
        except Exception as exc:  # noqa: BLE001 - fail closed, visibly
            logger.warning(
                "[KNOWLEDGE_DECISION] could not record the pending call for %s: %s",
                decision.label, exc,
            )
            still_open.append(
                {**item, "asked": False, "answer": f"not asked: {exc}"}
            )
            summary["failed"] += 1
            continue

        try:
            # Step 2: one question, with everything the human needs to decide.
            answer = await ask_fn(question_for(decision), _context_for(decision))
        except Exception as exc:  # noqa: BLE001 - an ask must not break the run
            logger.warning(
                "[KNOWLEDGE_DECISION] asking about %s failed: %s",
                decision.label, exc,
            )
            still_open.append(
                {**item, "asked": False, "answer": f"not asked: {exc}"}
            )
            summary["failed"] += 1
            continue

        summary["asked"] += 1
        answer = _text(answer)

        not_human, why = _answer_provenance()
        if not_human:
            # ``HITL_AUTO_EXECUTE_TIMEOUT`` answers "approve" so an unattended
            # run can continue. That is a timer, not a human: it approves
            # nothing (the same rule ``ask_human`` applies to a policy call).
            summary["unanswered"] += 1
            still_open.append(
                _settled(
                    item,
                    decision,
                    answer,
                    released=False,
                    extra=why,
                )
            )
            continue

        # Step 3: the answer becomes an approval exactly where a policy rule's
        # ``enforce: ask`` does — inside ``ask_human`` itself
        # (``approvals.maybe_approve_from_answer``). This module never converts
        # an answer itself, so it cannot convert one a human did not give.
        released = False
        try:
            released = bool(approvals.is_approved(APPROVAL_TOOL, args))
        except Exception as exc:  # noqa: BLE001 - fail closed
            logger.warning(
                "[KNOWLEDGE_DECISION] approval check failed for %s: %s",
                decision.label, exc,
            )

        if not released:
            summary["declined" if answer else "unanswered"] += 1
            still_open.append(_settled(item, decision, answer, released=False))
            continue

        if not decision.installable:
            # The licence is settled; the document is not here yet. Say which.
            summary["not_installable"] += 1
            try:
                # The "yes" covered exactly this call and cannot be spent on an
                # install, so it must not stay live for three days.
                approvals.consume(APPROVAL_TOOL, args)
            except Exception:  # noqa: BLE001 - TTL prunes it anyway
                pass
            still_open.append(
                _settled(
                    item,
                    decision,
                    answer,
                    released=True,
                    license=_licence_from_answer(answer),
                    extra=(
                        "approved, but the file is not in the vault"
                        + (f" — place it under {DEFAULT_VAULT_HINT}" if not (
                            decision.source
                        ) else f" ({decision.source} does not resolve)")
                    ),
                )
            )
            continue

        installed = _install_approved(
            report,
            decision,
            answer=answer,
            license=_licence_from_answer(answer) or decision.license,
            args=args,
            approvals=approvals,
            agent=agent,
            customer=customer,
            project=project,
            summary=summary,
        )
        if not installed:
            still_open.append(
                _settled(item, decision, answer, released=True)
            )

    return _finish(report, still_open, summary, section)


def _finish(
    report: Dict[str, Any],
    still_open: List[Any],
    summary: Dict[str, Any],
    section: Any,
) -> Dict[str, Any]:
    """Write what stayed open back into the report. ``summary`` (same object)."""
    if not isinstance(section, dict):
        # A report without a web round still gets a place to record what the
        # candidate pass did, so nothing is silently dropped.
        section = {}
        report["round2_web"] = section
    section["needs_decision"] = still_open
    # Two different situations must not print the same line: a question the
    # operator has to answer, and a document the run could not install. The
    # console used to call both "decision(s) awaiting a human".
    summary["awaiting"] = sum(
        1 for item in still_open
        if isinstance(item, dict) and _asked(item)
    )
    summary["blocked"] = len(still_open) - summary["awaiting"]
    report.setdefault("_meta", {})["decisions"] = {
        **summary,
        "source": "policy+ask_human" if summary["asked"] else "policy (unattended)",
    }
    return summary


def _install_approved(
    report: Dict[str, Any],
    decision: OpenDecision,
    *,
    answer: str,
    license: str,
    args: Dict[str, Any],
    approvals: Any,
    agent: str,
    customer: str,
    project: str,
    summary: Dict[str, Any],
) -> bool:
    """Issue the token, install, assign. ``False`` means it stayed open."""
    from langgraph_crew_knowledge_base import licences

    token, error = licences.issue_install_approval(
        decision.source,
        license=license,
        license_url=decision.license_url,
        title=decision.title,
        reason=decision.reason or "licence decision settled by a human",
    )
    try:
        # Consumed only after the call succeeded — the ordering the policy
        # wrapper uses, so deeper layers still see the approval.
        approvals.consume(APPROVAL_TOOL, args)
    except Exception as exc:  # noqa: BLE001 - TTL prunes it anyway
        logger.debug("[KNOWLEDGE_DECISION] approval not consumed: %s", exc)

    if not token:
        logger.warning(
            "[KNOWLEDGE_DECISION] no token for %s: %s", decision.label, error,
        )
        summary["failed"] += 1
        return False

    payload = _install(
        decision,
        license=license,
        license_url=decision.license_url,
        approval_id=token,
    )
    status = _text(payload.get("status")) or _text(payload.get("error")) or "error"
    book_id = _text(payload.get("book_id"))
    record = {
        "title": decision.title or book_id,
        "book_id": book_id,
        "corpus": decision.corpus,
        "source": decision.source,
        "status": status,
        "license": payload.get("license") or license,
        "license_url": payload.get("license_url") or decision.license_url,
        "license_authority": payload.get("license_authority", ""),
        "chunks": payload.get("chunks"),
        "answer": answer,
        "installed_by": "knowledge_discovery (human approval)",
    }
    _append_install(report, record)

    if status != "indexed":
        logger.warning(
            "[KNOWLEDGE_DECISION] human-approved install of %s returned %r "
            "(book_id=%r)", decision.label, status, book_id,
        )
        summary["failed"] += 1
        return False

    summary["installed"] += 1
    note = _assign(
        book_id, agent=agent, customer=customer, project=project
    )
    if note:
        record["assignment"] = note
    return True


def _settled(
    item: Dict[str, Any],
    decision: OpenDecision,
    answer: str,
    *,
    released: bool,
    license: str = "",
    extra: str = "",
) -> Dict[str, Any]:
    """The entry that stays in ``needs_decision``, saying what really happened."""
    entry = {
        **item,
        "title": decision.title or item.get("title", ""),
        "asked": True,
        "answer": answer or "no answer",
        "released": released,
    }
    if decision.url and not entry.get("url"):
        entry["url"] = decision.url
    if decision.source and not entry.get("source"):
        entry["source"] = decision.source
    named = license or decision.license
    if named and not entry.get("license"):
        entry["license"] = named
    if extra:
        entry["detail"] = extra
    return entry


def _append_install(report: Dict[str, Any], record: Dict[str, Any]) -> None:
    """Record an install in ``round3_installed`` (created when the scout left none)."""
    round3 = report.get("round3_installed")
    if not isinstance(round3, dict):
        round3 = {}
        report["round3_installed"] = round3
    chunked = round3.get("chunked")
    if not isinstance(chunked, list):
        chunked = []
        round3["chunked"] = chunked
    chunked.append(record)


__all__ = [
    "APPROVAL_TOOL",
    "DEFAULT_VAULT_HINT",
    "OpenDecision",
    "corpus_from_report",
    "question_for",
    "settle_open_decisions",
    "view_of",
]
