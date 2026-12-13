#!/usr/bin/env python3
"""Flow module for knowledge discovery — the handoff step.

Discovery is ONE step (``knowledge_scout``): it searches the corpus, researches
the web and installs + assigns what is missing, in one pass, and returns one
report. This module turns the findings that node wrote
(``state["knowledge_discovery_findings"]``) into the closing message of a
discovery *workflow*.

It used to merge three stages that no longer exist (``existing_corpus`` /
``new_titles`` / ``curate``) out of a **list** — while the node writes a **dict**
under that key. So it iterated the dict's keys, matched no step, and emitted an
empty "handoff" that read like a successful merge of nothing. It also dropped
``needs_decision`` entirely, which is the one field a human has to act on.

What it must report, in this order:

1. a decision that is still open (the operator has to act on it),
2. what was installed and assigned,
3. what the corpus already had,
4. what the run failed to do, with the reason.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from langchain_core.messages import AIMessage
from langgraph.types import Command

logger = logging.getLogger(__name__)


def _as_findings(value: Any) -> List[Dict[str, Any]]:
    """The findings as a list of dicts, whatever shape the state holds.

    A dict is what the discovery node writes; a list is tolerated because the
    older three-stage flow wrote one. Anything else is reported, not ignored.
    """
    if isinstance(value, dict):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    if value:
        logger.warning(
            "[KNOWLEDGE_DISCOVERY] handoff: findings are %s, not a dict or list — "
            "nothing to merge",
            type(value).__name__,
        )
    return []


def _decision_lines(decisions: Any) -> List[str]:
    lines: List[str] = []
    for entry in decisions or []:
        if not isinstance(entry, dict):
            lines.append(f"  - {entry}")
            continue
        label = entry.get("title") or entry.get("url") or "?"
        question = entry.get("question") or ""
        answer = entry.get("answer") or ""
        asked = entry.get("asked")
        parts = [f"  - {label}"]
        if question:
            parts.append(f": {question}")
        if answer:
            parts.append(f" — answer: {answer}")
        elif asked:
            parts.append(" — asked, no answer")
        detail = entry.get("detail") or ""
        if detail:
            parts.append(f" ({detail})")
        lines.append("".join(parts))
    return lines


async def knowledge_discovery_handoff(state: Dict[str, Any]) -> Command:
    """Close a knowledge-discovery workflow with one honest message.

    Knowledge discovery is one step which does the corpus round, the web round
    and the install round in one pass; this handoff reports what that step
    produced. It never installs anything itself.
    """
    findings_list = _as_findings(state.get("knowledge_discovery_findings"))

    existing: List[Any] = []
    chunked: List[Any] = []
    assignments: List[Any] = []
    decisions: List[Any] = []
    errors: List[str] = []
    answer = ""
    gap = ""

    for findings in findings_list:
        if findings.get("needs_decision"):
            decisions.extend(findings["needs_decision"])
        if findings.get("error"):
            errors.append(str(findings["error"]))
        if findings.get("answer_for_worker"):
            answer = str(findings["answer_for_worker"])
        if findings.get("gap"):
            gap = str(findings["gap"])

        report = findings.get("report")
        if isinstance(report, dict) and report:
            round1 = report.get("round1_existing") or {}
            round3 = report.get("round3_installed") or {}
            existing.extend(
                item for item in (round1.get("found") or []) if isinstance(item, dict)
            )
            chunked.extend(
                item for item in (round3.get("chunked") or []) if isinstance(item, dict)
            )
            assignments.extend(
                item for item in (round3.get("assigned") or []) if isinstance(item, dict)
            )
            # The report's own list is the authority: the duplicated top-level
            # key is derived from it and may be absent in an older payload.
            if not findings.get("needs_decision"):
                decisions.extend(
                    item
                    for item in ((report.get("round2_web") or {}).get("needs_decision") or [])
                    if isinstance(item, dict)
                )
        elif findings.get("recommendations"):
            # No full report: fall back to the derived keys, and say so.
            logger.warning(
                "[KNOWLEDGE_DISCOVERY] handoff: findings carry no `report` — "
                "reporting the derived keys only"
            )
        if findings.get("chunking_jobs"):
            chunked.extend(findings["chunking_jobs"])

    message_parts = ["📚 **Knowledge Discovery Handoff**\n"]

    if decisions:
        message_parts.append(
            f"\n**⚠️ {len(decisions)} decision(s) need a human:**"
        )
        message_parts.extend(_decision_lines(decisions))

    if chunked:
        indexed = [c for c in chunked if str(c.get("status")) == "indexed"]
        refused = [c for c in chunked if str(c.get("status")) == "refused"]
        message_parts.append(f"\n**Installed:** {len(indexed)} document(s)")
        for entry in indexed[:5]:
            licence = entry.get("license") or "licence n/a"
            authority = str(entry.get("license_authority") or "")
            if authority == "human-approval":
                # Say who accepted the licence: this document was not on the
                # allowlist, a human released it.
                licence += ", approved by a human"
            message_parts.append(
                f"  - {entry.get('title') or entry.get('book_id') or '?'} ({licence})"
            )
        if refused:
            message_parts.append(f"**Refused by the licence gate:** {len(refused)}")

    if assignments:
        message_parts.append(f"\n**Titles assigned:** {len(assignments)}")

    if existing:
        message_parts.append(f"\n**Already in the corpus:** {len(existing)}")
        for entry in existing[:5]:
            message_parts.append(
                f"  - {entry.get('title', 'Unknown')} ({entry.get('kb_ref', '')})"
            )

    if gap:
        message_parts.append(f"\n**Corpus gap:** {gap}")

    if answer:
        message_parts.append(f"\n{answer}")

    if errors:
        message_parts.append("\n**Discovery did not complete:**")
        for error in errors:
            message_parts.append(f"  - {error}")

    if not (decisions or chunked or assignments or existing or errors or answer):
        message_parts.append(
            "No findings were recorded for this run. That is a bug in the "
            "discovery step, not an empty result — check its log."
        )

    handoff_message = "\n".join(message_parts)

    return Command(
        goto="__end__",
        update={
            "messages": state.get("messages", []) + [AIMessage(content=handoff_message)],
            # Keep the findings as they are: rewriting them into a merged blob
            # lost the licence and error detail the worker and the operator need.
            "knowledge_discovery_findings": state.get(
                "knowledge_discovery_findings", []
            ),
        },
    )


__all__ = ["knowledge_discovery_handoff"]
