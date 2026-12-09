#!/usr/bin/env python3
"""Which corpus titles one agent may read — the gate every injection path asks.

An *assignment* ("this agent always has these titles in scope") has existed
since the knowledge base was built, and retrieval never consulted it: ``search``
asked Qdrant for the whole corpus and the relevance gate ranked by score alone,
so a task's wording — not the agent's binding — decided which book arrived.
Observed in a live run: a brand-style-guide task on ``designer_agent`` received
chapter 9 of ``agent-handbook-life-science-research``, a title bound to
``researcher_agent`` only. Nothing lied; the binding was simply not part of the
read path.

This module is the single answer to "which books may this run read", built from
the two sources the ladder already merges (:mod:`langgraph_crew_knowledge_base.
ladder`):

``manifest``  ``x-penta.knowledge_base.titles`` of the agent's manifest, at
              whichever spec level the ladder resolved it (core → custom →
              plugin → client → project).
``store``     the ``assignment`` table, resolved through the ladder
              (deployment ∪ this customer ∪ this project — narrow never leaks
              wide).

A run with **no** binding gets **no** corpus material. That is the strict
reading of the contract in ``docs/memory-architecture.md`` ("what an agent may
read is bound per agent"), and it is deliberately loud: every caller that skips
injection because of a missing binding reports it (a warning here, a
``SourceResult`` error in the memory-fusion pass), so an agent that lost its
corpus looks different from an agent whose corpus had nothing relevant.

Nothing here writes. Writing lives in :mod:`assignments` (store) and the
manifest writer (files).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class BindingUnavailable(RuntimeError):
    """The bindings of an agent could not be read.

    Distinct from "this agent has no binding" (an empty :class:`Binding`): a
    read failure means the gate cannot decide, and a gate that cannot decide
    must not silently fall back to the whole corpus.
    """


@dataclass(frozen=True)
class Binding:
    """What one agent may read, plus why the set is empty when it is."""

    agent_id: str
    books: Tuple[str, ...] = ()
    #: ``manifest`` · ``store`` · ``manifest+store`` · ``""`` (nothing granted)
    source: str = ""
    #: Why there is nothing to read (``""`` when there is).
    reason: str = ""
    #: Manifest titles and ladder store titles, before de-duplication of origin.
    manifest_titles: Tuple[str, ...] = ()
    store_titles: Tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.books

    def describe(self) -> str:
        """One line for a log or an injection report."""
        if not self.agent_id:
            return self.reason or "no agent identity for this run"
        if self.reason:
            return f"{self.agent_id}: {self.reason}"
        return (
            f"{self.agent_id}: {len(self.books)} bound title(s) "
            f"({self.source})"
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "books": list(self.books),
            "source": self.source,
            "reason": self.reason,
        }


def agent_for(
    task: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
) -> str:
    """The agent this task/run belongs to (``""`` when it cannot be told).

    Same resolution order the executor uses to pick a worker
    (``_resolve_assigned_agent``): the task's role wins, because a plan entry is
    the precise statement of who runs it; the run's active agent is the
    fallback for a task without a role.
    """
    task = task if isinstance(task, dict) else {}
    state = state if isinstance(state, dict) else {}

    for candidate in (
        task.get("role"),
        task.get("assigned_to"),
        task.get("agent"),
        state.get("active_agent"),
        state.get("current_agent"),
    ):
        text = str(candidate or "").strip()
        if text:
            return text

    # Last resort: the memory layer already answers "who is running" and is
    # what the fusion pass uses, so both paths name the same agent.
    try:
        from langgraph_crew_memory.runtime_integration import _agent_for

        return str(_agent_for(state) or "").strip()
    except Exception as exc:  # noqa: BLE001 - identity is contextual
        logger.debug("[KNOWLEDGE_BASE] agent identity unavailable: %s", exc)
        return ""


def _manifest_titles(agent_id: str) -> Tuple[List[str], bool, str]:
    """``x-penta.knowledge_base.titles`` of one agent's manifest.

    Returns ``(titles, enabled, error)``. ``enabled`` is the manifest's own
    switch: ``enabled: false`` means "this agent gets no corpus at all", which
    is a decision, not a missing binding.
    """
    try:
        from app.core.spec.loader import load_agent_manifest
    except Exception as exc:  # noqa: BLE001 - the spec layer is optional
        return [], True, f"spec loader unavailable: {type(exc).__name__}: {exc}"

    # Manifests are named without the "_agent" suffix by convention; try both
    # spellings so either works (identical to node.py's lookup).
    names = [agent_id]
    if agent_id.endswith("_agent"):
        names.append(agent_id[: -len("_agent")])
    else:
        names.append(f"{agent_id}_agent")

    try:
        for name in names:
            manifest = load_agent_manifest(name)
            if manifest is None:
                continue
            config = getattr(getattr(manifest, "x_penta", None), "knowledge_base", None)
            if config is None:
                return [], True, ""
            return (
                [str(t) for t in (getattr(config, "titles", None) or []) if str(t).strip()],
                bool(getattr(config, "enabled", True)),
                "",
            )
    except Exception as exc:  # noqa: BLE001
        return [], True, f"manifest unreadable: {type(exc).__name__}: {exc}"
    return [], True, ""


def for_agent(
    agent_id: str,
    *,
    customer: str = "",
    project: str = "",
) -> Binding:
    """Resolve one agent's readable titles (manifest ∪ ladder store titles).

    Raises :class:`BindingUnavailable` when a source could not be read — the
    caller must then skip injection and say why, never search the whole corpus.
    """
    agent_id = str(agent_id or "").strip()
    if not agent_id:
        return Binding(agent_id="", reason="no agent identity for this run")

    manifest_titles, enabled, manifest_error = _manifest_titles(agent_id)
    if manifest_error:
        raise BindingUnavailable(f"{agent_id}: {manifest_error}")
    if not enabled:
        return Binding(agent_id=agent_id, reason="disabled by manifest (enabled: false)")

    try:
        from langgraph_crew_knowledge_base.assignments import books_for_agent

        store_titles = [
            str(t)
            for t in books_for_agent(agent_id, customer=customer, project=project)
            if str(t).strip()
        ]
    except Exception as exc:  # noqa: BLE001 - a gate that cannot read must not open
        raise BindingUnavailable(
            f"{agent_id}: assignment store unreadable: {type(exc).__name__}: {exc}"
        ) from exc

    books: List[str] = []
    for title in list(manifest_titles) + list(store_titles):
        if title not in books:
            books.append(title)

    if manifest_titles and store_titles:
        source = "manifest+store"
    elif manifest_titles:
        source = "manifest"
    elif store_titles:
        source = "store"
    else:
        source = ""

    reason = "" if books else "no knowledge binding (no manifest titles, no grant)"
    return Binding(
        agent_id=agent_id,
        books=tuple(books),
        source=source,
        reason=reason,
        manifest_titles=tuple(manifest_titles),
        store_titles=tuple(store_titles),
    )


def for_run(
    *,
    task: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Binding:
    """Resolve the binding of the agent this task/run belongs to.

    The scope is part of the question, not scenery: a grant is resolved through
    the ladder (deployment ∪ this customer ∪ this project), so a resolution that
    drops customer/project makes every project- and client-scoped grant
    invisible to retrieval. That is exactly what happened: the grants existed in
    the store and reached no run, so the only corpus material a PHP migration
    task on ``developer_agent`` could get was the **deployment-wide** OWASP
    LangGraph guide, which the gate then had to inject because its binding
    offered nothing else.
    """
    return for_agent_in_run(agent_for(task=task, state=state), task=task, state=state)


def for_agent_in_run(
    agent_id: str,
    *,
    task: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Binding:
    """One agent's binding **in the scope of this run** (same answer as ``for_run``).

    Every caller that reports what a run may read has to ask the same question
    the injection paths ask, including the scope; otherwise the report omits the
    titles the run actually received.
    """
    customer, project = _scope_of(task, state)
    return for_agent(str(agent_id or ""), customer=customer, project=project)


def _scope_of(
    task: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """``(customer, project)`` of the run: the run's own scope first.

    The contextvar is authoritative — it is what the runtime set when the
    namespace was chosen, and it is what the manager CLI resolves against. A
    task or state value only fills a gap, because a plan entry is data the
    planner produced and must not be able to point the binding at another
    project's grants.

    Both spellings are accepted because the graph carries ``customer_id`` while
    older call sites pass ``customer``.
    """
    task = task if isinstance(task, dict) else {}
    state = state if isinstance(state, dict) else {}

    def _first(*values: Any) -> str:
        for value in values:
            text = str(value or "").strip()
            if text:
                return text
        return ""

    try:
        from langgraph_crew_knowledge_base.assignments import current_scope

        live = current_scope()
    except Exception as exc:  # noqa: BLE001 - scope is contextual, never fatal
        logger.debug("[KNOWLEDGE_BASE] run scope unreadable: %s", exc)
        live = {}

    customer = _first(
        live.get("customer"),
        state.get("customer_id"),
        state.get("customer"),
        task.get("customer_id"),
        task.get("customer"),
    )
    project = _first(
        live.get("project"),
        state.get("project_id"),
        state.get("project"),
        task.get("project_id"),
        task.get("project"),
    )
    return customer, project



__all__ = [
    "Binding",
    "BindingUnavailable",
    "agent_for",
    "for_agent",
    "for_agent_in_run",
    "for_run",
]
