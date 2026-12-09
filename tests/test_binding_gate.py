#!/usr/bin/env python3
"""The assignment gate: an agent only ever receives its own books.

The bug this pins (observed live): a brand-style-guide task on
``designer_agent`` was injected a chapter of
``agent-handbook-life-science-research`` — a title that is bound to
``researcher_agent`` only. Retrieval had never consulted the binding: ``search``
asked Qdrant for the whole corpus and the relevance gate ranked by score alone,
so a task's wording decided which book arrived.

Two properties are pinned here:

1. **The binding narrows the query.** The injected passages come from the
   agent's titles, and the search itself is filtered (not post-filtered).
2. **A missing binding injects nothing and says so.** No silent fallback to the
   whole corpus, no "0 items" that reads like "nothing relevant exists".
"""

import json

import pytest

from langgraph_crew_knowledge_base import assignments
from langgraph_crew_knowledge_base import binding as B
from langgraph_crew_knowledge_base import runner

#: The real resolver, captured before any fixture patches it: the resolution
#: tests below are about ``B.for_agent`` itself, the gate tests about the paths
#: that call it.
REAL_FOR_AGENT = B.for_agent


def _unbound(agent_id, **kwargs):
    """No binding for anyone — the state every test here starts from."""
    return B.Binding(agent_id=str(agent_id or ""), reason="no knowledge binding")


def _boom(*args, **kwargs):
    raise RuntimeError("sqlite is gone")


def _hit(i: int = 1) -> dict:
    return {
        "kb_ref": f"knowledge_base:design/book/ch{i}",
        "title": "Book",
        "authors": ["Doe, Jane"],
        "year": 2020,
        "section_path": f"ch{i}",
        "tier": "standard",
        "book_id": "book",
        "corpus": "design",
        "text": f"Passage {i}. " * 20,
        "score": 0.9,
    }


@pytest.fixture(autouse=True)
def _no_fake_binding(monkeypatch):
    """Undo the conftest's permissive binding: this file tests the gate itself."""
    monkeypatch.setattr(B, "for_agent", _unbound)
    yield


@pytest.fixture
def search_spy(monkeypatch):
    """Record what retrieval was asked for (and whether it was asked at all)."""
    calls = []

    def _search(query, limit, settings, book_ids=None):
        calls.append({"query": query, "book_ids": book_ids})
        return []

    monkeypatch.setattr(runner, "_search", _search)
    return calls


@pytest.fixture
def bound_per_agent(monkeypatch):
    """Every agent is bound to exactly one book named after it."""

    def _for_agent(agent_id, **kwargs):
        return B.Binding(
            agent_id=str(agent_id),
            books=(f"book-for-{agent_id}",),
            source="store",
        )

    monkeypatch.setattr(B, "for_agent", _for_agent)
    return _for_agent


class TestResolution:
    def test_manifest_titles_and_store_titles_are_merged(self, monkeypatch):
        monkeypatch.setattr(B, "_manifest_titles", lambda a: (["from-manifest"], True, ""))
        monkeypatch.setattr(
            assignments, "books_for_agent", lambda a, **kw: ["from-store"], raising=False
        )
        bound = REAL_FOR_AGENT("designer_agent")
        assert list(bound.books) == ["from-manifest", "from-store"]
        assert bound.source == "manifest+store"

    def test_manifest_switch_off_wins(self, monkeypatch):
        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], False, ""))
        bound = REAL_FOR_AGENT("designer_agent")
        assert bound.books == ()
        assert "disabled by manifest" in bound.reason

    def test_unreadable_store_is_an_error_not_an_empty_set(self, monkeypatch):
        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(
            assignments, "books_for_agent", _boom, raising=False
        )
        with pytest.raises(B.BindingUnavailable):
            REAL_FOR_AGENT("designer_agent")

    def test_agent_identity_prefers_the_task_role(self):
        assert (
            B.agent_for(task={"role": "designer_agent"}, state={"active_agent": "x"})
            == "designer_agent"
        )
        assert B.agent_for(state={"active_agent": "designer_agent"}) == "designer_agent"


class TestRunScope:
    """The scope is part of the question, not scenery.

    ``for_run`` resolved the agent but dropped customer/project, so the ladder
    (deployment ∪ customer ∪ project) collapsed to deployment only: every
    project- and client-scoped grant existed in the store and reached no run. A
    PHP migration task therefore had nothing but the deployment-wide OWASP
    LangGraph guide to draw on.
    """

    @pytest.fixture(autouse=True)
    def _real_resolver(self, monkeypatch):
        """Undo the suite-wide fake binding: these tests are about ``for_run``."""
        monkeypatch.setattr(B, "for_agent", REAL_FOR_AGENT)

    def test_a_project_grant_reaches_the_run(self, monkeypatch):
        seen = {}

        def _books(agent_id, **kwargs):
            seen.update(kwargs)
            return ["from-store"]

        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(assignments, "books_for_agent", _books, raising=False)
        bound = B.for_run(
            state={
                "customer_id": "kalk-ex",
                "project_id": "adminsoft",
                "active_agent": "developer_agent",
            }
        )
        assert seen == {"customer": "kalk-ex", "project": "adminsoft"}
        assert list(bound.books) == ["from-store"]

    def test_the_older_spelling_is_accepted_too(self, monkeypatch):
        seen = {}

        def _books(agent_id, **kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(assignments, "books_for_agent", _books, raising=False)
        B.for_run(task={"customer": "c1", "project": "p1", "role": "x"})
        assert seen == {"customer": "c1", "project": "p1"}

    def test_the_run_context_wins_over_a_task_dict(self, monkeypatch):
        """A plan entry is data; it must not point the binding at another project."""
        seen = {}

        def _books(agent_id, **kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(assignments, "books_for_agent", _books, raising=False)
        monkeypatch.setattr(
            assignments,
            "current_scope",
            lambda: {"customer": "ctx-c", "project": "ctx-p"},
            raising=False,
        )
        B.for_run(task={"customer": "other", "project": "other", "role": "x"})
        assert seen == {"customer": "ctx-c", "project": "ctx-p"}

    def test_the_context_fills_a_gap(self, monkeypatch):
        seen = {}

        def _books(agent_id, **kwargs):
            seen.update(kwargs)
            return []

        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(assignments, "books_for_agent", _books, raising=False)
        monkeypatch.setattr(
            assignments,
            "current_scope",
            lambda: {"customer": "ctx-c", "project": "ctx-p"},
            raising=False,
        )
        B.for_run(state={"active_agent": "x"})
        assert seen == {"customer": "ctx-c", "project": "ctx-p"}

    def test_an_unreadable_context_does_not_break_the_binding(self, monkeypatch):
        seen = {}

        def _books(agent_id, **kwargs):
            seen.update(kwargs)
            return ["b"]

        def _boom():
            raise RuntimeError("no context")

        monkeypatch.setattr(B, "_manifest_titles", lambda a: ([], True, ""))
        monkeypatch.setattr(assignments, "books_for_agent", _books, raising=False)
        monkeypatch.setattr(assignments, "current_scope", _boom, raising=False)
        bound = B.for_run(state={"active_agent": "x"})
        assert seen == {"customer": "", "project": ""}
        assert list(bound.books) == ["b"]



class TestNoBindingNoInjection:
    def test_cold_block_is_empty_and_search_is_never_called(
        self, search_spy, caplog
    ):
        caplog.set_level("WARNING")
        block = runner.build_task_block(
            {"id": "t1", "description": "design a landing page"},
            {"active_agent": "designer_agent"},
        )
        assert block == ""
        assert search_spy == [], "the whole corpus must not be searched as a fallback"
        assert any(
            "designer_agent" in record.getMessage()
            for record in caplog.records
        )

    def test_mid_run_block_is_empty(self, search_spy):
        block = runner.build_mid_run_block(
            "colour palette", state={"active_agent": "designer_agent"}
        )
        assert block == ""
        assert search_spy == []

    def test_the_skip_is_reported_with_its_reason(self):
        from app.core import injection_report

        injection_report.reset()
        runner.build_task_block(
            {"id": "t1", "description": "x"}, {"active_agent": "designer_agent"}
        )
        entries = [e for e in injection_report.entries() if e.kind == "knowledge"]
        assert entries, "a skipped injection must appear in the report"
        assert "nothing injected" in entries[0].ordering_note
        assert "designer_agent" in entries[0].ordering_note
        injection_report.reset()

    def test_unreadable_bindings_do_not_open_the_corpus(self, monkeypatch, search_spy):
        def _raise(agent_id, **kwargs):
            raise B.BindingUnavailable("assignment store unreadable")

        monkeypatch.setattr(B, "for_agent", _raise)
        block = runner.build_task_block(
            {"id": "t1", "description": "x"}, {"active_agent": "designer_agent"}
        )
        assert block == ""
        assert search_spy == []


class TestBindingNarrowsTheSearch:
    def test_cold_search_is_filtered_to_the_binding(
        self, bound_per_agent, search_spy
    ):
        runner.build_task_block(
            {"id": "t1", "description": "grid and typography"},
            {"active_agent": "designer_agent"},
        )
        assert search_spy, "the bound agent must still get its corpus"
        assert list(search_spy[0]["book_ids"]) == ["book-for-designer_agent"]

    def test_mid_run_search_is_filtered_to_the_binding(
        self, bound_per_agent, search_spy
    ):
        runner.build_mid_run_block("grid", state={"active_agent": "designer_agent"})
        assert list(search_spy[0]["book_ids"]) == ["book-for-designer_agent"]

    def test_a_task_role_beats_the_run_agent(self, bound_per_agent, search_spy):
        """The plan's role is who runs the task; state may still be the previous one."""
        runner.build_task_block(
            {"id": "t1", "description": "grid", "role": "researcher_agent"},
            {"active_agent": "designer_agent"},
        )
        assert list(search_spy[0]["book_ids"]) == ["book-for-researcher_agent"]

    def test_the_filter_reaches_the_tool_layer(self, monkeypatch):
        """``_search`` must pass ``book_ids`` on, not drop it."""
        seen = {}

        def _fake_tool(**kwargs):
            seen.update(kwargs)
            return json.dumps({"results": [_hit(1)]})

        monkeypatch.setattr(
            "langgraph_crew_knowledge_base.tools.knowledge_base___search", _fake_tool
        )
        runner._search("grid", 3, runner.load_settings(), book_ids=["a-book"])
        assert seen["book_ids"] == ["a-book"]


class TestFusionPassRaises:
    @pytest.fixture(autouse=True)
    def _memory_plugin_on_path(self):
        """The memory plugin ships in this repo but is not pip-installed here."""
        import sys
        from pathlib import Path

        plugin = Path(__file__).resolve().parents[2] / "memory"
        if str(plugin) not in sys.path:
            sys.path.insert(0, str(plugin))
        yield

    def test_collector_refuses_an_unbound_agent(self):
        """The fusion pass must report the skip, not inject another agent's book."""
        fi = pytest.importorskip("langgraph_crew_memory.fused_injection")

        with pytest.raises(RuntimeError) as exc:
            fi._collect_knowledge("brand style guide", "designer_agent", 3)
        assert "designer_agent" in str(exc.value)
        assert "no knowledge binding" in str(exc.value)

    def test_collector_refuses_a_run_without_an_agent(self):
        fi = pytest.importorskip("langgraph_crew_memory.fused_injection")

        with pytest.raises(RuntimeError) as exc:
            fi._collect_knowledge("anything", "", 3)
        assert "no agent identity" in str(exc.value)
