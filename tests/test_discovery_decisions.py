#!/usr/bin/env python3
"""An open licence decision must be VISIBLE, and it belongs to the operator.

Before this, a discovery run with four unresolved licences printed

    📚 [KNOWLEDGE DISCOVERY] 1 corpus title(s) · 0 web candidate(s) · …

and the closing summary said "Neither the corpus nor the web research produced
a usable source" — because both counters read `round2_web.candidates`, which is
empty for a candidate waiting on a decision. The four decisions were real work
the operator had to do; the run reported an empty round.

Two places must say it, and neither may claim more than happened:

1. the console line (`⚠️ N decision(s) awaiting a human`), and
2. the summary `AIMessage` ("N licence decision(s) are still open").

``flow.knowledge_discovery_handoff`` — the registered handoff provider — had the
same defect from the other side: it merged three stage names that no longer
exist, out of a **list** while the node writes a **dict**, so it emitted an empty
"handoff" that read like a successful merge of nothing. It now reports the
decisions first, then what was installed/assigned, and says so when it has no
findings at all instead of pretending.
"""

import asyncio
import re

import pytest

pytest.importorskip("langgraph_crew_knowledge_base")


def _plain(text: str) -> str:
    """Strip ANSI: Rich styles every token, so a raw substring check fails."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


DECISION = {
    "title": "Paywalled Paper",
    "url": "https://example.org/paper",
    "question": "licence unclear — may I use it?",
    "answer": "nein",
}


def _report(decisions=(), found=(), candidates=(), decisions_meta=None):
    report = {
        "step": "knowledge_discovery",
        "task": "recherchier eüber klimwandel",
        "round1_existing": {
            "queries": ["climate"],
            "found": list(found),
            "gap": "no climate title",
        },
        "round2_web": {
            "queries": ["ipcc"],
            "candidates": list(candidates),
            "needs_decision": list(decisions),
        },
        "round3_installed": {"chunked": [], "assigned": [], "skipped": []},
        "answer_for_worker": "Use the assigned titles.",
    }
    if decisions_meta is not None:
        report["_meta"] = {"decisions": decisions_meta}
    return report


def _state():
    return {
        "messages": [],
        "task_queue": [
            {
                "id": "task_1",
                "description": "recherchier eüber klimwandel",
                "role": "project_manager_agent",
                "requires_knowledge_discovery": True,
                "status": "ready",
            }
        ],
        "current_plan": [],
        "knowledge_discovery_enabled": True,
        "knowledge_discovery_completed_for_tasks": [],
    }


@pytest.fixture
def node():
    from langgraph_crew_knowledge_base.node import KnowledgeDiscoveryNode

    return KnowledgeDiscoveryNode(verbose=False)


@pytest.fixture
def stub_scout(monkeypatch):
    def _install(**kwargs):
        import langgraph_crew_knowledge_base.discovery as discovery

        report = _report(**kwargs)

        async def fake_run(task, state, *, agent=None, timeout_s=None):
            return report

        monkeypatch.setattr(discovery, "run_discovery", fake_run)

    return _install


class TestOperatorSeesTheDecision:
    def test_console_line_counts_open_decisions(self, node, stub_scout, capsys):
        """Zero candidates must not hide four decisions."""
        stub_scout(
            decisions=[DECISION, {**DECISION, "title": "Paper B"},
                       {**DECISION, "title": "Paper C"},
                       {**DECISION, "title": "Paper D"}]
        )

        asyncio.run(node.execute(_state()))
        out = _plain(capsys.readouterr().out)

        assert "0 web candidate(s)" in out, "the candidate count is still honest"
        assert "4 decision(s) awaiting a human" in out

    def test_summary_states_the_decisions_are_open(self, node, stub_scout):
        stub_scout(decisions=[DECISION])

        command = asyncio.run(node.execute(_state()))
        summary = command.update["messages"][-1].content

        assert "1 licence decision(s) are still open" in summary
        # It must NOT claim the books simply do not cover the topic.
        assert "do not cover it" not in summary

    def test_a_clean_run_says_nothing_about_decisions(self, node, stub_scout, capsys):
        stub_scout(found=[{"book_id": "b1", "kb_ref": "kb:1", "title": "B1"}])

        command = asyncio.run(node.execute(_state()))
        out = _plain(capsys.readouterr().out)
        summary = command.update["messages"][-1].content

        assert "decision(s)" not in out
        assert "decision(s)" not in summary

    def test_an_install_on_the_operator_word_is_not_reported_as_nothing(
        self, node, stub_scout, capsys
    ):
        """The run asked, the human said yes, a document entered the corpus.

        Printing "0 web candidate(s) · 0 assignment(s)" and nothing else would
        describe the opposite of what happened.
        """
        stub_scout(decisions_meta={"asked": 1, "installed": 1})

        command = asyncio.run(node.execute(_state()))
        out = _plain(capsys.readouterr().out)
        summary = command.update["messages"][-1].content

        assert "1 installed on operator approval" in out
        assert "The operator approved 1 document(s)" in summary
        # Nothing is still open, so the open-decision line must not appear.
        assert "awaiting a human" not in out

    def test_the_candidates_the_run_installed_are_reported(
        self, node, stub_scout, capsys
    ):
        """Twelve candidates and an empty corpus was the handoff defect.

        The run now downloads and chunks the allowlisted ones between the runs;
        a console line that says "0 assignment(s)" and nothing else would hide
        exactly that.
        """
        stub_scout(decisions_meta={"candidates": 3, "auto_installed": 2})

        command = asyncio.run(node.execute(_state()))
        out = _plain(capsys.readouterr().out)
        summary = command.update["messages"][-1].content

        assert "2 installed from the web before the" in out
        assert "2 document(s) the scout found were downloaded" in summary

    def test_a_candidate_the_scout_rejected_is_counted(self, node, stub_scout, capsys):
        """A rejected candidate is a decision, not a gap.

        The scout may only leave a candidate out with a reason code, so the run
        reports that count — otherwise "0 installed" reads like the web round
        found nothing, when in fact it found something and said no.
        """
        stub_scout(decisions_meta={"skipped_by_scout": 1})

        command = asyncio.run(node.execute(_state()))
        out = _plain(capsys.readouterr().out)
        summary = command.update["messages"][-1].content

        assert "1 rejected by the scout" in out
        assert "1 candidate(s) were rejected by the scout" in summary


class TestHandoff:
    """The registered `flow` provider must report, not merge nothing."""

    def _run(self, findings):
        from langgraph_crew_knowledge_base.flow import knowledge_discovery_handoff

        return asyncio.run(
            knowledge_discovery_handoff(
                {"messages": [], "knowledge_discovery_findings": findings}
            )
        )

    def test_decisions_come_first(self):
        from langgraph_crew_knowledge_base.discovery import report_as_findings

        command = self._run(report_as_findings(_report(decisions=[DECISION])))
        message = command.update["messages"][-1].content

        assert command.goto == "__end__"
        assert "1 decision(s) need a human" in message
        assert "Paywalled Paper" in message
        # The answer the human actually gave travels with it.
        assert "answer: nein" in message

    def test_a_real_dict_findings_payload_is_read(self):
        """The node writes a dict; the old code iterated it as a list of stages."""
        from langgraph_crew_knowledge_base.discovery import report_as_findings

        findings = report_as_findings(
            _report(
                found=[{"book_id": "b1", "kb_ref": "kb:1", "title": "In Corpus"}],
                candidates=[{"title": "Candidate A", "url": "https://a"}],
            )
        )
        command = self._run(findings)
        message = command.update["messages"][-1].content

        assert "Already in the corpus:** 1" in message
        # Findings survive untouched: a merged blob lost licence and error detail.
        assert command.update["knowledge_discovery_findings"] == findings

    def test_a_human_approved_install_is_named_as_one(self):
        from langgraph_crew_knowledge_base.flow import knowledge_discovery_handoff

        findings = {
            "step": "knowledge_discovery",
            "report": {
                "round3_installed": {
                    "chunked": [
                        {
                            "book_id": "paper",
                            "title": "A Paper",
                            "status": "indexed",
                            "license": "CC-BY-4.0",
                            "license_authority": "human-approval",
                        }
                    ],
                    "assigned": [],
                },
                "round2_web": {"needs_decision": []},
            },
        }
        command = asyncio.run(
            knowledge_discovery_handoff(
                {"messages": [], "knowledge_discovery_findings": findings}
            )
        )
        message = command.update["messages"][-1].content

        assert "A Paper" in message
        assert "approved by a human" in message, (
            "an install no allowlist accepted must say who accepted it"
        )

    def test_no_findings_is_reported_as_a_bug(self):
        command = self._run({})
        message = command.update["messages"][-1].content
        assert "bug in the discovery step" in message

    def test_a_failed_run_is_reported(self):
        from langgraph_crew_knowledge_base.discovery import _failed, report_as_findings

        command = self._run(report_as_findings(_failed({"task": "t"}, "no runtime")))
        message = command.update["messages"][-1].content
        assert "Discovery did not complete" in message
        assert "no runtime" in message


class TestTheWorkerIsToldWhatChanged:
    """The answer the worker receives must mention the material it now has.

    ``answer_for_worker`` is written by the scout before the run installs
    anything, so a run that downloaded three papers and chunked them into the
    corpus would hand over "the corpus is empty" — and the worker would go and
    search the web for what is already indexed.
    """

    def test_an_automatic_install_is_named_in_the_answer(self):
        from langgraph_crew_knowledge_base.discovery import _with_settled_note

        note = _with_settled_note(
            "nothing in the corpus.", {"round2_web": {"needs_decision": []}},
            {"auto_installed": 3},
        )

        assert "3 document(s) the scout found were downloaded" in note
        assert "search the corpus" in note
        # The scout's own finding survives: this is a note, not a replacement.
        assert note.startswith("nothing in the corpus.")

    def test_a_download_that_was_not_installed_is_not_called_installed(self):
        from langgraph_crew_knowledge_base.discovery import _with_settled_note

        note = _with_settled_note(
            "answer", {"round2_web": {"needs_decision": []}},
            {"auto_installed": 0, "not_fetchable": 2},
        )

        assert "downloaded" not in note, "a refused fetch is not material"
        assert note == "answer"

    def test_an_untouched_run_leaves_the_answer_alone(self):
        from langgraph_crew_knowledge_base.discovery import _with_settled_note

        assert _with_settled_note("answer", {}, {}) == "answer"


class TestTheCountersDescribeWhatHappened:
    """A refused download is not a download, an unanswered item is not a question.

    The real report behind this test printed

        0 corpus title(s) · 12 web candidate(s) · 0 assignment(s) · 5720 chunk(s)
        searched · ⬇️ 12 downloaded (not yet indexed) · ⚠️ 12 decision(s) awaiting a human

    and installed nothing. All twelve URLs had been refused by the egress
    allowlist (`doi.org`, `science.org`, `pnas.org`, …), so the "download" count
    described twelve refusals, and nobody had been asked anything — the run just
    kept `asked: false` items. Both counters now say what they measure.
    """

    REFUSED = {
        "title": "Liu 2024",
        "url": "https://doi.org/10.1126/sciadv.adj7867",
        "status": "refused",
        "reason": "host 'doi.org' is not on the fetch allowlist",
    }
    DOWNLOADED = {
        "title": "Kamsma 2024",
        "url": "https://arxiv.org/pdf/2309.11438",
        "status": "downloaded",
        "root_ref": "project-vault:Knowledge/_incoming/kamsma.pdf",
        "license": "cc-by",
    }

    def _report_with(self, statuses, decisions=0):
        report = _report(
            decisions=[
                {"title": f"Paper {i}", "url": "https://doi.org/10.1/x",
                 "asked": False, "reason": "licence not verified"}
                for i in range(decisions)
            ],
        )
        report["round2_web"]["candidates"] = [{"title": "c"} for _ in statuses]
        report["round3_installed"]["fetched"] = [
            {**self.DOWNLOADED, "status": status} for status in statuses
        ]
        report["_meta"] = {
            "decisions": {
                "candidates": len(statuses),
                "auto_installed": 0,
                "awaiting": 0,
                "blocked": decisions,
                "source": "policy (unattended)",
            }
        }
        return report

    def _render(self, node, monkeypatch, report):
        import langgraph_crew_knowledge_base.discovery as discovery

        async def fake_run(task, state, *, agent=None, timeout_s=None):
            return report

        monkeypatch.setattr(discovery, "run_discovery", fake_run)
        asyncio.run(node.execute(_state()))

    def test_twelve_refusals_are_not_twelve_downloads(
        self, node, monkeypatch, capsys
    ):
        self._render(
            node, monkeypatch,
            self._report_with(["refused"] * 12, decisions=12),
        )
        out = _plain(capsys.readouterr().out)

        assert "downloaded" not in out, "nothing was downloaded, so it must not say so"
        assert "12 not downloadable" in out
        # Nobody was asked: calling these "awaiting a human" was the second lie.
        assert "awaiting a human" not in out
        assert "12 not installed (licence not verified)" in out

    def test_a_real_download_is_counted_and_a_refusal_kept_apart(
        self, node, monkeypatch, capsys
    ):
        self._render(
            node, monkeypatch,
            self._report_with(["downloaded", "refused", "refused"], decisions=2),
        )
        out = _plain(capsys.readouterr().out)

        assert "⬇️ 1 downloaded (not yet indexed)" in out
        assert "2 not downloadable" in out

    def test_an_old_report_without_counts_still_classifies_the_items(
        self, node, monkeypatch, capsys
    ):
        """A report written before the split carries no counts — derive them."""
        report = _report(
            decisions=[
                {"title": "A", "asked": True, "answer": "nein"},
                {"title": "B", "asked": False},
            ],
        )
        report["round2_web"]["candidates"] = [{"title": "c"}, {"title": "c"}]
        self._render(node, monkeypatch, report)
        out = _plain(capsys.readouterr().out)

        assert "1 decision(s) awaiting a human" in out
        assert "1 not installed (licence not verified)" in out
