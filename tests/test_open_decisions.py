#!/usr/bin/env python3
"""An open licence decision is put to the HUMAN — not left in the report.

``needs_decision`` used to be rendered into the **worker's** prompt. The worker
cannot decide a licence and is told not to install, so a run with four open
decisions did the work of finding them and then handed them to the one agent
that can do nothing with them. The operator — the only one who can decide —
read a summary line and nothing else.

The escalation here is not a new mechanism: it is the install routine that
``policies/mcp-install.yaml`` established and ``policies/knowledge-install.yaml``
mirrors, run from Python instead of from the scout's turns:

    record_pending → ask_human → (human "ja") → is_approved → token → install

Every test below asserts on the *consequence* (an install token was issued, the
document left ``needs_decision``, the answer was recorded), because a question
that changes nothing is exactly the old behaviour with extra steps.
"""

import asyncio
import json

import pytest

pytest.importorskip("langgraph_crew_knowledge_base")

from langgraph_crew_knowledge_base import decisions  # noqa: E402


@pytest.fixture(autouse=True)
def _clean():
    """A fresh approvals store and a non-synthetic answer per test."""
    from app.core.policies import approvals
    import tools.ask_human_tool as aht

    approvals.reset()
    aht.reset_auto_answer_flag()
    yield
    approvals.reset()
    aht.reset_auto_answer_flag()


def _report(*decisions_, candidates=()):
    return {
        "step": "knowledge_discovery",
        "task": "recherchiere über Klimawandel",
        "round1_existing": {"queries": ["climate"], "found": [], "gap": "none"},
        "round2_web": {
            "queries": ["ipcc"],
            "candidates": list(candidates),
            "needs_decision": list(decisions_),
        },
        "round3_installed": {"chunked": [], "assigned": [], "skipped": []},
        "answer_for_worker": "the corpus has no climate title",
    }


def _url_only() -> dict:
    return {
        "title": "Paywalled Paper",
        "url": "https://example.org/paper.pdf",
        "question": "licence unclear — may I use it?",
        "reason": "fills the gap",
    }


def _asker(answers, *, convert=True, seen=None):
    """A stand-in for ``ask_human``: same conversion, scripted answers."""
    from app.core.policies import approvals

    queue = list(answers)

    async def ask(question, context):
        if seen is not None:
            seen.append((question, context))
        answer = queue.pop(0) if queue else "no answer"
        if convert:
            # This is what ``tools.ask_human_tool`` does after the human replies.
            approvals.maybe_approve_from_answer(answer)
        return answer

    return ask


def _settle(report, ask, **kwargs):
    # These tests are about the QUESTION, which is now opt-in (`ask_human`): an
    # unattended discovery run records instead of asking. The machinery must keep
    # working for a caller that does have a human at the prompt.
    kwargs.setdefault("ask_human", True)
    return asyncio.run(decisions.settle_open_decisions(report, ask=ask, **kwargs))


# ---------------------------------------------------------------------------
# The question reaches the human
# ---------------------------------------------------------------------------

class TestTheHumanIsAsked:

    def test_an_unasked_decision_is_put_to_the_human(self, tmp_path):
        seen = []
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        # A file in the vault plus the URL it came from: the question names both.
        report = _report({**_url_only(), "source": str(document)})

        summary = _settle(report, _asker(["nein"], seen=seen))

        assert summary["asked"] == 1
        assert len(seen) == 1, "the human must actually be asked"
        question, context = seen[0]
        assert "Paywalled Paper" in question
        assert "https://example.org/paper.pdf" in question
        assert str(document) in question
        assert "nein" in question, "the human is told how to say no"
        assert context["type"] == "knowledge_licence_decision"

    def test_a_decision_the_scout_already_asked_is_not_asked_again(self):
        seen = []
        item = {**_url_only(), "asked": True, "answer": "nein"}
        report = _report(item)

        summary = _settle(report, _asker(["ja"], seen=seen))

        assert summary["asked"] == 0
        assert summary["already_asked"] == 1
        assert seen == [], "one question per candidate per run"
        assert report["round2_web"]["needs_decision"][0]["answer"] == "nein"

    def test_a_run_with_no_decision_asks_nothing(self):
        seen = []
        report = _report()

        summary = _settle(report, _asker(["ja"], seen=seen))

        assert summary["asked"] == 0
        assert seen == []


# ---------------------------------------------------------------------------
# A "ja" installs — through the gated path, with a real token
# ---------------------------------------------------------------------------

class TestAnApprovedDecisionIsInstalled:

    def test_a_named_licence_installs_through_the_one_write_path(
        self, tmp_path, monkeypatch
    ):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n\nBody.\n", encoding="utf-8")
        report = _report({"title": "Paper", "source": str(document),
                          "url": "https://example.org/paper"})

        calls = []

        def fake_install(decision, *, license, license_url, approval_id):
            calls.append(
                {
                    "source": decision.source,
                    "license": license,
                    "license_url": license_url,
                    "approval_id": approval_id,
                }
            )
            return {
                "status": "indexed",
                "book_id": "paper-book",
                "license": license,
                "license_authority": "human-approval",
                "chunks": 7,
            }

        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")

        summary = _settle(report, _asker(["ja, CC-BY-4.0"]), agent="climate_agent")

        assert summary["installed"] == 1
        assert report["round2_web"]["needs_decision"] == [], (
            "an installed document is no longer an open decision"
        )
        assert len(calls) == 1
        assert calls[0]["license"] == "CC-BY-4.0", "the licence the human named"
        assert calls[0]["approval_id"].startswith("human:"), (
            "the install must carry a real one-shot token, never a free-text yes"
        )

        record = report["round3_installed"]["chunked"][0]
        assert record["book_id"] == "paper-book"
        assert record["license_authority"] == "human-approval"
        assert record["answer"] == "ja, CC-BY-4.0"
        assert record["assignment"] == "assigned"

        # The approval was spent, not left live for three days.
        from app.core.policies import approvals

        assert approvals.latest_pending() is None

    def test_the_token_is_redeemable_for_exactly_this_document(self, tmp_path,
                                                               monkeypatch):
        document = tmp_path / "book.md"
        document.write_text("# Book\n", encoding="utf-8")
        report = _report({"title": "Book", "source": str(document)})

        seen = {}

        def fake_install(decision, *, license, license_url, approval_id):
            from langgraph_crew_knowledge_base import licences

            seen["meta"] = licences.redeem_install_approval(approval_id,
                                                           decision.source)
            return {"status": "indexed", "book_id": "book",
                    "license_authority": "human-approval"}

        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "")

        _settle(report, _asker(["ja"]))

        assert seen["meta"] is not None, "the ingest path can redeem the token"
        assert seen["meta"].get("issuer") == "knowledge_base___approve_install"

    def test_end_to_end_the_real_write_path_accepts_the_human_approval(
        self, tmp_path, monkeypatch
    ):
        """No stub on the install: the gate itself accepts the token.

        The document states no licence at all, so the allowlist cannot accept
        it — only the human's answer can, and it has to travel all the way
        through the approvals store into the chunks.
        """
        from langgraph_crew_knowledge_base import indexer, raw_store

        document = tmp_path / "unlicensed.md"
        document.write_text("# An Unlicensed Paper\n\nBody text.\n", encoding="utf-8")

        captured = {}

        def fake_index(client, path, **kwargs):
            captured.update(kwargs)
            return {"status": "indexed", "chunks": 3, "sections": 1}

        monkeypatch.setattr(indexer, "index_markdown", fake_index)
        monkeypatch.setattr(
            "langgraph_crew_knowledge_base.tools._qdrant", lambda: object()
        )
        monkeypatch.setattr(
            raw_store, "store_document",
            lambda *a, **kw: {"raw_ref": "knowledge-raw:x"},
        )
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "")

        report = _report({"title": "An Unlicensed Paper", "source": str(document)})

        summary = _settle(report, _asker(["ja, CC-BY-4.0"]), corpus="climate")

        assert summary["installed"] == 1, (
            "the human approval must survive the whole path: "
            f"{report['round2_web']['needs_decision']}"
        )
        assert captured["license_authority"] == "human-approval"
        assert captured["license"] == "CC-BY-4.0"
        record = report["round3_installed"]["chunked"][0]
        assert record["status"] == "indexed"
        assert record["book_id"] == "an-unlicensed-paper"


# ---------------------------------------------------------------------------
# Nothing installs without a human
# ---------------------------------------------------------------------------

class TestNothingInstallsWithoutAHuman:

    def test_a_no_keeps_the_decision_open_with_the_answer(self, tmp_path,
                                                          monkeypatch):
        document = tmp_path / "book.md"
        document.write_text("# Book\n", encoding="utf-8")

        def boom(*a, **k):
            raise AssertionError("a declined decision must not install")

        monkeypatch.setattr(decisions, "_install", boom)
        report = _report({"title": "Book", "source": str(document)})

        summary = _settle(report, _asker(["nein"]))

        assert summary["installed"] == 0
        assert summary["declined"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is True
        assert entry["answer"] == "nein"
        assert entry["released"] is False

    def test_an_unanswered_question_installs_nothing(self, tmp_path, monkeypatch):
        document = tmp_path / "book.md"
        document.write_text("# Book\n", encoding="utf-8")

        def boom(*a, **k):
            raise AssertionError("no answer must not install")

        monkeypatch.setattr(decisions, "_install", boom)
        report = _report({"title": "Book", "source": str(document)})

        summary = _settle(report, _asker([""]))

        assert summary["installed"] == 0
        assert summary["unanswered"] == 1
        assert report["round2_web"]["needs_decision"][0]["answer"] == "no answer"

    def test_the_hitl_timeout_auto_answer_installs_nothing(self, tmp_path,
                                                           monkeypatch):
        """The exact hole: the timer answers "approve", nobody looked."""
        import tools.ask_human_tool as aht

        document = tmp_path / "book.md"
        document.write_text("# Book\n", encoding="utf-8")

        def boom(*a, **k):
            raise AssertionError("a HITL timeout must never install")

        monkeypatch.setattr(decisions, "_install", boom)
        report = _report({"title": "Book", "source": str(document)})

        async def timed_out(question, context):
            # What ``ask_human`` does on a timeout: the word, and the flag.
            aht._set_auto_answer(True)
            aht._apply_policy_approval("approve")
            return "approve"

        summary = _settle(report, timed_out)

        assert summary["installed"] == 0
        assert summary["unanswered"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["released"] is False
        assert "not an approval" in entry["detail"]

    def test_a_yes_without_the_file_is_reported_not_installed(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("a document that is not here cannot install")

        monkeypatch.setattr(decisions, "_install", boom)
        report = _report(
            {"title": "Planned Paper", "source": "project-vault:Knowledge/gone.pdf"}
        )

        summary = _settle(report, _asker(["ja, CC-BY-4.0"]))

        assert summary["installed"] == 0
        assert summary["not_installable"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is True
        assert entry["released"] is True, "the licence was settled"
        assert "not in the vault" in entry["detail"]
        assert "project-vault:Knowledge/" in entry["detail"]
        assert entry["license"] == "CC-BY-4.0"

    def test_a_failing_ask_is_reported_not_swallowed(self, tmp_path):
        document = tmp_path / "book.md"
        document.write_text("# Book\n", encoding="utf-8")
        report = _report({"title": "Book", "source": str(document)})

        async def broken(question, context):
            raise RuntimeError("no TTY")

        summary = _settle(report, broken)

        assert summary["failed"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is False
        assert "not asked" in entry["answer"]
        assert "no TTY" in entry["answer"]


# ---------------------------------------------------------------------------
# A URL candidate is downloaded first, then decided
# ---------------------------------------------------------------------------

class TestAUrlCandidateIsFetchedFirst:
    """A licence question about a document nobody can read is not a decision."""

    def test_an_installable_decision_is_not_fetched(self, tmp_path):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        decision = decisions.view_of(
            {"title": "Paper", "source": str(document), "url": "https://x/y.pdf"}
        )

        same, error, record = decisions._fetch(decision)

        assert same is decision
        assert error == "" and record == {}

    def test_a_download_names_the_file_the_approval_is_bound_to(
        self, tmp_path, monkeypatch
    ):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        from langgraph_crew_knowledge_base import fetch as fetch_module

        monkeypatch.setattr(
            fetch_module, "fetch_json",
            lambda url, title="": {
                "status": "downloaded", "root_ref": str(document),
                "sha256": "abc", "bytes": 9, "url": url,
            },
        )

        decision, error, record = decisions._fetch(
            decisions.view_of(_url_only())
        )

        assert error == ""
        assert decision.source == str(document)
        assert decision.installable is True
        assert record["status"] == "downloaded"
        assert record["root_ref"] == str(document)

    def test_an_unlisted_host_is_reported_and_nothing_is_asked(
        self, monkeypatch
    ):
        """The egress allowlist is the control; a refusal is not a question."""
        seen = []
        report = _report(_url_only())

        summary = _settle(report, _asker(["ja"], seen=seen))

        assert summary["asked"] == 0
        assert summary["not_fetchable"] == 1
        assert seen == [], "asking about a document nobody can install is noise"
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is False
        assert "not downloaded" in entry["detail"]
        assert "not on the fetch allowlist" in entry["detail"]
        assert "policies/knowledge-fetch.yaml" in entry["detail"]

    def test_a_download_then_a_yes_installs_the_downloaded_file(
        self, tmp_path, monkeypatch
    ):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n\nBody.\n", encoding="utf-8")
        from langgraph_crew_knowledge_base import fetch as fetch_module

        monkeypatch.setattr(
            fetch_module, "fetch_json",
            lambda url, title="": {
                "status": "downloaded", "root_ref": str(document),
                "sha256": "abc", "bytes": 9,
            },
        )
        captured = {}

        def fake_install(decision, *, license, license_url, approval_id):
            captured["source"] = decision.source
            captured["license"] = license
            return {
                "status": "indexed", "book_id": "fetched-paper", "chunks": 2,
                "license": license, "license_authority": "human-approval",
            }

        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")

        report = _report(_url_only())
        summary = _settle(
            report, _asker(["ja, CC-BY-4.0"]), agent="worker", corpus="academic"
        )

        assert summary["fetched"] == 1
        assert summary["installed"] == 1
        assert captured["source"] == str(document)
        assert captured["license"] == "CC-BY-4.0"
        assert report["round3_installed"]["fetched"][0]["status"] == "downloaded"
        chunked = report["round3_installed"]["chunked"]
        assert chunked and chunked[0]["book_id"] == "fetched-paper"

    def test_a_declined_download_is_never_installed(self, tmp_path, monkeypatch):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        from langgraph_crew_knowledge_base import fetch as fetch_module

        monkeypatch.setattr(
            fetch_module, "fetch_json",
            lambda url, title="": {
                "status": "downloaded", "root_ref": str(document),
                "sha256": "abc", "bytes": 9,
            },
        )

        def boom(*a, **k):
            raise AssertionError("a declined document must not install")

        monkeypatch.setattr(decisions, "_install", boom)
        report = _report(_url_only())

        summary = _settle(report, _asker(["nein"]))

        assert summary["declined"] == 1
        assert summary["installed"] == 0


# ---------------------------------------------------------------------------
# The report says what the escalation did
# ---------------------------------------------------------------------------

class TestTheEscalationIsVisible:

    def test_the_summary_is_recorded_on_the_report(self, tmp_path):
        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        report = _report({"title": "Paper", "source": str(document)})
        _settle(report, _asker(["nein"]))

        assert report["_meta"]["decisions"]["asked"] == 1
        assert report["_meta"]["decisions"]["source"] == "policy+ask_human"

    def test_an_empty_report_gets_no_meta(self):
        report = _report()
        _settle(report, _asker([]))

        assert "_meta" not in report

    def test_non_dict_entries_are_kept_not_dropped(self):
        report = _report("a decision from an older payload")

        summary = _settle(report, _asker([]), )

        assert summary["kept"] == 1
        assert report["round2_web"]["needs_decision"] == [
            "a decision from an older payload"
        ]


# ---------------------------------------------------------------------------
# The run settles what the scout left open
# ---------------------------------------------------------------------------

class TestTheRunSettlesWhatTheScoutLeftOpen:

    def _agent(self, payload):
        class Agent:
            async def _execute_task_with_tools(self, prompt, messages, system_prompt):
                class Result:
                    content = "```json\n" + json.dumps(payload) + "\n```"

                return Result()

        return Agent()

    def test_run_discovery_puts_the_leftover_decision_to_the_human(
        self, tmp_path, monkeypatch
    ):
        from langgraph_crew_knowledge_base import discovery

        document = tmp_path / "paper.md"
        document.write_text("# Paper\n", encoding="utf-8")
        payload = {
            "round1_existing": {"found": [], "gap": "nothing on climate"},
            "round2_web": {
                "candidates": [],
                "needs_decision": [
                    {"title": "Paper", "source": str(document), "asked": False}
                ],
            },
            "round3_installed": {"chunked": [], "assigned": [], "skipped": []},
            "answer_for_worker": "nothing yet",
        }

        seen = []

        async def fake_default_ask(question, context):
            seen.append(question)
            from app.core.policies import approvals

            approvals.maybe_approve_from_answer("ja, CC-BY-4.0")
            return "ja, CC-BY-4.0"

        monkeypatch.setattr(decisions, "_default_ask", fake_default_ask)
        # The question is opt-in now; this test is about the path itself.
        monkeypatch.setattr(decisions, "_policy_asks_human", lambda: True)
        monkeypatch.setattr(
            decisions, "_install",
            lambda d, *, license, license_url, approval_id: {
                "status": "indexed", "book_id": "paper",
                "license": license, "license_authority": "human-approval",
            },
        )
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "")
        monkeypatch.setattr(discovery, "_system_prompt", lambda challenge: "p")

        report = asyncio.run(
            discovery.run_discovery(
                "task", {"customer_id": "C", "project_id": "P"},
                agent=self._agent(payload), timeout_s=5,
            )
        )

        assert len(seen) == 1, "the run must ask, not just report"
        assert report["round2_web"]["needs_decision"] == []
        assert report["round3_installed"]["chunked"][0]["book_id"] == "paper"
        assert report["_meta"]["decisions"]["installed"] == 1
        assert "operator approved" in report["answer_for_worker"]

    def test_a_timeout_report_has_nothing_to_ask(self, monkeypatch):
        from langgraph_crew_knowledge_base import discovery

        class Hanging:
            async def _execute_task_with_tools(self, prompt, messages, system_prompt):
                await asyncio.sleep(10)

        async def boom(question, context):
            raise AssertionError("a timed-out run has no decision to put")

        monkeypatch.setattr(decisions, "_default_ask", boom)
        monkeypatch.setattr(discovery, "_system_prompt", lambda challenge: "p")

        report = asyncio.run(
            discovery.run_discovery("t", {}, agent=Hanging(), timeout_s=0.05)
        )

        assert report["_meta"]["source"] == "timeout"


class TestCandidateView:

    def test_a_local_source_is_installable_and_a_url_is_not(self, tmp_path):
        document = tmp_path / "x.md"
        document.write_text("# x\n", encoding="utf-8")

        here = decisions.view_of({"title": "X", "source_path": str(document)})
        there = decisions.view_of({"title": "Y", "url": "https://x/y.pdf"})

        assert here.installable is True
        assert there.installable is False
        assert there.label == "Y"

    def test_the_question_names_the_licence_when_there_is_one(self):
        question = decisions.question_for(
            decisions.view_of(
                {
                    "title": "Statute",
                    "source": "project-vault:Knowledge/statute.pdf",
                    "license": "CC-BY-4.0",
                    "license_url": "https://example.org/licence",
                }
            )
        )
        assert "CC-BY-4.0" in question
        assert "https://example.org/licence" in question

    def test_the_corpus_comes_from_the_report_when_the_candidate_is_silent(self):
        report = _report()
        report["round3_installed"]["chunked"] = [{"book_id": "x", "corpus": "climate"}]
        assert decisions.corpus_from_report(report) == "climate"

        kb_ref_reports = _report(
            candidates=[{"title": "T", "kb_ref": "knowledge_base:medicine/book"}]
        )
        kb_ref_reports["round1_existing"]["found"] = [
            {"book_id": "book", "kb_ref": "knowledge_base:medicine/book"}
        ]
        assert decisions.corpus_from_report(kb_ref_reports) == "medicine"

    def test_a_report_that_names_no_corpus_gets_the_fallback(self):
        assert decisions.corpus_from_report(_report()) == ""
        assert decisions.FALLBACK_CORPUS == "general"


# ---------------------------------------------------------------------------
# The candidates the scout found are installed between the runs
# ---------------------------------------------------------------------------

def _candidate(**overrides) -> dict:
    item = {
        "title": "Nanofluidic Iontronics",
        "source_url": "https://example.org/iontronics.pdf",
        "license": "CC-BY-4.0",
        "license_url": "https://example.org/licence",
        "relevance": 0.9,
        "reason": "covers nanofluidic transistors",
    }
    item.update(overrides)
    return item


def _with_candidates(*candidates, decision_items=()):
    report = _report(*decision_items)
    report["round2_web"]["candidates"] = list(candidates)
    return report


class TestCandidatesAreInstalledBetweenRuns:
    """A report full of papers and an empty corpus was the handoff defect."""

    def _stub_fetch(self, monkeypatch, tmp_path, name="paper.md"):
        from langgraph_crew_knowledge_base import fetch as fetch_module

        document = tmp_path / name
        document.write_text("# Paper\n\nBody.\n", encoding="utf-8")
        monkeypatch.setattr(
            fetch_module, "fetch_json",
            lambda url, title="": {
                "status": "downloaded", "root_ref": str(document),
                "sha256": "abc", "bytes": 12,
            },
        )
        return document

    def test_a_candidate_with_an_allowlisted_licence_installs_without_asking(
        self, tmp_path, monkeypatch
    ):
        document = self._stub_fetch(monkeypatch, tmp_path)
        captured = {}

        def fake_install(decision, *, license, license_url, approval_id):
            captured.update(
                source=decision.source, license=license,
                license_url=license_url, approval_id=approval_id,
            )
            return {
                "status": "indexed", "book_id": "iontronics", "chunks": 7,
                "license": license, "license_authority": "allowlist",
            }

        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")
        seen = []
        report = _with_candidates(_candidate())

        summary = _settle(report, _asker(["ja"], seen=seen), agent="worker")

        assert seen == [], "an allowlisted licence needs no human"
        assert summary["candidates"] == 1
        assert summary["auto_installed"] == 1
        assert summary["installed"] == 0
        assert captured["source"] == str(document)
        assert captured["license"] == "CC-BY-4.0"
        assert captured["approval_id"] == "", "no token: the allowlist decided"
        chunked = report["round3_installed"]["chunked"]
        assert chunked[0]["book_id"] == "iontronics"
        assert chunked[0]["license_authority"] == "allowlist"
        assert chunked[0]["assignment"] == "assigned"
        assert report["round3_installed"]["fetched"][0]["status"] == "downloaded"

    def test_an_unknown_licence_still_goes_to_the_human(self, tmp_path, monkeypatch):
        self._stub_fetch(monkeypatch, tmp_path)
        monkeypatch.setattr(decisions, "_install", lambda *a, **k: {"status": "indexed", "book_id": "x"})
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")
        seen = []
        report = _with_candidates(_candidate(license="", license_url=""))

        summary = _settle(report, _asker(["nein"], seen=seen))

        assert len(seen) == 1, "an unclear licence is a human decision"
        assert summary["auto_installed"] == 0
        assert summary["declined"] == 1

    def test_a_licence_without_its_url_is_not_auto_installed(self, monkeypatch):
        """The gate does not trust a claim it cannot substantiate."""
        from langgraph_crew_knowledge_base import licences

        decision = decisions.view_of(_candidate(license_url=""))
        assert licences.is_verified(decision.license) is True
        assert decisions._auto_installable(decision) is False

    def test_a_candidate_already_installed_by_the_scout_is_skipped(self, monkeypatch):
        report = _with_candidates(_candidate())
        report["round3_installed"]["chunked"] = [
            {"title": "Nanofluidic Iontronics", "status": "indexed", "book_id": "n"}
        ]
        assert decisions.candidate_decisions(report) == []

    def test_a_candidate_the_scout_also_put_to_the_human_is_not_duplicated(
        self, monkeypatch
    ):
        report = _with_candidates(
            _candidate(), decision_items=[{"title": "Nanofluidic Iontronics"}]
        )
        assert decisions.candidate_decisions(report) == []

    def test_a_candidate_from_a_landing_page_is_not_auto_installed(
        self, monkeypatch
    ):
        from langgraph_crew_knowledge_base import fetch as fetch_module

        monkeypatch.setattr(
            fetch_module, "fetch_json",
            lambda url, title="": {
                "status": "refused",
                "reason": "host 'example.org' is not on the fetch allowlist",
            },
        )
        seen = []
        report = _with_candidates(_candidate())

        summary = _settle(report, _asker(["ja"], seen=seen))

        assert seen == [], "asking about a document nobody can install is noise"
        assert summary["not_fetchable"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is False
        assert "not on the fetch allowlist" in entry["detail"]
        assert entry["title"] == "Nanofluidic Iontronics"

    def test_a_failed_install_is_reported_not_swallowed(self, tmp_path, monkeypatch):
        self._stub_fetch(monkeypatch, tmp_path)
        monkeypatch.setattr(
            decisions, "_install",
            lambda *a, **k: {"status": "error", "error": "no readable text"},
        )
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")
        report = _with_candidates(_candidate())

        summary = _settle(report, _asker([]))

        assert summary["auto_installed"] == 0
        assert summary["failed"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert "no readable text" in entry["detail"]

    def test_the_candidate_pass_is_not_part_of_the_asked_count(self, tmp_path, monkeypatch):
        self._stub_fetch(monkeypatch, tmp_path)
        monkeypatch.setattr(
            decisions, "_install",
            lambda *a, **k: {"status": "indexed", "book_id": "x", "chunks": 1},
        )
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "")
        report = _with_candidates(_candidate())

        summary = _settle(report, _asker([]))

        assert summary["asked"] == 0
        assert summary["auto_installed"] == 1
        assert report["_meta"]["decisions"]["auto_installed"] == 1


class TestTheOneEscapeHatchNeedsAReasonCode:
    """A candidate may be left out, but only for a stated disqualifier.

    The scout's real report said, under ``round3_installed.skipped``:

        "The worker task requires extensive web research … Installing papers
         into the corpus would duplicate what the worker will already access."

    That sentence reads like a reason and is exactly how twelve papers and an
    empty corpus happen. So free text no longer disables a candidate; only a
    ``reason_code`` from ``SKIP_REASON_CODES`` does, and the count is reported.
    """

    def _report_with_skip(self, reason="the worker will search the web anyway", code=None):
        report = _with_candidates(_candidate())
        entry = {"title": "Nanofluidic Iontronics", "reason": reason}
        if code:
            entry["reason_code"] = code
        report["round3_installed"]["skipped"] = [entry]
        return report

    def test_a_free_text_reason_does_not_disable_a_candidate(self):
        report = self._report_with_skip()

        found = decisions.candidate_decisions(report)

        assert [d.title for d in found] == ["Nanofluidic Iontronics"]

    def test_a_reason_code_does(self):
        for code in decisions.SKIP_REASON_CODES:
            report = self._report_with_skip(code=code)
            assert decisions.candidate_decisions(report) == [], code

    def test_an_unknown_code_is_not_a_disqualifier(self):
        report = self._report_with_skip(code="worker-will-find-it")

        assert len(decisions.candidate_decisions(report)) == 1

    def test_the_count_is_reported(self, monkeypatch):
        monkeypatch.setattr(decisions, "_install", lambda *a, **k: {})
        report = self._report_with_skip(code="duplicate")

        summary = _settle(report, _asker([]))

        assert summary["candidates"] == 0
        assert summary["skipped_by_scout"] == 1
        assert report["_meta"]["decisions"]["skipped_by_scout"] == 1


# ---------------------------------------------------------------------------
# Discovery installs; it does not stop to ask
# ---------------------------------------------------------------------------

class TestDiscoveryDoesNotAsk:
    """The run is unattended — a question nobody answers installs nothing.

    A real report put twelve papers, an empty corpus and "12 decision(s)
    awaiting a human" in the same console line. The fix is not a nicer question,
    it is a run that installs what the source licenses and records the rest.
    """

    def _report_with(self, *candidates, decisions=()):
        report = _report(*decisions)
        report["round2_web"]["candidates"] = list(candidates)
        return report

    def test_no_question_is_asked_by_default(self, monkeypatch):
        asked = []

        async def never(question, context):
            asked.append(question)
            return "ja"

        def fake_fetch(decision):
            return decision, "", {}

        monkeypatch.setattr(decisions, "_fetch", fake_fetch)
        monkeypatch.setattr(decisions, "_policy_asks_human", lambda: False)
        report = self._report_with({"title": "Paper", "url": "https://x/y.pdf"})

        summary = asyncio.run(
            decisions.settle_open_decisions(report, ask=never)
        )

        assert asked == [], "discovery must not block on a question"
        assert summary["asked"] == 0
        # The candidate is still accounted for, with the reason.
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["asked"] is False
        assert entry["detail"]
        assert report["_meta"]["decisions"]["source"] == "policy (unattended)"

    def test_the_licence_the_source_states_is_the_one_installed(
        self, tmp_path, monkeypatch
    ):
        """A scout's "CC-BY-4.0" claim is not the authority; the register is.

        In one real report two papers claimed CC-BY-4.0 were `cc-by-nc` and one
        claimed CC-BY-4.0 was closed access. Installing on the model's word
        would have been a licence violation; refusing on its word would have
        dropped the two that really are CC-BY.
        """
        document = tmp_path / "paper.pdf"
        document.write_bytes(b"%PDF-1.4\n")

        def fake_fetch(decision):
            return decisions.view_of(
                {"title": decision.title, "source": str(document)}
            ), "", {
                "status": "downloaded", "root_ref": str(document),
                "license": "cc-by", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_authority": "openalex", "doi": "10.1073/pnas.2320242121",
                "oa_status": "hybrid",
            }

        captured = {}

        def fake_install(decision, *, license, license_url, approval_id):
            captured.update(license=license, url=license_url, approval_id=approval_id)
            return {"status": "indexed", "book_id": "kamsma", "chunks": 12,
                    "license": license, "license_authority": "allowlist"}

        monkeypatch.setattr(decisions, "_fetch", fake_fetch)
        monkeypatch.setattr(decisions, "_install", fake_install)
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")
        # The scout claimed a licence that is NOT what the source states.
        report = self._report_with(
            {"title": "Kamsma", "source_url": "https://doi.org/10.1073/pnas.2320242121",
             "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/"}
        )

        summary = asyncio.run(decisions.settle_open_decisions(report, ask_human=False))

        assert summary["auto_installed"] == 1
        assert captured["license"] == "cc-by", "the source's licence wins"
        assert captured["approval_id"] == "", "a verified licence needs no token"
        chunk = report["round3_installed"]["chunked"][0]
        assert chunk["license_authority"] == "allowlist"
        assert "openalex" in chunk["installed_by"]

    def test_a_licence_the_source_does_not_allow_installs_nothing(self, monkeypatch):
        """`cc-by-nc` is not `cc-by`: recorded with the real licence, not asked."""
        asked = []

        async def never(question, context):
            asked.append(question)
            return "ja"

        def fake_fetch(decision):
            return decision, "", {
                "status": "downloaded", "root_ref": "project-vault:Knowledge/_incoming/x.pdf",
                "license": "cc-by-nc",
                "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
                "license_authority": "openalex", "oa_status": "gold",
                "doi": "10.1126/sciadv.adj7867",
            }

        installed = []
        monkeypatch.setattr(decisions, "_fetch", fake_fetch)
        monkeypatch.setattr(decisions, "_install", lambda *a, **k: installed.append(1))
        report = self._report_with(
            {"title": "Liu", "source_url": "https://doi.org/10.1126/sciadv.adj7867",
             "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/"}
        )

        summary = asyncio.run(decisions.settle_open_decisions(report, ask=never, ask_human=False))

        assert installed == []
        assert asked == []
        assert summary["not_installable"] == 1
        entry = report["round2_web"]["needs_decision"][0]
        assert entry["license"] == "cc-by-nc", "the real licence travels with it"
        assert "cc-by-nc" in entry["detail"]

    def test_a_doi_is_checked_even_when_the_claim_looks_unusable(self, monkeypatch):
        """The claim may be wrong in either direction — the DOI settles it."""
        fetch = []
        monkeypatch.setattr(
            decisions, "_fetch",
            lambda d: (fetch.append(d.title) or d, "", {}),
        )
        report = self._report_with(
            {"title": "NoClaim",
             "source_url": "https://doi.org/10.1002/adma.74080"}
        )

        asyncio.run(decisions.settle_open_decisions(report, ask_human=False))

        assert fetch == ["NoClaim"], "a DOI is worth a lookup"

    def test_a_candidate_with_neither_licence_nor_doi_is_not_fetched(self, monkeypatch):
        fetch = []
        monkeypatch.setattr(
            decisions, "_fetch",
            lambda d: (fetch.append(d.title) or d, "", {}),
        )
        report = self._report_with(
            {"title": "Unknown", "source_url": "https://example.org/x.pdf"}
        )

        summary = asyncio.run(decisions.settle_open_decisions(report, ask_human=False))

        assert fetch == [], "nothing to check, nothing to download"
        assert summary["not_installable"] == 1
        assert report["round2_web"]["needs_decision"][0]["reason"] == "licence not verified"


class TestTheScoutInstallIsNotRepeated:
    """The scout installs in round 3; the run must not install the same title again.

    A live run chunked six papers, listed the same six in `round2_web.candidates`,
    and the candidate pass fetched and chunked them a second time — a second book
    per paper with a different title spelling ("…based on elastic deformation of
    nanopores" vs "…based on THE elastic deformation of nanopores…").
    """

    def _report(self, title):
        return {
            "round2_web": {
                "candidates": [
                    {"title": title, "url": "https://doi.org/10.1093/nsr/nwad216",
                     "license": "CC-BY-4.0",
                     "license_url": "https://creativecommons.org/licenses/by/4.0/"}
                ],
                "needs_decision": [],
            },
            "round3_installed": {"chunked": [], "assigned": [], "skipped": []},
        }

    def test_a_title_already_indexed_is_not_chunked_again(self, monkeypatch):
        fetched = []
        installed = []
        monkeypatch.setattr(decisions, "_install",
                            lambda d, **kw: installed.append(d.title) or {"status": "indexed"})

        monkeypatch.setattr(
            decisions, "_indexed_title",
            lambda corpus, title: "nanofluidic-memristor-based-on-elastic-deformation-of-nanopores",
        )
        monkeypatch.setattr(
            decisions, "_fetch",
            lambda d: (fetched.append(d.title) or d, "", {}),
        )

        report = self._report(
            "Nanofluidic memristor based on the elastic deformation of nanopores"
        )
        summary = asyncio.run(decisions.settle_open_decisions(
            report, ask_human=False, corpus="Damian_GreenTechnology",
        ))
        report_chunks = report["round3_installed"]["chunked"]

        # The download may still happen (the corpus check runs on the title the
        # answer states, which the fetch may have corrected) — but it is never
        # chunked into a second book.
        assert summary["already_installed"] == 1
        assert summary["auto_installed"] == 0
        assert report_chunks == [] 
        assert summary["auto_installed"] == 0

    def test_an_unknown_title_is_still_fetched(self, monkeypatch):
        fetched = []
        monkeypatch.setattr(decisions, "_indexed_title", lambda corpus, title: "")
        monkeypatch.setattr(
            decisions, "_fetch",
            lambda d: (fetched.append(d.title) or d, "", {
                "status": "downloaded", "root_ref": "project-vault:Knowledge/_incoming/x.pdf",
                "license": "cc-by", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_authority": "openalex",
            }),
        )
        monkeypatch.setattr(decisions, "_install", lambda d, **kw: {
            "status": "indexed", "book_id": "x", "chunks": 3})
        monkeypatch.setattr(decisions, "_assign", lambda *a, **k: "assigned")

        summary = asyncio.run(decisions.settle_open_decisions(
            self._report("A paper nobody has"),
            ask_human=False, corpus="Damian_GreenTechnology",
        ))

        assert fetched == ["A paper nobody has"]
        assert summary["auto_installed"] == 1

    def test_an_unreadable_index_does_not_block_the_fetch(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("qdrant is down")

        monkeypatch.setattr("langgraph_crew_knowledge_base.tools._qdrant", boom)
        assert decisions._indexed_title("c", "A title") == ""
