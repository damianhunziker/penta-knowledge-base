#!/usr/bin/env python3
"""The scout may only be told to call tools it can actually call.

Why this file exists
--------------------
Only the registry's own tools (`tool_registry___*`) are bound to an agent
(``AgentsDb._drop_dispatcher_tools``); every MCP tool and every plugin/system
tool is executed through ``tool_registry___mcp_request`` /
``tool_registry___system_request`` (``AgentsDb._ensure_dispatcher_tools``).

The scout prompt used to say::

    brave_web_search(query)  or  searxng_web_search(query)

Neither name is callable, and the runtime's repair path
(``react_agent_wrapper._unbound_tool_guidance``) only reacts to names that
contain ``___``. ``brave_web_search`` has no ``___``, so the model got a bare
"tool not found", concluded that web search was unavailable, and reported
``0 web candidate(s)`` — round 2 silently did not happen. The corpus tools on
the other hand *are* registered, so those calls got repaired to the dispatcher
and round 1 worked. That asymmetry is the whole bug: knowledge discovery looked
like it worked and simply never researched the internet.

These tests pin the contract so the prompt cannot drift back.
"""

import re

import pytest
import yaml

pytest.importorskip("langgraph_crew_knowledge_base")

from pathlib import Path  # noqa: E402

PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "agents" / "knowledge_scout.md"
)
PROMPT = PROMPT_PATH.read_text(encoding="utf-8")


def _frontmatter() -> dict:
    match = re.match(r"^---\n(.*?)\n---\n", PROMPT, re.DOTALL)
    assert match, "the scout manifest must keep its YAML frontmatter"
    return yaml.safe_load(match.group(1))


@pytest.fixture(scope="module")
def native_tools():
    return list(
        ((_frontmatter().get("x-penta") or {}).get("tools") or {}).get("native") or []
    )


class TestOnlyBoundToolsAreDeclared:
    def test_every_native_tool_is_a_registry_tool(self, native_tools):
        """A declared tool name that is not bound is a lie the model acts on."""
        not_bound = [t for t in native_tools if not t.startswith("tool_registry___")]
        assert not_bound == [], (
            "these tool names are not bound to any agent, so the scout cannot "
            f"call them: {not_bound} — plugins and MCP tools go through the "
            "dispatchers"
        )

    def test_the_dispatchers_are_declared(self, native_tools):
        assert "tool_registry___mcp_request" in native_tools
        assert "tool_registry___system_request" in native_tools


class TestThePromptNeverNamesAnUncallableTool:
    @pytest.mark.parametrize(
        "bare",
        ["brave_web_search", "searxng_web_search", "web_url_read"],
    )
    def test_no_bare_mcp_call(self, bare):
        """`brave_web_search(` is an instruction the model cannot follow."""
        assert not re.search(rf"(?<![\w.])(?<!___){bare}\s*\(", PROMPT), (
            f"the prompt calls {bare}(…) directly; MCP tools run through "
            f"tool_registry___mcp_request(tool_name=\"…___{bare}\", …)"
        )

    @pytest.mark.parametrize(
        "plugin_tool",
        [
            "knowledge_base___search",
            "knowledge_base___chunk_document",
            "knowledge_base___approve_install",
            "knowledge_base___assign_to_agent",
            "workspace___ask_human",
        ],
    )
    def test_no_bare_plugin_call(self, plugin_tool):
        assert not re.search(rf"(?<![\w.\"]){plugin_tool}\s*\(", PROMPT), (
            f"{plugin_tool} is a system tool and is not bound; call it through "
            "tool_registry___system_request(tool_name=…)"
        )

    def test_the_dispatcher_rule_is_explained(self):
        assert "HOW TO CALL A TOOL" in PROMPT
        assert "tool_registry___system_request(" in PROMPT
        assert "tool_registry___mcp_request(" in PROMPT
        # The two search servers the run actually has, by their real FQN.
        assert "brave-search___brave_web_search" in PROMPT
        assert "searxng___searxng_web_search" in PROMPT


class TestRoundTwoCannotBeSkipped:
    def test_a_strong_title_is_the_only_reason_to_skip(self):
        """`medium`/`low` confidence is a gap, not a result."""
        assert "confidence: high" in PROMPT
        assert "medium" in PROMPT and "low" in PROMPT

    def test_queries_are_the_evidence_the_round_ran(self):
        assert "sources_tried" in PROMPT
        assert "nobody looked" in PROMPT or "reads as" in PROMPT

    def test_a_failing_search_is_reported_not_zero_candidates(self):
        """The exact old failure: a tool error reported as an empty round."""
        assert "round2_web.failure" in PROMPT
        assert "unknown tool" in PROMPT

    def test_a_url_only_candidate_is_not_reported_as_installed(self):
        """The fetch step exists, so a URL is installable — but not installed."""
        flat = " ".join(PROMPT.split())
        assert "knowledge_base___fetch_document" in PROMPT
        assert '`status: "downloaded"` and `status: "error"/"refused"` are' in flat
        assert "project-vault:Knowledge/_incoming/" in PROMPT
        assert "policies/knowledge-fetch.yaml" in PROMPT

    def test_the_scout_installs_without_asking_the_customer(self):
        """The run is unattended: a licence question installs nothing.

        One real report put twelve candidates, an empty corpus and "12 decision(s)
        awaiting a human" in one line. The scout's job is to install what the
        source licenses and to record the rest with its reason — not to ask a
        customer who cannot answer a licence question anyway.
        """
        flat = " ".join(PROMPT.split())

        assert "do not call `workspace___ask_human` about a licence" in flat
        assert "unattended" in flat
        # The automatic path, with the licence the fetch returned.
        assert "license_authority" in flat
        assert "the licence the SOURCE states" in flat
        assert "asked: false" in flat
        # And the manual approval path is explicitly NOT for a discovery run.
        assert "exist for a **person at a prompt**" in flat

    def test_skipping_a_candidate_needs_a_reason_code(self):
        """The exact report that emptied the corpus.

        ``round3_installed.skipped`` said "installing papers would duplicate what
        the worker will already access via web search" — a sentence, not a
        disqualifier. A candidate may now only be left out for a coded reason,
        and the prompt must list the codes the run understands.
        """
        from langgraph_crew_knowledge_base.decisions import SKIP_REASON_CODES

        flat = " ".join(PROMPT.split())
        assert "`reason_code`" in flat
        for code in SKIP_REASON_CODES:
            assert code in flat, f"the prompt must name the code {code!r}"
        assert "free-text reason never disables" in flat

    def test_the_worker_is_never_the_reason_to_skip_a_candidate(self):
        assert "Never skip a candidate because the worker could search the web" in PROMPT


class TestASilentWebRoundIsNotAnEmptyOne:
    """The runtime half: an evidence-free round must say so in the report."""

    def _report(self, **round2):
        return {
            "step": "knowledge_discovery",
            "round1_existing": {"queries": ["climate"], "found": [], "gap": "none"},
            "round2_web": {"queries": [], "candidates": [], **round2},
        }

    def test_no_query_and_no_candidate_is_recorded_as_a_failure(self):
        from langgraph_crew_knowledge_base.discovery import _flag_silent_web_round

        report = self._report()

        reason = _flag_silent_web_round(report)

        assert reason, "an empty, evidence-free round must not read as a result"
        assert report["round2_web"]["failure"] == reason
        assert "did not happen" in reason

    def test_a_round_that_ran_is_not_flagged(self):
        from langgraph_crew_knowledge_base.discovery import _flag_silent_web_round

        report = self._report(queries=["IPCC AR6 synthesis report pdf"])

        assert _flag_silent_web_round(report) == ""
        assert "failure" not in report["round2_web"]

    def test_a_high_confidence_corpus_title_justifies_no_web_round(self):
        from langgraph_crew_knowledge_base.discovery import _flag_silent_web_round

        report = self._report()
        report["round1_existing"]["found"] = [
            {"book_id": "b", "confidence": "high", "title": "Covers it"}
        ]

        assert _flag_silent_web_round(report) == ""
        assert "failure" not in report["round2_web"]

    def test_the_scouts_own_failure_reason_is_kept(self):
        from langgraph_crew_knowledge_base.discovery import _flag_silent_web_round

        report = self._report(failure="unknown tool brave-search___brave_web_search")

        assert "unknown tool" in _flag_silent_web_round(report)
        assert report["round2_web"]["failure"].startswith("unknown tool")

    def test_the_findings_carry_it_to_the_operator(self):
        from langgraph_crew_knowledge_base.discovery import report_as_findings

        report = self._report()
        report["_meta"] = {"web_failure": "round 2 produced no evidence"}
        findings = report_as_findings(report)

        assert findings["web_failure"] == "round 2 produced no evidence"
