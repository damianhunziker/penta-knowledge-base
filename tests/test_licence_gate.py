#!/usr/bin/env python3
"""The licence gate: an unknown licence reaches a HUMAN, not a worker prompt.

What this pins
--------------
``AGENTS.md`` always said *"License-first for chunking. Never chunk without a
verified license. Unknown = ask the user."* Before this gate the rule lived only
in the scout's prompt: ``ingest_from_root`` took no licence argument, so nothing
was enforced and nothing was recorded. And a licence the scout could not verify
did not reach a human at all — discovery put it in ``needs_decision`` and the
executor rendered that list into the *worker's* prompt, so the run continued
without the books (a real run reported "1 corpus title(s) · 0 web candidate(s) ·
0 assignment(s)" while four decisions were open).

These tests cover the two halves of the policy, mirroring
``policies/mcp-install.yaml``:

* the **decision** (``knowledge_base___approve_install``) is a tool call whose
  policy rule is ``enforce: ask``, so it is refused until a human answered
  ``ask_human`` for that exact call;
* the **install** (the one write path) accepts only an allowlisted licence with
  a licence URL, or a token issued by that decision.
"""

import json
import sys
from pathlib import Path

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PLUGIN_ROOT.parent.parent
for path in (str(PLUGIN_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

pytest.importorskip("langgraph_crew_knowledge_base")

from langgraph_crew_knowledge_base import licences  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_approvals():
    """Every test starts with an empty approval store."""
    from app.core.policies import approvals

    approvals.reset()
    yield
    approvals.reset()


@pytest.fixture
def policy():
    return licences.load_install_policy()


# ---------------------------------------------------------------------------
# Licence matching
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "value",
    [
        "CC-BY-4.0",
        "cc by 4.0",
        "CC-BY-SA 3.0",
        "CC-BY-SA-4.0",
        "CC0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "Public Domain",
        "pddl",
    ],
)
def test_allowed_licences_are_verified(value, policy):
    assert licences.is_verified(value, policy.verified_licences), value


@pytest.mark.parametrize(
    "value",
    [
        "CC-BY-NC-4.0",   # non-commercial is NOT the cc-by family
        "CC-BY-ND-4.0",   # no-derivatives either
        "CC-BY-SA-NC-4.0",
        "All rights reserved",
        "proprietary",
        "unknown",
        "for personal use only",
        "",
        None,
    ],
)
def test_other_licences_are_not_verified(value, policy):
    assert not licences.is_verified(value, policy.verified_licences), value


def test_policy_file_is_actually_read(policy):
    """A missing/ignored policy file must not look like a policy that says this."""
    assert policy.origin == "policy", (
        f"install policy not read from {licences.POLICY_FILE}"
    )


def test_env_override_replaces_the_allowlist(monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_VERIFIED_LICENCES", "CC-BY-4.0")
    policy = licences.load_install_policy()
    assert policy.origin == "env"
    assert licences.is_verified("CC-BY-4.0", policy.verified_licences)
    assert not licences.is_verified("MIT", policy.verified_licences)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def test_verified_licence_with_url_installs_without_a_human():
    decision = licences.require_install_authority(
        "project-vault:Knowledge/paper.pdf",
        license="CC-BY-4.0",
        license_url="https://arxiv.org/abs/1234",
    )
    assert decision["ok"] is True
    assert decision["authority"] == "allowlist"


def test_verified_licence_without_a_url_needs_a_human(policy):
    """A claim with no URL cannot be checked later, so it is not trusted."""
    decision = licences.require_install_authority(
        "project-vault:Knowledge/paper.pdf",
        license="CC-BY-4.0",
        license_url="",
    )
    assert policy.require_license_url is True
    assert decision["ok"] is False
    assert decision["authority"] == ""


def test_unknown_licence_needs_a_human():
    decision = licences.require_install_authority(
        "https://example.org/paper.pdf",
        license="unknown",
    )
    assert decision["ok"] is False
    assert "licence" in decision["reason"].lower()


def test_token_issued_for_this_document_is_accepted():
    token, error = licences.issue_install_approval(
        "https://example.org/paper.pdf",
        license="CC-BY-4.0",
        title="A Paper",
        reason="fills the gap",
    )
    assert error == "" and token

    decision = licences.require_install_authority(
        "https://example.org/paper.pdf",
        license="CC-BY-4.0",
        approval_id=token,
    )
    assert decision["ok"] is True
    assert decision["authority"] == "human-approval"
    assert decision["receipt"]["approved_title"] == "A Paper"


def test_token_is_bound_to_one_document():
    """An approval for one document must not install another."""
    token, _ = licences.issue_install_approval(
        "https://example.org/a.pdf", license="CC-BY-4.0"
    )
    decision = licences.require_install_authority(
        "https://example.org/b.pdf",
        license="CC-BY-4.0",
        approval_id=token,
    )
    assert decision["ok"] is False


def test_token_cannot_be_redeemed_twice():
    token, _ = licences.issue_install_approval(
        "https://example.org/a.pdf", license="CC-BY-4.0"
    )
    first = licences.require_install_authority(
        "https://example.org/a.pdf", license="", approval_id=token
    )
    assert first["ok"] is True
    # max_uses is 5 by policy, so exhaust it and then expect a refusal.
    for _ in range(10):
        licences.require_install_authority(
            "https://example.org/a.pdf", license="", approval_id=token
        )
    again = licences.require_install_authority(
        "https://example.org/a.pdf", license="", approval_id=token
    )
    assert again["ok"] is False


def test_a_fabricated_token_is_refused():
    decision = licences.require_install_authority(
        "https://example.org/a.pdf",
        license="",
        approval_id="human:made-up-token",
    )
    assert decision["ok"] is False


def test_refusal_names_the_next_call():
    decision = licences.require_install_authority(
        "https://example.org/a.pdf", license="unknown"
    )
    payload = licences.refusal_payload("https://example.org/a.pdf", decision)
    assert payload["status"] == "refused"
    assert "knowledge_base___approve_install" in payload["message"]
    assert "approve_install" in payload["message"]


# ---------------------------------------------------------------------------
# Subject canonicalisation
# ---------------------------------------------------------------------------

def test_a_vault_root_ref_is_its_own_subject():
    assert (
        licences.approval_subject("project-vault:Knowledge/x.pdf")
        == "project-vault:Knowledge/x.pdf"
    )


def test_a_local_path_is_resolved(tmp_path):
    target = tmp_path / "x.pdf"
    target.write_text("hello")
    assert licences.approval_subject(str(target)) == str(Path(target).resolve())
    # The same file reached by another spelling is the same approval.
    assert licences.approval_subject(str(tmp_path / "." / "x.pdf")) == str(
        Path(target).resolve()
    )


# ---------------------------------------------------------------------------
# The tool contract
# ---------------------------------------------------------------------------

def test_approve_install_issues_a_token_for_the_exact_source():
    from langgraph_crew_knowledge_base.tools import knowledge_base___approve_install

    payload = json.loads(
        knowledge_base___approve_install(
            source="https://example.org/paper.pdf",
            title="A Paper",
            license="CC-BY-4.0",
            license_url="https://example.org/licence",
            reason="the corpus does not cover this",
        )
    )
    assert payload["status"] == "approved"
    assert payload["approval_id"].startswith(f"{licences.TOKEN_KIND}:")
    assert "chunk_document" in payload["next"]


def test_approve_install_without_a_source_is_refused():
    from langgraph_crew_knowledge_base.tools import knowledge_base___approve_install

    payload = json.loads(knowledge_base___approve_install(source=""))
    assert payload["status"] == "error"


def test_chunk_document_is_refused_without_a_licence(tmp_path, monkeypatch):
    """The write path itself refuses — a second entry point cannot skip it."""
    doc = tmp_path / "paper.md"
    doc.write_text("# A Paper\n\nSome text.\n")

    from langgraph_crew_knowledge_base import ingest

    payload = json.loads(
        ingest.knowledge_base___ingest_from_root(str(doc), corpus="test")
    )
    assert payload["status"] == "refused"
    assert payload["reason"] == "licence-gate"
    assert "approve_install" in payload["message"]


def test_frontmatter_can_carry_the_licence(tmp_path):
    """A markdown document states its own terms; no separate argument needed."""
    doc = tmp_path / "paper.md"
    doc.write_text(
        "---\ntitle: A Paper\nlicense: CC-BY-4.0\n"
        "license_url: https://example.org/licence\n---\n\n# A Paper\n\nText.\n"
    )
    decision = licences.require_install_authority(
        str(doc),
        license="CC-BY-4.0",
        license_url="https://example.org/licence",
    )
    assert decision["ok"] is True


def test_the_ingest_path_reads_the_frontmatter_and_records_the_licence(
    tmp_path, monkeypatch
):
    """End to end: the gate reads frontmatter, then the chunks carry it.

    The indexing itself is stubbed (Qdrant is not part of this test); what is
    pinned is that the licence the gate accepted is the one written onto the
    document, with the authority that accepted it.
    """
    from langgraph_crew_knowledge_base import ingest, indexer, raw_store

    doc = tmp_path / "paper.md"
    doc.write_text(
        "---\ntitle: A Paper\nlicense: CC-BY-4.0\n"
        "license_url: https://example.org/licence\n---\n\n# A Paper\n\nText.\n"
    )

    captured = {}

    def fake_index(client, path, **kwargs):
        captured.update(kwargs)
        return {"status": "indexed", "chunks": 3, "sections": 1}

    monkeypatch.setattr(indexer, "index_markdown", fake_index)
    monkeypatch.setattr(
        "langgraph_crew_knowledge_base.tools._qdrant", lambda: object()
    )
    monkeypatch.setattr(
        raw_store, "store_document", lambda *a, **kw: {"raw_ref": "knowledge-raw:x"}
    )

    payload = json.loads(
        ingest.knowledge_base___ingest_from_root(str(doc), corpus="probe")
    )

    assert payload["status"] == "indexed"
    assert payload["license"] == "CC-BY-4.0"
    assert payload["license_url"] == "https://example.org/licence"
    assert payload["license_authority"] == "allowlist"
    # The same terms reach the chunks, so a citation can state them later.
    assert captured["license"] == "CC-BY-4.0"
    assert captured["license_authority"] == "allowlist"


def test_frontmatter_without_a_licence_url_is_refused(tmp_path):
    """A claim the document cannot substantiate is not trusted."""
    from langgraph_crew_knowledge_base import ingest

    doc = tmp_path / "paper.md"
    doc.write_text("---\ntitle: A Paper\nlicense: CC-BY-4.0\n---\n\n# A Paper\n")

    payload = json.loads(
        ingest.knowledge_base___ingest_from_root(str(doc), corpus="probe")
    )
    assert payload["status"] == "refused"
    assert payload["license"] == "CC-BY-4.0"
    assert payload["license_url"] == ""


# ---------------------------------------------------------------------------
# The policy wiring (HITL)
# ---------------------------------------------------------------------------

def test_policy_blocks_approve_install_until_a_human_answers():
    """The whole point: approving an install is a human decision.

    Drives the real wrapper from ``app.core.policies.dsl`` — the same hook the
    plugin host registers at bootstrap — so this cannot pass with the rule
    merely present in YAML but wired to nothing.
    """
    from app.core.policies import approvals
    from app.core.policies.dsl import make_tool_wrapper, compile_rule
    from app.core.spec.loader import build_catalog
    from app.core.spec.models import PolicyManifest

    catalog = build_catalog()
    rule = None
    for entry in catalog.policies.values():
        if isinstance(entry.manifest, PolicyManifest):
            for candidate in entry.manifest.rules:
                if candidate.id == "kb-install-approval-tool":
                    rule = candidate
    assert rule is not None, "kb-install-approval-tool is not in the spec catalog"

    wrapper = make_tool_wrapper(compile_rule(rule))

    # ---- call 1: no approval yet → blocked, and the call is remembered ----
    calls = []

    def _handler(request):
        calls.append(request)
        return "TOKEN"

    class _Request:
        name = "knowledge_base___approve_install"
        args = {"source": "https://example.org/paper.pdf", "title": "A Paper"}
        approved = False

        class tool_call:
            id = "call-1"
            name = "knowledge_base___approve_install"
            args = {"source": "https://example.org/paper.pdf"}

    first = wrapper(_Request(), _handler)
    assert calls == [], "the handler must not run before a human approves"
    assert "⛔" in first.content
    assert "ask_human" in first.content
    assert approvals.latest_pending() is not None

    # ---- a "ja" from the human releases exactly that call ----
    approved_tool = approvals.maybe_approve_from_answer("ja, CC-BY-4.0")
    assert approved_tool == "knowledge_base___approve_install"

    second = wrapper(_Request(), _handler)
    assert second == "TOKEN", "the approved call must run on retry"
    assert len(calls) == 1
    assert approvals.latest_pending() is None


def test_policy_does_not_approve_on_a_no():
    from app.core.policies import approvals
    from app.core.policies.dsl import make_tool_wrapper, compile_rule
    from app.core.spec.loader import build_catalog
    from app.core.spec.models import PolicyManifest

    catalog = build_catalog()
    for entry in catalog.policies.values():
        if isinstance(entry.manifest, PolicyManifest):
            for candidate in entry.manifest.rules:
                if candidate.id == "kb-install-approval-tool":
                    rule = candidate
    wrapper = make_tool_wrapper(compile_rule(rule))

    class _Request:
        name = "knowledge_base___approve_install"
        args = {"source": "https://example.org/paper.pdf"}
        approved = False

        class tool_call:
            id = "call-2"
            name = "knowledge_base___approve_install"
            args = {"source": "https://example.org/paper.pdf"}

    wrapper(_Request(), lambda request: "TOKEN")
    assert approvals.maybe_approve_from_answer("nein") is None
    again = wrapper(_Request(), lambda request: "TOKEN")
    assert again != "TOKEN", "a 'nein' must leave the call blocked"
