# Knowledge Base Plugin (penta-knowledge-base)

A shared knowledge corpus for PENTA with hierarchical chunking, BGE-M3 embeddings,
reasoning-driven injection, single-invitation rendering, MCP tools, and knowledge
discovery node.

## Installation

```bash
pip install -e ./plugins/knowledge-base
```

## What it provides

- **Provider kind**: `knowledge_base` and `knowledge_discovery`
- **Core seam**: `app/core/knowledge_seam.py`
- **MCP Tools**: search, read, chunk, assign
- **Discovery Node**: knowledge_discovery for the executor loop

## Key design decisions

1. **ONE invitation line per chunk** — the read tool offers broader resolutions
2. **Reasoning-driven injection** — late, delta-only, budget-capped
3. **BGE-M3 hybrid** — dense + sparse from one model
4. **Docling for PDF/EPUB** — proper heading hierarchy, tables, OCR
5. **Background chunking** — fire-and-forget document processing
6. **Agent assignment** — titles as "training memory" for agents

## Root syntax

```
knowledge_base:academic/meadows-2008/ch3#s:1.2
```

## Rendering contract

```
[kb:academic/meadows-2008/ch3#s:1.2 · p.118–119 · tier=foundational · score 0.81]
Meadows, D. H., *Thinking in Systems* (2008), "ch3.1.2"

> …chunk text…

↳ read section   knowledge_base___read(kb_ref="knowledge_base:academic/meadows-2008/ch3#s:1.2")
```

After `read()` is called, the response offers chapter/book/neighbours.

## Tools

| Tool | Purpose |
|------|---------|
| `knowledge_base___search` | Search the corpus by query |
| `knowledge_base___read` | Read a section/chapter/book by kb_ref |
| `knowledge_base___list` | List books by corpus/tier/category |
| `knowledge_base___describe` | Get details on a specific book |
| `knowledge_base___recommend_titles` | Get recommendations by topic |
| `knowledge_base___chunk_document` | Chunk a PDF/EPUB (needs a verified licence) |
| `knowledge_base___chunk_status` | Check chunking job status |
| `knowledge_base___approve_install` | Ask a human to approve an install (policy-gated) |
| `knowledge_base___assign_to_agent` | Assign titles to an agent |
| `knowledge_base___list_assignments` | List agent→title mappings |
| `knowledge_base___discover_files` | Find files in vault roots |
| `knowledge_base___ingest_from_root` | Ingest MD/PDF from vault |
| `knowledge_base___fetch_document` | Download a document from an allowlisted host into the vault (not an install) |
| `knowledge_base___ingest_directory` | Batch ingest directory |
| `knowledge_base___list_vault_knowledge` | Find Knowledge/ files |

## Fetching a document from the internet

Discovery can bring a document in, because a licence question about a file
nobody can read is not a decision:

```python
knowledge_base___fetch_document(
    "https://arxiv.org/pdf/1706.03762", title="Attention Is All You Need",
)
# → {"status": "downloaded",
#    "root_ref": "project-vault:Knowledge/_incoming/Attention-...-bdfaa68d89.pdf",
#    "sha256": "bdfaa68d…", "bytes": 2215244, "kind": "pdf",
#    "next_step": "downloaded, not installed — chunk it with …"}
```

That `root_ref` is then an ordinary vault file: `chunk_document` /
`ingest_from_root` with a licence, or `approve_install` → `ask_human` → token.
A download **is not an install** — nothing is indexed until the licence gate
accepts it.

The fetch is egress, so the control is an operator allowlist
(`policies/knowledge-fetch.yaml`, empty = fail closed) plus the address rules
from the API provider guard: https and ports 80/443 only, no credentials, and
loopback/link-local/metadata addresses refused whatever the list says. A landing
page, an HTML page behind a `.pdf` URL, a body over `max_bytes` (64 MiB) or a
document type this pipeline cannot read is refused with the reason — never
written half-way (a `.part` file is removed).

The allowlist names open-access publishers and public-domain libraries
(arXiv, Europe PMC, PLOS, Frontiers, SpringerOpen, BioMed Central, Project
Gutenberg, Internet Archive, WHO/UN/World Bank/OECD/EU/IPCC, `*.gov`). Extending
it is an operator edit; the model cannot widen its own reach.

`Knowledge/_incoming/` is a landing zone, not a shelf: install what you keep and
delete the rest (a file name carries the content hash, so re-fetching the same
document is the same file). Nothing prunes it automatically, and a batch ingest
refuses to sweep it into a folder-wide licence.

## File Ingestion

Ingest markdown and PDF files from vault roots. **The licence is part of the
call**: an ingest without a verified licence (plus the URL that states it) is
refused and writes nothing.

```python
# Discover files
knowledge_base___discover_files("project-vault:Knowledge", pattern="**/*.md")

# Ingest single file (MD with frontmatter) — licence is required
knowledge_base___ingest_from_root(
    "project-vault:Knowledge/book.md", "academic",
    license="CC-BY-4.0", license_url="https://example.org/the-licence",
)

# Batch ingest a licensed collection (one licence for the folder)
knowledge_base___ingest_directory(
    "project-vault", "Knowledge", "academic",
    license="CC-BY-4.0", license_url="https://example.org/the-licence",
)

# Find all knowledge files
knowledge_base___list_vault_knowledge("project-vault")
```

A file with no verified licence comes back `status: "refused"` and is counted
under `refused` in the batch payload — never silently skipped. For an unclear
licence, ask the human and take the token:

```python
knowledge_base___approve_install(
    source="project-vault:Knowledge/book.pdf", title="…",
    license="CC-BY-4.0", license_url="…", reason="…",
)  # → {"approval_id": "human:…"}  (the policy asks the human to confirm)
```

**Markdown frontmatter support:**
```yaml
---
title: Systems Thinking Guide
authors: [Donella Meadows]
tier: foundational
categories: [systems-thinking]
tags: [leverage-points]
license: CC-BY-4.0
license_url: https://example.org/the-licence
---

# Content...
```

## Discovery

One step: **knowledge_scout** does both rounds in a single pass and returns one
JSON report.

1. **Round 1 — the corpus** it already has: several phrasings, German and
   English, then the gap that remains.
2. **Round 2 — the internet**, for exactly that gap, gated on a verified
   licence.
3. **Round 3 — install and assign**: `chunk_document` and `assign_to_agent` at
   `project` (default), `client` or `custom`.

**Round 2 is mandatory unless round 1 found a `confidence: high` title** that
covers the task, and the queries it ran are part of the report. The old wording
("only for the gaps") let a scout that found one weak hit skip the research —
that is the case the web round exists for.

### Only one kind of tool is callable by name

An agent binds the registry's own tools (`tool_registry___*`) and nothing else —
every plugin tool and every MCP tool is executed through a dispatcher
(`AgentsDb._drop_dispatcher_tools`). The scout prompt therefore says
`tool_registry___system_request(tool_name="knowledge_base___search", …)` and
`tool_registry___mcp_request(tool_name="brave-search___brave_web_search", …)`.

It used to say `brave_web_search(query)`. That name is not bound, and the
runtime's repair path ignores names without `___`, so the call failed with a bare
"tool not found" and the round was reported as `0 candidate(s)` — a web round
that never happened, looking exactly like an internet with nothing on it. The
corpus tools *are* registered, so those calls were repaired to the dispatcher and
round 1 worked: the asymmetry is what made the bug invisible. A round that leaves
no evidence (no query, no candidate, no high-confidence title) is now recorded as
`round2_web.failure` and shown on the console line.

## The run settles what the scout left open

### First: the scout asks, in the run

An unclear licence is settled **in the run**, through the policy that already
guards installs (`policies/knowledge-install.yaml`):

1. the scout calls `approve_install` — the policy refuses it (`enforce: ask`) and
   remembers that exact call;
2. the scout asks the human once with `workspace___ask_human`, naming the
   document, the licence it suspects and where it looked;
3. a `ja` releases that call, which returns a one-shot `approval_id`;
4. the scout installs with that token.

A `nein` or no answer leaves the decision **open**: it is reported in
`needs_decision`, counted on the discovery console line
(`⚠️ N decision(s) awaiting a human`) and in the closing summary, and the worker
is told not to install it itself. A HITL *timeout* never counts as approval.

### Second: the run asks what the scout did not

The scout is an LLM and can run out of turns, so "the scout asks" cannot be the
only way a question reaches a human. After the scout answers, the run puts every
decision that is still unasked to the operator itself
(`langgraph_crew_knowledge_base/decisions.py`) — one question per candidate, with
the title, the source, the licence and where it was looked for. It is the same
routine, not a second gate:

**And before that: it installs what the scout found and did not install.**
A report full of papers that answer the task and an empty corpus was the handoff
defect — discovery "researched" and then passed the task on, and the worker
(correctly) installed nothing. Now every candidate in `round2_web.candidates` that
the report does not show as installed is handled between the runs, from the
report alone:

* **allowlisted licence + the URL that states it** → fetched
  (`knowledge_base___fetch_document`) and chunked through the ordinary gate, with
  `license_authority: allowlist`. No question: nothing is left to decide.
* **anything else** (unknown licence, no URL, a licence not on the allowlist) →
  the open-decision path below, which asks the human.

The console line then says `✅ N installed from the web before the worker`, the
summary says it in a sentence, and the worker is told the documents are in the
corpus. A candidate whose host is not on the fetch allowlist is reported with the
reason instead (`asked: false`) — asking a human about a document the run could
not download either would be noise.

The only way the scout can keep a candidate out is a **`reason_code`** under
`round3_installed.skipped` — `duplicate`, `paywalled`, `wrong_document` or
`out_of_scope` — and the count is printed (`⏭️ N rejected by the scout (reason
given)`). Free text does not disable a candidate, because the report that
motivated this work said:

> "Installing papers into the corpus would duplicate what the worker will already
> access via web search."

That is a sentence, not a disqualifier, and it is how a run reported twelve
papers and installed none.

```
approvals.record_pending()   the exact call a "yes" releases
ask_human                     the operator, with the full context
approvals.is_approved()       the released call, and only that one
approvals.issue()             a one-shot token bound to the document
ingest_from_root(approval_id) the one write path redeems it
```

A `ja` therefore installs *and assigns* the document, and it disappears from
`needs_decision`. A `nein`, no answer or a timeout keeps it open with the answer
that was actually given (`asked: true`), so the list in the handoff always means
"a human was asked and did not settle this" — never "nobody noticed".
A candidate that exists only as a URL is asked about too, but it is not
installed: the report says the file still has to be placed in the vault
(`project-vault:Knowledge/`), because discovery has no download step and
pretending otherwise would be a silent fallback.

The report (`round1_existing`, `round2_web`, `round3_installed`,
`answer_for_worker`) is injected into the worker prompt.

## Agent assignment (YAML)

```yaml
x-penta:
  knowledge_base:
    titles: ["meadows-2008"]
    categories: ["systems-thinking"]
    tags: ["foundational"]
    auto_discovery: true
```

## Planner integration

The planner can set per-task:
- `requires_knowledge_discovery: true`
- `assigned_titles: ["meadows-2008"]`
- `assigned_categories: ["systems-thinking"]`
- `knowledge_chunks: 5` — how many chunks this task gets at start

## Injection (plugin-owned configuration)

Two moments inject knowledge. Both are tuned in the plugin's own
`plugin.env` — copy `plugin.env.example` and edit it:

```bash
cp plugins/knowledge-base/plugin.env.example plugins/knowledge-base/plugin.env
```

Precedence: **process environment > `plugin.env` > `plugin.env.example` > default**.

| Variable | Default | Meaning |
|---|---|---|
| `KNOWLEDGE_INJECT_AFTER_TOOLS` | `13` | Inject a block after this many tool calls. `0` disables mid-run injection. |
| `KNOWLEDGE_INJECT_CHUNKS` | `3` | Chunks per mid-run block. |
| `KNOWLEDGE_TASK_CHUNKS` | `3` | Chunks when a task starts (cold injection). |
| `KNOWLEDGE_INJECT_MAX_PER_RUN` | `6` | Safety cap on mid-run injections per agent run. |
| `KNOWLEDGE_INJECT_MIN_SCORE` | `0.35` | Retrieval score below which a chunk is dropped. |
| `KNOWLEDGE_INJECT_BUDGET_TOKENS` | `900` | Token ceiling for one block. |
| `DISABLE_KNOWLEDGE_DISCOVERY` | `false` | Switch knowledge discovery off entirely. |

A per-task `knowledge_chunks` overrides `KNOWLEDGE_TASK_CHUNKS` for that task.

**Mid-run** (`pre_model` hook, `injection.py`): runs before every LLM call, so
it counts completed tool turns. After `KNOWLEDGE_INJECT_AFTER_TOOLS` turns it
appends a block to `llm_input_messages` — never to `messages`, so it does not
repeat in later turns. Chunks already injected in the run are skipped, and the
counter restarts after each injection.

**Task start** (knowledge discovery node): the count comes from the task's
`knowledge_chunks` when set, otherwise from `KNOWLEDGE_TASK_CHUNKS`. The
executor injects the result into the worker prompt exactly like the
tool-researcher report.

A malformed value never breaks a run — it logs a warning and falls back to the
default.

## Status

**Phase 0 + D1 complete**: Plugin skeleton, root, seam, renderer, tools, node, workflow, agents.
**Injection complete**: environment-driven mid-run + task-start injection.
