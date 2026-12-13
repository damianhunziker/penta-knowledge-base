# Knowledge Base

**How to call:** `knowledge_base___*` are **plugin tools and are not bound** —
run every call as
`tool_registry___system_request(tool_name="knowledge_base___<tool>", arguments={...})`.
The quick-start snippets below show the inner tool and its positional arguments
in order.

Use the knowledge base for domain knowledge, reference material, and training memory.

## Quick Start

```
# Search corpus
tool_registry___system_request(tool_name="knowledge_base___search",
                              arguments={"query": "systems thinking"})

# Read section
tool_registry___system_request(tool_name="knowledge_base___read",
                              arguments={"kb_ref": "knowledge_base:academic/meadows-2008/ch3#s:1.2"})

# Ingest from vault — the licence is REQUIRED, or the call is refused
tool_registry___system_request(tool_name="knowledge_base___ingest_from_root",
                              arguments={"root_ref": "project-vault:Knowledge/book.md",
                                         "corpus": "academic",
                                         "license": "CC-BY-4.0",
                                         "license_url": "https://example.org/the-licence"})
```

An ingest with no verified licence is **refused** (`status: "refused"`,
`reason: "licence-gate"`) and writes nothing. The refusal names the two ways
forward: pass `license` + `license_url`, or ask the human and pass the
`approval_id` from `approve_install`. Do not retry it unchanged.

## kb_ref Grammar

```
knowledge_base:corpus/book-id                    # book (every section, in order)
knowledge_base:corpus/book-id/chapter            # every section under a heading prefix
knowledge_base:corpus/book-id#s:section          # one section
```

`read` returns the REAL text Qdrant holds, section by section in document order,
each with its exact `kb_ref` above the text — copy a ref, never compose one.
`before=` / `after=` add neighbouring sections; `budget_tokens` defaults to
`KNOWLEDGE_READ_BUDGET_TOKENS` (4000) and every cut is reported ("read stopped
at the N-token budget: 13 of 17 section(s) returned"). A `read` that cannot
fetch says why (store unreachable / book not indexed / section not part of the
book + the sections that do exist) — it never answers with a placeholder.

## Tools

| Tool | Action |
|------|--------|
| `search` | Query corpus (ranked passages, one invitation line each) |
| `read` | Full text of a section / chapter / book from Qdrant |
| `list` | Browse by corpus/tier |
| `recommend_titles` | Get suggestions by topic |
| `approve_install` | Ask a human to approve installing one document (policy-gated) |
| `ingest_from_root` | Add MD/PDF from vault — **needs a verified licence** |
| `fetch_document` | Download a document from an allowlisted host (not an install) |
| `assign_to_agent` | Give agent access to titles (store only) |
| `grant_access` | Give access AND declare it at the chosen scope |
| `access_matrix` | Show who may read what, and at which scope |

## Managing the corpus

`python plugins/knowledge-base/scripts/knowledge_manager.py` (or `/knowledge` in
the chat) lists bases and books, flags books that hold only metadata or bullets
instead of real text, shows every agent binding per scope, and shows how the
bindings differ per customer/project. It assigns and removes bindings through
the same store the tools use.

## Ingestion

Markdown with frontmatter:
```yaml
---
title: Book Title
authors: [Author]
tier: foundational
categories: [topic]
---

# Content...
```

PDF/EPUB: converted to text (Docling when installed, PyMuPDF otherwise) and
indexed **synchronously** — the tool's answer is the final result (status,
chunks, book_id). There is no background queue: poll `chunk_status` and you get
`unknown`.

A scanned PDF without a text layer fails loudly (needs OCR first). A book whose
chunks are frontmatter or bullets is a summary, not the book — ingest the PDF.

## Assignment and access scope

An assignment is "this agent always has these titles in scope". It is stored
with a **scope**, because a title given to an agent in one project must not
silently follow that agent into every other project.

It is also the **retrieval gate**: every injection (cold at task start, mid-run,
and the mid-run memory-fusion pass) searches only inside the titles the running
agent is bound to. An agent with no binding is injected **nothing**, and the
reason is reported — the corpus is never searched unfiltered as a fallback. So a
grant written under a wrong agent id stays invisible: if an agent receives no
passages, check the id it actually runs under (`/knowledge agent <id>`), not the
one you meant to write.

| scope | who gets it | declared in |
|-------|-------------|-------------|
| `project` (default) | one project | `<project>/agents/<agent>.md` |
| `client` | every project of one customer | `<customer>/agents/<agent>.md` |
| `deployment` | every customer | `custom/agents/<agent>.md` |

A run sees `deployment` ∪ its customer ∪ its project. Narrow never leaks wide.

Decide the scope BEFORE granting: ask who should get the title. The safe
default is `project`. `client` and `deployment` affect other scopes than the
one you are in, so they need an explicit instruction —
`authorized_by="user"` (or `"planner"`) plus `authorization_note` — otherwise
ask the human first.

```
# project only (default)
tool_registry___system_request(tool_name="knowledge_base___grant_access",
    arguments={"agent_id": "project_manager_agent", "scope": "project",
               "titles": ["meadows-2008"]})

# whole customer — only when the user ordered it
tool_registry___system_request(tool_name="knowledge_base___grant_access",
    arguments={"agent_id": "project_manager_agent", "scope": "client",
               "titles": ["meadows-2008"], "authorized_by": "user",
               "authorization_note": "User: all Acme projects use this book"})

# every customer — only when the user ordered it
tool_registry___system_request(tool_name="knowledge_base___grant_access",
    arguments={"agent_id": "project_manager_agent", "scope": "deployment",
               "titles": ["meadows-2008"], "authorized_by": "user",
               "authorization_note": "User: make it generally available"})
```

`grant_access` writes both halves of the decision: the store row (what the
agent may read now) and the manifest at that level (the durable declaration).
The manifest merge keeps a hand-written description, body and other
`x-penta` keys — it only touches `knowledge_base`.

`access_matrix` is the same table, read: every grant per agent, per scope, the
database path and where each scope is declared on disk.

`assign_to_agent` still works and writes only the store row.

Agent YAML:
```yaml
x-penta:
  knowledge_base:
    titles: ["meadows-2008"]
    categories: ["systems-thinking"]
```

## Discovery

Planner sets `requires_knowledge_discovery: true` → discovery node runs.

One scout, two rounds, one JSON report: it searches the corpus, researches the
gap on the web, then installs and assigns. An unclear licence is settled through
the install policy (`approve_install` is refused → `ask_human` → the released
call returns a one-shot `approval_id` → the install redeems it).

Whatever the scout leaves unsettled the run asks the operator itself, after the
scout answers (`langgraph_crew_knowledge_base/decisions.py`) — the same routine,
one question per candidate. `ja` installs and assigns; `nein`, no answer or a
HITL timeout installs nothing and stays in `needs_decision` with the answer that
was given.

**The candidates the scout found but did not install are installed between the
runs**, from the report alone: an allowlisted licence plus the URL that states it
is fetched and chunked without a question (`license_authority: allowlist`), and
anything unclear goes to the human. That is the step that used to be missing —
discovery reported twelve papers, handed the task on, and the corpus stayed
empty.

A candidate may only be left out with a `reason_code` under
`round3_installed.skipped` — `duplicate`, `paywalled`, `wrong_document`,
`out_of_scope`. Free text never disables one: "the worker will find it on the web"
is how twelve papers became an empty corpus.

## Fetching a document from the internet

A web candidate is downloaded before it is decided, so the question is about a
file the install can actually use:

```python
tool_registry___system_request(tool_name="knowledge_base___fetch_document",
                              arguments={"url": "https://arxiv.org/pdf/1706.03762",
                                         "title": "Attention Is All You Need"})
# → {"status": "downloaded",
#    "root_ref": "project-vault:Knowledge/_incoming/Attention-...-bdfaa68d89.pdf",
#    "sha256": "...", "next_step": "..."}
```

Then install that `root_ref` exactly like any vault file. A download is **not**
an install: the file lands in `Knowledge/_incoming/` and the licence gate still
decides. It is not free-form egress either — only hosts on the operator's
allowlist (`policies/knowledge-fetch.yaml`) are fetched, https and ports 80/443
only, no credentials, and loopback/link-local/metadata addresses are refused
whatever the list says. A refused host names the file to edit; the model cannot
widen its own reach.