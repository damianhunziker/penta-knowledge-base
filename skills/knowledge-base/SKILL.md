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
gap on the web, then installs and assigns.

**Discovery does not ask.** The run is unattended — a question nobody answers
installs nothing, and asking a customer about a licence is asking the wrong
person anyway. The uncertainty is resolved by the *source*, not by a human:

- **The licence comes from the register.** A DOI is resolved through OpenAlex,
  which reports `open_access.is_oa`, `oa_status` and the licence the depositor
  registered. A scout's `"license": "CC-BY-4.0"` is a claim; in one real report
  two papers claiming CC-BY were `cc-by-nc` and one was closed. The gate uses the
  register, and records `license_authority: openalex` per chunk.
- **Anything the gate will not take is recorded, not asked**: `needs_decision`
  with `asked: false`, the licence the source states, and the reason. The console
  reports the two counts separately (`⚠️ N waiting for a human` vs
  `⛔ N not installed`).
- `approve_install` → `ask_human` → one-shot `approval_id` still exists for a
  **person at a prompt** (operator, interactive session). It is not part of a
  discovery run. `install.ask_human: true` in `policies/knowledge-install.yaml`
  turns the question back on for such a caller.

Whatever the scout leaves uninstalled is installed **between the runs**, from the
report alone: the candidate is fetched, the licence is resolved, the file is
chunked, and the book is assigned to the agent at **project** scope. That is the
step that used to be missing — discovery reported twelve papers, handed the task
on, and the corpus stayed empty.

A candidate may only be left out with a `reason_code` under
`round3_installed.skipped` — `duplicate`, `paywalled`, `wrong_document`,
`out_of_scope`. Free text never disables one: "the worker will find it on the web"
is how twelve papers became an empty corpus.

## Fetching a document from the internet

A web candidate is downloaded before it is decided, so the question is about a
file the install can actually use:

```python
tool_registry___system_request(tool_name="knowledge_base___fetch_document",
                              arguments={"url": "https://doi.org/10.1073/pnas.2320242121",
                                         "title": "Attention Is All You Need"})
# → {"status": "downloaded", "kind": "pdf|text",
#    "root_ref": "project-vault:Knowledge/_incoming/Attention-...-bdfaa68d89.pdf",
#    "license": "cc-by", "license_url": "https://creativecommons.org/licenses/by/4.0/",
#    "license_authority": "openalex", "doi": "10.1073/…", "next_step": "..."}
```

**A DOI is the best input.** It is not a document — `doi.org` answers with the
publisher's landing page, and that is often a 403 or a browser challenge. The
fetch resolves it and tries, in this order:

1. every open-access PDF the register knows (`locations[].pdf_url`,
   `best_oa_location`);
2. the deposited full text (`europepmc.org` REST, JATS XML → markdown) — the
   answer when the PMC PDF link serves a challenge page;
3. the operator's crawler (`crawl4ai`, `fetch.crawl4ai` in the policy) for a page
   only a browser can read. The allowlist still applies, before the crawl *and*
   to the URL the crawler ends on.

Only a PDF or a real markdown body is stored; a challenge page, a 403 and an
empty render are named refusals, each with its host. `is_oa: false` is refused
outright: there is no legal copy to take.

Then install that `root_ref` exactly like any vault file, passing the `license` +
`license_url` the fetch returned. A download is **not** an install: the file
lands in `Knowledge/_incoming/` and the licence gate still decides. It is not free-form egress either — only hosts on the operator's
allowlist (`policies/knowledge-fetch.yaml`) are fetched, https and ports 80/443
only, no credentials, and loopback/link-local/metadata addresses are refused
whatever the list says. A refused host names the file to edit; the model cannot
widen its own reach.