#!/usr/bin/env python3
"""``knowledge_base___read`` must return the corpus text, not a placeholder.

The bug this pins (observed live): knowledge discovery wrote a markdown
reference, chunked it into 17 sections, the search found them — and the read
the discovery recommended returned

    [Content from PHP Migration Reference … would appear here...]
    The real implementation will fetch chunks from Qdrant.

Nothing had gone wrong with writing or chunking. ``knowledge_base___read`` was
a stub with a ``# TODO: Implement actual retrieval from Qdrant`` above it: it
checked that the book existed in the catalog and then printed that sentence. So
the one call that turns "a book is indexed" into "here is what it says" answered
with a lie that looked like an empty document.

These tests run against a fake Qdrant (the real payload shape) so they hold
without a corpus.
"""

import pytest

from langgraph_crew_knowledge_base import tools as T

BOOK = "php-book"
CORPUS = "developer"


def _payload(section, heading, text, index, corpus=CORPUS, book=BOOK):
    return {
        "book_id": book,
        "corpus": corpus,
        "title": "PHP Migration Reference",
        "authors": ["PHP Documentation Group"],
        "year": 2024,
        "tier": "standard",
        "section_path": section,
        "heading": heading,
        "text": text,
        "chunk_index": index,
        "page_from": None,
        "page_to": None,
        "kb_ref": f"knowledge_base:{corpus}/{book}#s:{section}",
    }


#: Two chunks share ``b.removed-7-0`` — a section split at a paragraph boundary
#: is ONE section when read, and the point order is deliberately not the
#: document order.
POINTS = [
    _payload("b.removed-8-0", "Removed in PHP 8.0", "each() and create_function() were removed.", 3),
    _payload("b.intro", "Introduction", "This reference lists the removals per version.", 0),
    _payload("b.removed-7-0", "Removed in PHP 7.0", "PART-ONE ext/mysql was removed.", 1),
    _payload("b.removed-7-0", "Removed in PHP 7.0", "PART-TWO ereg was removed.", 2),
    _payload("b.notes", "Notes", "Suhosin does not support PHP 7.", 4),
    _payload("b.long", "A long section", "Lorem ipsum dolor sit amet. " * 60, 5),
    _payload("other.intro", "Other", "another book", 0, corpus="other", book="other-book"),
]


class _Point:
    def __init__(self, payload):
        self.payload = payload


class _FakeClient:
    """Just enough Qdrant to serve ``scroll`` with a payload filter."""

    def __init__(self, points):
        self.points = [_Point(p) for p in points]
        self.calls = []

    def scroll(self, collection, limit, offset=None, scroll_filter=None, with_payload=True):
        conditions = []
        for condition in getattr(scroll_filter, "must", []) or []:
            conditions.append((condition.key, condition.match.value))
        hits = [
            point
            for point in self.points
            if all((point.payload or {}).get(key) == value for key, value in conditions)
        ]
        start = int(offset or 0)
        page = hits[start : start + limit]
        following = start + limit if start + limit < len(hits) else None
        self.calls.append({"offset": offset, "page": len(page)})
        return page, following


@pytest.fixture
def corpus(monkeypatch):
    client = _FakeClient(POINTS)
    monkeypatch.setattr(T, "_qdrant", lambda: client)
    monkeypatch.setattr(
        T, "kb_status", lambda: {"ready": True, "reason": "", "chunks": len(POINTS)}
    )
    return client


class TestTheReportedBug:
    def test_a_book_read_returns_its_chunks(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}")
        assert "ext/mysql was removed" in out
        assert "create_function() were removed" in out

    def test_no_placeholder_survives(self, corpus):
        for ref in (
            f"knowledge_base:{CORPUS}/{BOOK}",
            f"knowledge_base:{CORPUS}/{BOOK}#s:b.removed-7-0",
        ):
            out = T.knowledge_base___read(ref)
            assert "would appear here" not in out
            assert "placeholder" not in out.lower()
            assert "real implementation" not in out

    def test_the_section_split_in_two_is_one_section(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}#s:b.removed-7-0")
        assert "PART-ONE" in out and "PART-TWO" in out
        assert out.count("## Removed in PHP 7.0") == 1


class TestShape:
    def test_chunks_are_returned_in_document_order(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}")
        positions = [
            out.index("This reference lists"),
            out.index("PART-ONE"),
            out.index("PART-TWO"),
            out.index("each() and create_function"),
            out.index("Suhosin does not"),
        ]
        assert positions == sorted(positions)

    def test_each_section_carries_its_exact_ref(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}#s:b.removed-8-0")
        assert f"knowledge_base:{CORPUS}/{BOOK}#s:b.removed-8-0" in out

    def test_a_book_read_offers_no_broken_invitation(self, corpus):
        """The old renderer offered `book_id=`/`around=`, which the tool lacks."""
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}#s:b.notes")
        assert "book_id=" not in out
        assert "around=" not in out
        assert f'kb_ref="knowledge_base:{CORPUS}/{BOOK}"' in out

    def test_a_heading_with_children_is_read_with_them(self, corpus):
        """`…/php-book/b` names the h1: that is the whole book, not its title line."""
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}/b")
        assert "This reference lists" in out
        assert "Suhosin does not support" in out


class TestNeighbours:
    def test_before_and_after_widen_the_block(self, corpus):
        out = T.knowledge_base___read(
            f"knowledge_base:{CORPUS}/{BOOK}#s:b.removed-7-0", before=1, after=1
        )
        assert "This reference lists" in out      # intro (before)
        assert "ext/mysql was removed" in out     # itself
        assert "each() and create_function" in out  # 8.0 (after)
        assert "Suhosin does not support" not in out

    def test_a_leaf_without_neighbours_is_alone(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}#s:b.notes")
        assert "Suhosin does not support" in out
        assert "ext/mysql" not in out


class TestBudget:
    def test_truncation_names_what_is_missing(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}", budget_tokens=120)
        assert "[read stopped at the 120-token budget" in out
        assert "still unread" in out
        assert "Suhosin does not support" not in out

    def test_a_single_section_too_large_is_cut_and_says_so(self, corpus):
        out = T.knowledge_base___read(
            f"knowledge_base:{CORPUS}/{BOOK}#s:b.long", budget_tokens=100
        )
        assert "shortened at the token budget" in out
        assert "Lorem ipsum" in out, "the cut must still return real text"
        assert out.count("Lorem ipsum") < 60, "the long section was not cut"

    def test_a_generous_budget_returns_everything(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}", budget_tokens=4000)
        assert "read stopped" not in out
        assert "Suhosin does not support" in out


class TestHonestFailures:
    def test_unknown_book_is_named_as_not_indexed(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/nope")
        assert "Book not indexed" in out
        assert "nope" in out
        assert "would appear here" not in out

    def test_the_wrong_corpus_is_found_and_the_correction_is_visible(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:academic/{BOOK}")
        assert "ext/mysql was removed" in out
        assert "NOTE:" in out and "academic" in out and CORPUS in out

    def test_an_unreachable_store_explains_itself(self, monkeypatch):
        monkeypatch.setattr(T, "_qdrant", lambda: None)
        monkeypatch.setattr(
            T, "kb_status", lambda: {"ready": False, "reason": "Qdrant unreachable", "chunks": 0}
        )
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}")
        assert "not readable" in out
        assert "Qdrant unreachable" in out
        assert "Book not indexed" not in out, "unreachable must not read as 'missing'"

    def test_an_unknown_section_lists_what_exists(self, corpus):
        out = T.knowledge_base___read(f"knowledge_base:{CORPUS}/{BOOK}#s:b.nope")
        assert "is not part of" in out
        assert "b.removed-7-0" in out

    def test_a_malformed_ref_is_rejected_with_the_grammar(self):
        out = T.knowledge_base___read("php-book")
        assert "Invalid kb_ref" in out
        assert "knowledge_base:<corpus>/<book_id>" in out
