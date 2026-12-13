#!/usr/bin/env python3
"""The deposited XML is the article; the conversion must not lose it silently.

A PMC PDF link answers with an HTML challenge page, while the deposited JATS XML
behind it is the whole article. Converting it is not a formality: an article that
"installed" as three paragraphs is worse than one that was refused, because the
corpus then holds a book that looks present and is not.

So the converter is tested on the things that decide whether the text survives:
sections, the abstract, paragraphs, and the refusal of a body that carries no
prose.
"""

import pytest

from langgraph_crew_knowledge_base import jats as J

PROSE = "This paragraph carries the actual scientific content. " * 8

ARTICLE = f"""<?xml version="1.0" encoding="UTF-8"?>
<article article-type="research-article">
  <front>
    <journal-meta><journal-title>Advanced Materials</journal-title></journal-meta>
    <article-meta>
      <title-group><article-title>Ionic computing in nanochannels</article-title></title-group>
      <abstract><p>An abstract sentence.</p><p>A second abstract sentence.</p></abstract>
    </article-meta>
  </front>
  <body>
    <sec><title>Introduction</title><p>{PROSE}</p></sec>
    <sec><title>Results</title>
      <p>{PROSE}</p>
      <sec><title>A subsection</title><p>{PROSE}</p></sec>
      <table-wrap><table>
        <tr><th>a</th><th>b</th></tr>
        <tr><td>1</td><td>2</td></tr>
      </table></table-wrap>
    </sec>
    <sec><title>Discussion</title><p>{PROSE}</p></sec>
  </body>
  <back><ref-list><ref><mixed-citation>Reference one</mixed-citation></ref></ref-list></back>
</article>
""".encode("utf-8")


class TestTheArticleSurvives:
    def test_the_title_becomes_the_h1(self):
        info, error = J.jats_to_markdown(ARTICLE)

        assert error == ""
        assert info["markdown"].startswith("# Ionic computing in nanochannels")

    def test_the_abstract_is_kept(self):
        info, _ = J.jats_to_markdown(ARTICLE)

        assert "## Abstract" in info["markdown"]
        assert "An abstract sentence." in info["markdown"]
        assert "A second abstract sentence." in info["markdown"]

    def test_every_section_becomes_a_heading(self):
        info, _ = J.jats_to_markdown(ARTICLE)
        markdown = info["markdown"]

        assert "## Introduction" in markdown
        assert "## Results" in markdown
        assert "### A subsection" in markdown
        assert "## Discussion" in markdown

    def test_the_prose_is_all_there(self):
        info, _ = J.jats_to_markdown(ARTICLE)
        # Four prose paragraphs (intro, results, subsection, discussion), each
        # one kept whole — the phrase repeats inside a paragraph by design.
        paragraphs = [
            p for p in info["markdown"].split("\n\n")
            if "actual scientific content" in p
        ]
        assert len(paragraphs) == 4
        assert all(p.count("actual scientific content") == 8 for p in paragraphs)

    def test_tables_are_flattened_not_dropped(self):
        info, _ = J.jats_to_markdown(ARTICLE)

        assert "a | b" in info["markdown"]
        assert "1 | 2" in info["markdown"]

    def test_the_reference_list_is_not_body_text(self):
        info, _ = J.jats_to_markdown(ARTICLE)

        assert "Reference one" not in info["markdown"]

    def test_the_metadata_block_is_not_body_text(self):
        info, _ = J.jats_to_markdown(ARTICLE)

        assert "Advanced Materials" not in info["markdown"]


class TestAnEmptyArticleIsRefused:
    def test_a_body_with_no_prose_is_a_failure(self):
        """A challenge page converted to nothing must not become a book."""
        empty = (
            b"<article><front><article-meta>"
            b"<title-group><article-title>X</article-title></title-group>"
            b"</article-meta></front><body></body></article>"
        )
        info, error = J.jats_to_markdown(empty)

        assert info == {}
        assert "no usable body" in error

    def test_broken_xml_is_a_failure_not_an_empty_paper(self):
        info, error = J.jats_to_markdown(b"<article><body><p>half a pa")

        assert info == {}
        assert "not valid XML" in error

    def test_a_not_xml_at_all_payload_is_a_failure(self):
        info, error = J.jats_to_markdown(b"<!DOCTYPE html><html>challenge</html>")

        assert info == {}
        assert error

    def test_the_abstract_alone_is_not_a_document(self):
        only_abstract = (
            b"<article><front><article-meta><abstract><p>short</p></abstract>"
            b"</article-meta></front><body></body></article>"
        )
        info, error = J.jats_to_markdown(only_abstract)

        assert info == {}
        assert "no usable body" in error
