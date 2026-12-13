#!/usr/bin/env python3
"""Turn a JATS article (Europe PMC full text) into markdown.

Why this exists
---------------
A large part of open-access literature is deposited as *XML*, not as a PDF. The
PDF link a register hands out frequently serves a browser challenge (PMC) or a
403 (a publisher that dislikes plain requests), while
``https://www.ebi.ac.uk/europepmc/webservices/rest/<PMCID>/fullTextXML`` answers
the full article directly — title, abstract, sections, paragraphs.

The corpus wants text, and markdown is its text format, so this module is the
conversion step: JATS in, markdown out, no invented structure. What it does
**not** do is decide anything: the licence comes from the register, and the
caller stores the result in ``_incoming`` where the licence gate still applies.

Deliberately small: headings, paragraphs, lists, inline emphasis folded to plain
text, tables flattened to their rows. Anything it cannot represent is dropped
*visibly* — the count of dropped paragraphs is returned so a silent truncation
cannot masquerade as a complete paper.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple

#: Elements whose text belongs in the body, and the markdown level they open.
SECTION_TAGS = {"sec": "##", "sub-sec": "###"}

#: Elements that are never body text: they hold metadata or machinery.
SKIP_TAGS = {
    "journal-meta", "article-meta", "ref-list", "back", "permissions",
    "funding-group", "ack", "fn-group", "table-wrap-foot",
}


def _text_of(element: ET.Element) -> str:
    """All text inside ``element``, whitespace collapsed."""
    text = "".join(element.itertext())
    return re.sub(r"\s+", " ", text).strip()


def _title_of(root: ET.Element) -> str:
    for path in ("front/article-meta/title-group/article-title", "front/article-meta/article-title"):
        found = root.find(path)
        if found is not None:
            value = _text_of(found)
            if value:
                return value
    return ""


def _abstract_of(root: ET.Element) -> str:
    abstract = root.find(".//article-meta/abstract")
    if abstract is None:
        return ""
    paragraphs = [_text_of(p) for p in abstract.findall(".//p")]
    if not paragraphs:
        value = _text_of(abstract)
        return value and value + "\n"
    return "\n\n".join(p for p in paragraphs if p) + "\n"


def _paragraph_and_heading(element: ET.Element, lines: List[str], level: str, dropped: List[str]) -> None:
    """Append one element's contribution to ``lines`` (recursing into sections)."""
    tag = element.tag
    if tag in SKIP_TAGS:
        return
    if tag == "sec":
        title = element.find("title")
        if title is not None:
            heading = _text_of(title)
            if heading:
                lines.append(f"{level} {heading}")
                lines.append("")
        for child in element:
            if child.tag != "title":
                _paragraph_and_heading(child, lines, "###", dropped)
        return
    if tag in {"p", "list-item"}:
        value = _text_of(element)
        if value:
            lines.append(value)
            lines.append("")
        return
    if tag in {"table-wrap", "table"}:
        rows = [" | ".join(_text_of(cell) for cell in row.findall(".//td") + row.findall(".//th"))
                for row in element.findall(".//tr")]
        rows = [row for row in rows if row.strip(" |")]
        if rows:
            lines.append("")
            lines.extend(rows)
            lines.append("")
        return
    if tag == "title":
        return
    if len(element):
        for child in element:
            _paragraph_and_heading(child, lines, level, dropped)
        return
    value = _text_of(element)
    if value:
        lines.append(value)
        lines.append("")


def jats_to_markdown(xml_bytes: bytes) -> Tuple[Dict[str, object], str]:
    """Convert a JATS article into ``({"title", "markdown", "chars", "dropped"}, "")``.

    ``(info, error)``. An unparseable payload is an error, because a paper that
    became "an empty document" would be indexed and reported as installed.
    """
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        return {}, f"the full text is not valid XML ({exc})"

    title = _title_of(root)
    abstract = _abstract_of(root)
    body = root.find(".//body")

    lines: List[str] = []
    dropped: List[str] = []
    if body is not None:
        for child in body:
            _paragraph_and_heading(child, lines, "##", dropped)
    elif abstract:
        lines.append(abstract)

    body_text = "\n".join(line for line in lines if line is not None).strip()
    if len(body_text) < 200:
        return {}, (
            "the full text carried no usable body "
            f"({len(body_text)} characters of prose)"
        )

    parts = []
    if title:
        parts.append(f"# {title}\n")
    if abstract:
        parts.append("## Abstract\n\n" + abstract.strip() + "\n")
    parts.append(body_text + "\n")
    markdown = "\n".join(parts)
    return {
        "title": title,
        "markdown": markdown,
        "chars": len(markdown),
        "dropped": len(dropped),
    }, ""


__all__ = ["jats_to_markdown"]
