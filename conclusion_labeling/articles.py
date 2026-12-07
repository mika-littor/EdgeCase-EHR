"""Preserve all JATS text and original section paths for report extraction."""

import collections
from hashlib import sha256
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from judges.pipeline.ledger import data_rows

ATOMIC = {
    "p",
    "title",
    "article-title",
    "subtitle",
    "alt-title",
    "td",
    "th",
    "label",
    "mixed-citation",
    "element-citation",
    "disp-formula",
}


STRUCTURAL = {"p", "sec", "table", "table-wrap", "fig", "list", "boxed-text"}


CONCLUSION = re.compile(r"\bconclu(?:sion[s]?|ding\s+remarks)\b", re.I)


DISCUSSION = re.compile(r"\bdiscussion\b", re.I)


def norm(value: str) -> str:
    return " ".join(value.split())


def compact(value: str) -> str:
    return re.sub(r"\s+", "", value)


def extract(root: ET.Element) -> tuple[list[dict], list[dict]]:
    # Strip namespaces only in the parsed view. Original XML bytes are preserved.
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1]
    blocks: list[dict] = []
    headings: list[dict] = []

    def add(
        text: str | None, node: ET.Element, xpath: str, zone: str, section: list[str]
    ) -> None:
        text = norm(text or "")
        if text:
            blocks.append(
                {
                    "block_id": f"B{len(blocks) + 1:05d}",
                    "zone": zone,
                    "section_path": section,
                    "xml_path": xpath,
                    "xml_element": node.tag,
                    "text": text,
                }
            )

    def walk(node: ET.Element, xpath: str, zone: str, section: list[str]) -> None:
        tag = node.tag
        if tag == "front":
            zone, section = "front_matter", ["Front matter"]
        elif tag in {"abstract", "trans-abstract"}:
            zone = "abstract" if tag == "abstract" else "translated_abstract"
            section = ["Abstract" if tag == "abstract" else "Translated abstract"]
        elif tag == "body":
            zone, section = "body", ["Body"]
        elif tag == "back":
            zone, section = "back_matter", ["Back matter"]
        elif tag == "ref-list":
            zone, section = "references", section + ["References"]
        elif tag == "floats-group":
            zone, section = "floating_material", ["Floating material"]
        elif tag in {"sub-article", "response"}:
            zone, section = "additional_article_content", [tag]
        if tag == "sec":
            title_node = node.find("title")
            title = (
                norm("".join(title_node.itertext())) if title_node is not None else ""
            )
            title = (
                title or node.get("sec-type") or node.get("id") or "Untitled section"
            )
            section = section + [title]
            headings.append(
                {
                    "title": title,
                    "zone": zone,
                    "xml_path": xpath,
                    "sec_type": node.get("sec-type"),
                }
            )
        elif tag in {"fig", "table-wrap", "boxed-text", "supplementary-material"}:
            section = section + [f"{tag} {node.get('id', '')}".strip()]

        descendants = list(node.iter())[1:] if tag in ATOMIC else []
        if tag in ATOMIC and not any(child.tag in STRUCTURAL for child in descendants):
            add("".join(node.itertext()), node, xpath, zone, section)
            return
        add(node.text, node, xpath, zone, section)
        counts: collections.Counter = collections.Counter()
        for child in node:
            counts[child.tag] += 1
            child_path = f"{xpath}/{child.tag}[{counts[child.tag]}]"
            walk(child, child_path, zone, section)
            add(child.tail, node, xpath + "/tail-after-" + child.tag, zone, section)

    walk(root, "/article[1]", "article_metadata", ["Article metadata"])
    # Every XML text character is retained, modulo whitespace. This includes all
    # front/body/back text, tables, captions, references, and embedded supplements.
    if compact("".join(root.itertext())) != compact("".join(b["text"] for b in blocks)):
        raise ValueError("XML-to-block text conservation failed")
    return blocks, headings


def normalize_articles(manifest, xml_root, output, cohort=None):
    selected = None
    if cohort is not None:
        selected = {
            row["pmcid"]: row.get("case_report_title") or row.get("title")
            for row in data_rows(cohort)
        }
    seen = set()
    for row in data_rows(manifest):
        pmcid = row["pmcid"]
        if selected is not None and pmcid not in selected:
            continue
        if pmcid in seen or not re.fullmatch(r"PMC[0-9]+", pmcid):
            raise ValueError(f"Duplicate or invalid PMCID: {pmcid}")
        path = xml_root / row["xml_path"]
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if row.get("xml_sha256") and row["xml_sha256"] != digest:
            raise ValueError(f"Source XML hash mismatch: {pmcid}")
        tree = ET.fromstring(raw)
        blocks, headings = extract(tree)
        ids = {
            norm("".join(node.itertext()))
            for node in tree.findall("./front/article-meta/article-id")
            if node.get("pub-id-type") == "pmcid"
        }
        if pmcid not in ids or not any(block["zone"] == "body" for block in blocks):
            raise ValueError(f"Cannot verify article identity or body: {pmcid}")
        node = tree.find("./front/article-meta/title-group/article-title")
        title = (
            row.get("title")
            or row.get("article_title")
            or (selected.get(pmcid) if selected is not None else None)
            or (norm("".join(node.itertext())) if node is not None else "")
        )
        flags = []
        if not any(block["zone"] == "abstract" for block in blocks):
            flags.append("no_abstract_text_in_xml")
        if not any(CONCLUSION.search(heading["title"]) for heading in headings):
            flags.append(
                "no_explicit_conclusion_heading; inspect_discussion_and_learning_points"
            )
        if not any(DISCUSSION.search(heading["title"]) for heading in headings):
            flags.append("no_explicit_discussion_heading")
        article = {
            "pmcid": pmcid,
            "title": title,
            "publication_interval": [
                row.get("publication_lower") or row["earliest_publication_lower"],
                row.get("publication_upper") or row["earliest_publication_upper"],
            ],
            "xml_sha256": digest,
            "content_flags": flags,
            "section_headings": headings,
            "blocks": blocks,
        }
        output.mkdir(parents=True, exist_ok=True)
        target = output / (pmcid + ".article.json")
        data = (json.dumps(article, ensure_ascii=False, indent=2) + "\n").encode()
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Existing article differs: {target.name}")
        target.write_bytes(data)
        seen.add(pmcid)
    if not seen or (selected is not None and seen != selected.keys()):
        raise ValueError("The XML manifest did not cover the selected cohort.")
    return len(seen)
