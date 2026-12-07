"""
Second step - filtering the xml files to contain only ones with "case report" as the article type in the metadata.
"""

import argparse
from pathlib import Path
import os
import csv
import json
import re
import xml.etree.ElementTree as ET
from typing import Iterator, Optional, List, Tuple

# ============================================================
# CONFIG
# ============================================================

PMC_DIR_PREFIX = "PMC"

INCLUDE_ABSTRACT = True
INCLUDE_BODY = True

# ============================================================
# HELPERS
# ============================================================

_whitespace_re = re.compile(r"\s+")
_pmcid_filename_re = re.compile(r"^(PMC\d+)\.xml$", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return _whitespace_re.sub(" ", text).strip()


def local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def pmcid_from_filename(xml_path: str) -> Optional[str]:
    filename = os.path.basename(xml_path)
    match = _pmcid_filename_re.match(filename)
    if match:
        return match.group(1).upper()
    return None


def iter_all_extracted_xml_files(root_dir: str) -> Iterator[str]:
    """
    Scan every extracted XML file inside every PMC* directory under root_dir.
    Ignore top-level .tar.gz and .csv files.
    """
    for entry in os.scandir(root_dir):
        if entry.is_dir() and entry.name.startswith(PMC_DIR_PREFIX):
            for dirpath, _, filenames in os.walk(entry.path):
                for filename in filenames:
                    if filename.lower().endswith(".xml"):
                        yield os.path.join(dirpath, filename)


def extract_text_from_element(elem: ET.Element) -> str:
    return normalize_text(" ".join(t for t in elem.itertext() if t))


def direct_child(parent: ET.Element, tag_name: str) -> Optional[ET.Element]:
    for child in list(parent):
        if local_tag(child.tag) == tag_name:
            return child
    return None


# ============================================================
# FIGURES / TABLES
# ============================================================

def extract_fig_block(fig_elem: ET.Element) -> Optional[str]:
    label_elem = direct_child(fig_elem, "label")
    caption_elem = direct_child(fig_elem, "caption")

    label = extract_text_from_element(label_elem) if label_elem is not None else "Figure"
    caption = extract_text_from_element(caption_elem) if caption_elem is not None else ""

    if label and caption:
        return f"{label}: {caption}"
    if caption:
        return f"Figure: {caption}"
    if label:
        return label
    return None


def extract_table_matrix(table_elem: Optional[ET.Element]) -> str:
    if table_elem is None:
        return ""

    lines = []

    for tr in table_elem.iter():
        if local_tag(tr.tag) != "tr":
            continue

        row_cells = []
        for cell in list(tr):
            tag = local_tag(cell.tag)
            if tag in {"th", "td"}:
                text = extract_text_from_element(cell)
                if text:
                    row_cells.append(text)

        if row_cells:
            lines.append(" | ".join(row_cells))

    return "\n".join(lines)


def extract_table_block(table_wrap_elem: ET.Element) -> Optional[str]:
    label_elem = direct_child(table_wrap_elem, "label")
    caption_elem = direct_child(table_wrap_elem, "caption")
    table_elem = direct_child(table_wrap_elem, "table")

    label = extract_text_from_element(label_elem) if label_elem is not None else "Table"
    caption = extract_text_from_element(caption_elem) if caption_elem is not None else ""
    matrix = extract_table_matrix(table_elem)

    header = label
    if caption:
        header = f"{label}: {caption}"

    if matrix:
        return f"{header}\n{matrix}"
    return header if header else None


# ============================================================
# CONTENT EXTRACTION
# ============================================================

def extract_paragraph_text_without_embedded_objects(p_elem: ET.Element) -> str:
    """
    Extract paragraph text but exclude text coming from nested <fig> or <table-wrap>.
    This avoids duplicating figure/table caption text inside the paragraph itself.
    """
    parts = []

    if p_elem.text:
        parts.append(p_elem.text)

    for child in list(p_elem):
        tag = local_tag(child.tag)

        if tag in {"fig", "table-wrap"}:
            # Skip embedded figure/table text from the paragraph text
            if child.tail:
                parts.append(child.tail)
            continue

        child_text = extract_text_from_element(child)
        if child_text:
            parts.append(child_text)

        if child.tail:
            parts.append(child.tail)

    return normalize_text(" ".join(parts))


def collect_inline_items(node: ET.Element) -> List[str]:
    """
    Collect paragraph / figure / table content from the direct children of a node,
    preserving order.
    """
    items: List[str] = []

    for child in list(node):
        tag = local_tag(child.tag)

        if tag == "title":
            continue

        if tag == "p":
            paragraph_text = extract_paragraph_text_without_embedded_objects(child)
            if paragraph_text:
                items.append(paragraph_text)

            # Include figures/tables nested inside the paragraph, in order
            for nested in child.iter():
                if nested is child:
                    continue

                nested_tag = local_tag(nested.tag)

                if nested_tag == "fig":
                    fig_block = extract_fig_block(nested)
                    if fig_block:
                        items.append(fig_block)

                elif nested_tag == "table-wrap":
                    table_block = extract_table_block(nested)
                    if table_block:
                        items.append(table_block)

        elif tag == "fig":
            fig_block = extract_fig_block(child)
            if fig_block:
                items.append(fig_block)

        elif tag == "table-wrap":
            table_block = extract_table_block(child)
            if table_block:
                items.append(table_block)

    return items


def build_section_block(sec_elem: ET.Element, parent_titles: List[str]) -> str:
    """
    Build one section block:
      Section title path
      paragraph 1
      paragraph 2
      Fig. 1: ...
      subsection title
      subsection paragraph ...
    """
    title_elem = direct_child(sec_elem, "title")
    current_title = extract_text_from_element(title_elem) if title_elem is not None else ""
    title_path = parent_titles + ([current_title] if current_title else [])

    lines: List[str] = []

    if title_path:
        lines.append(" > ".join(title_path) + ":")

    # direct paragraphs / figures / tables under this section
    inline_items = collect_inline_items(sec_elem)
    for item in inline_items:
        lines.append(item)

    # recurse into subsections
    for child in list(sec_elem):
        if local_tag(child.tag) == "sec":
            sub_block = build_section_block(child, title_path)
            if sub_block:
                lines.append(sub_block)

    return "\n\n".join(line for line in lines if normalize_text(line))


def collect_blocks(parent: ET.Element, root_label: Optional[str] = None) -> List[str]:
    """
    Collect content from abstract/body.
    """
    blocks: List[str] = []

    # direct paragraphs/figures/tables under parent
    direct_items = collect_inline_items(parent)
    if direct_items:
        if root_label:
            block_lines = [f"{root_label}:"] + direct_items
            blocks.append("\n\n".join(block_lines))
        else:
            blocks.append("\n\n".join(direct_items))

    # section blocks
    for child in list(parent):
        if local_tag(child.tag) == "sec":
            parent_titles = [root_label] if root_label else []
            block = build_section_block(child, parent_titles)
            if block:
                blocks.append(block)

    return blocks


# ============================================================
# XML PARSING
# ============================================================

def parse_case_report_xml(xml_path: str) -> Tuple[bool, Optional[dict], Optional[str]]:
    """
    Returns:
      (is_case_report, record_or_none, error_or_none)

    record contains:
      - pmcid
      - article_title
      - content
    """
    try:
        pmcid = pmcid_from_filename(xml_path)
        if not pmcid:
            return False, None, f"Could not parse PMCID from filename: {os.path.basename(xml_path)}"

        tree = ET.parse(xml_path)
        root = tree.getroot()

        article = None
        for elem in root.iter():
            if local_tag(elem.tag) == "article":
                article = elem
                break

        if article is None:
            return False, None, "No <article> element found"

        article_type = article.attrib.get("article-type")
        if article_type != "case-report":
            return False, None, None

        article_title = ""
        abstract_elem = None
        body_elem = None

        for elem in article.iter():
            tag = local_tag(elem.tag)

            if tag == "article-title" and not article_title:
                article_title = extract_text_from_element(elem)

            elif tag == "abstract" and abstract_elem is None:
                if elem.attrib.get("abstract-type") != "author-highlights":
                    abstract_elem = elem

            elif tag == "body" and body_elem is None:
                body_elem = elem

        blocks: List[str] = []

        if INCLUDE_ABSTRACT and abstract_elem is not None:
            blocks.extend(collect_blocks(abstract_elem, root_label="Abstract"))

        if INCLUDE_BODY and body_elem is not None:
            blocks.extend(collect_blocks(body_elem))

        # Deduplicate exact duplicate blocks while preserving order
        seen = set()
        unique_blocks = []
        for block in blocks:
            block_norm = normalize_text(block)
            if block_norm and block_norm not in seen:
                seen.add(block_norm)
                unique_blocks.append(block.strip())

        content = "\n\n".join(unique_blocks)

        if not content:
            return False, None, "No content extracted from abstract/body"

        record = {
            "pmcid": pmcid,
            "article_title": article_title,
            "content": content,
        }
        return True, record, None

    except ET.ParseError as e:
        return False, None, f"XML parse error: {e}"
    except Exception as e:
        return False, None, f"Unexpected error: {e}"


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Extract case-report candidates from PMC XML directories.")
    parser.add_argument("--xml-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    csv_path = args.output_dir / "case_report_candidates.csv"
    jsonl_path = args.output_dir / "case_report_candidates.jsonl"
    total_xml_scanned = 0
    total_case_reports_written = 0
    total_non_case_reports_skipped = 0
    total_failed = 0
    unique_saved_pmcids = set()

    scanned_pmc_dirs = sorted(
        entry.name
        for entry in os.scandir(args.xml_root)
        if entry.is_dir() and entry.name.startswith(PMC_DIR_PREFIX)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 90, flush=True)
    print("Starting case report filtering", flush=True)
    print(f"Root directory: {args.xml_root}", flush=True)
    print("PMC directories found:", flush=True)
    for d in scanned_pmc_dirs:
        print(f"  - {d}", flush=True)
    print("=" * 90, flush=True)

    with open(jsonl_path, "w", encoding="utf-8") as jsonl_f, \
         open(csv_path, "w", newline="", encoding="utf-8") as csv_f:

        writer = csv.DictWriter(
            csv_f,
            fieldnames=["pmcid", "article_title", "content"]
        )
        writer.writeheader()

        for xml_path in iter_all_extracted_xml_files(args.xml_root):
            total_xml_scanned += 1

            if total_xml_scanned <= 5:
                print(f"Parsing: {xml_path}", flush=True)

            if total_xml_scanned % 100 == 0:
                print(
                    f"Scanned: {total_xml_scanned} | "
                    f"Saved: {total_case_reports_written} | "
                    f"Unique PMCIDs: {len(unique_saved_pmcids)} | "
                    f"Skipped: {total_non_case_reports_skipped} | "
                    f"Failed: {total_failed}",
                    flush=True
                )

            is_case_report, record, error = parse_case_report_xml(xml_path)

            if error is not None:
                total_failed += 1
                print(f"Failed: {xml_path}", flush=True)
                print(f"   Reason: {error}", flush=True)
                continue

            if not is_case_report:
                total_non_case_reports_skipped += 1
                continue

            jsonl_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.writerow(record)

            total_case_reports_written += 1
            unique_saved_pmcids.add(record["pmcid"])

            if total_case_reports_written <= 5:
                print(f"Found case report: {record['pmcid']}", flush=True)

            if total_case_reports_written % 500 == 0:
                print(
                    f"{total_case_reports_written} case reports written | "
                    f"Unique PMCIDs saved: {len(unique_saved_pmcids)}",
                    flush=True
                )

    print("\n" + "=" * 90, flush=True)
    print("DONE", flush=True)
    print(f"PMC directories scanned:               {len(scanned_pmc_dirs)}", flush=True)
    print(f"Total XML files scanned:              {total_xml_scanned}", flush=True)
    print(f"Case-report records written:         {total_case_reports_written}", flush=True)
    print(f"Unique PMCIDs saved:                 {len(unique_saved_pmcids)}", flush=True)
    print(f"Non-case-report XMLs skipped:        {total_non_case_reports_skipped}", flush=True)
    print(f"Files failed to parse:               {total_failed}", flush=True)
    print(f"JSONL saved to:                      {jsonl_path}", flush=True)
    print(f"CSV saved to:                        {csv_path}", flush=True)
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
