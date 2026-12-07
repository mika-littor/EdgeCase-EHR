"""
Fourth step in the pipeline

Pipeline: Combine case reports with LLM responses and extract clean case content.

Steps:
1. Load case candidates (pmcid, title, content)
2. Load batch LLM responses. Each response content is a JSON object
   ({"reasoning", "patient_count", "label"}); extract the 0/1 label (and keep
   the raw content_response plus reasoning / patient_count for inspection).
3. Merge them into:
   - cases_candidates_response (FULL content, untouched)
4. Filter only rows with label == 1
5. Clean the content to keep ONLY the clinical case narrative
6. Save:
   - filtered_cases (cleaned)
   - filtered_cases_removed_by_cleaning (debug)

------------------------------------------------------------
IMPORTANT CLEANING LOGIC
------------------------------------------------------------

The cleaning process tries to isolate ONLY the clinical case narrative
from a full scientific paper.

It does this in THREE main stages:

1) REMOVE CONTENT BEFORE CASE (FRONT TRIMMING)
   ------------------------------------------------
   Implemented inside: clean_case_content()

   We scan for the FIRST occurrence of:
       - Background
       - Introduction
       - Abstract

   Then we CUT everything BEFORE that point.

   Why:
   Papers often contain titles, metadata, or journal headers
   before real content starts.

   Code location:
       # ----- trim front -----

2) REMOVE CONTENT AFTER CASE (END TRIMMING)
   ------------------------------------------------
   Also inside: clean_case_content()

   We scan for the FIRST occurrence of:
       - Discussion
       - Conclusion(s)
       - References
       - Acknowledgments
       - Funding
       - Ethics
       - Disclosures

   Then we CUT everything FROM that point onward.

   Why:
   These sections are NOT part of the case narrative.

   Code location:
       # ----- trim end -----

3) REMOVE NON-CASE SECTIONS (SECTION FILTERING)
   ------------------------------------------------
   After trimming, we split content into sections based on headings.

   Then we REMOVE sections like:
       - Abstract
       - Introduction
       - Background
       - Discussion
       - Conclusion
       - References
       - Ethics, funding, etc.

   Code location:
       is_excluded_heading()

------------------------------------------------------------
HIERARCHICAL HEADINGS ("A > B > C")
------------------------------------------------------------

Some papers use hierarchical titles like:

    Background > Case presentation
    Introduction > Case narrative
    Abstract > Methods

Key rule:

    ONLY the LAST part of the hierarchy is used for filtering

Example:
    "Background > Case presentation"
        → treated as: "case presentation" (KEPT)

    "Abstract > Case presentation"
        → treated as: Abstract (REMOVED)

Why:
    The parent (Background/Introduction) is often misleading.
    The real meaning is in the LAST segment.

Implementation:
    split_heading_path()
    get_heading_first_part()
    get_heading_last_part()

Used in:
    is_excluded_heading()
    classify_heading()

------------------------------------------------------------
EDGE CASE HANDLING
------------------------------------------------------------

If cleaning removes everything:
    → the row is saved into:
        filtered_cases_removed_by_cleaning

This allows debugging of:
    - bad heading detection
    - unusual journal formatting
    - missing case structure

------------------------------------------------------------
FINAL OUTPUTS
------------------------------------------------------------

1. cases_candidates_response
   - FULL content (no cleaning)

2. filtered_cases
   - ONLY rows with content_response == 1
   - CLEANED case content

3. filtered_cases_removed_by_cleaning
   - Rows where cleaning removed everything
   - Used for debugging

"""

import argparse
import re
import json
import pandas as pd
from pathlib import Path

EXCLUDED_HEADING_PATTERNS = [
    r"^abstract\b",

    r"^introduction\b",
    r"^intro\b",
    r"^background\b",

    r"^discussion\b",
    r"^discussions\b",
    r"^observation\b",
    r"^observations\b",
    r"^lesson\b",
    r"^lessons\b",

    r"^conclusion\b",
    r"^conclusions\b",
    r"^concluding remark\b",
    r"^concluding remarks\b",
    r"^discussion and conclusion\b",
    r"^discussion and conclusions\b",

    r"^reference\b",
    r"^references\b",
    r"^bibliography\b",

    r"^acknowledg(e)?ment\b",
    r"^acknowledg(e)?ments\b",

    r"^funding\b",
    r"^funding source\b",
    r"^funding sources\b",
    r"^financial support\b",

    r"^ethic\b",
    r"^ethics\b",
    r"^ethics statement\b",
    r"^statement of ethics\b",
    r"^ethical approval\b",
    r"^informed consent\b",
    r"^consent\b",

    r"^disclosure\b",
    r"^disclosures\b",
    r"^author disclosure\b",
    r"^author disclosures\b",
    r"^conflict of interest\b",
    r"^conflicts of interest\b",
    r"^conflict of interest statement\b",
    r"^competing interest\b",
    r"^competing interests\b",
    r"^declaration of competing interest\b",
    r"^declaration of competing interests\b",

    r"^take-home message\b",
    r"^take-home messages\b",
    r"^take home message\b",
    r"^take home messages\b",
    r"^visual summary\b",
    r"^highlights\b",
    r"^key clinical question\b",
    r"^clinical approach\b",

    r"^author contribution\b",
    r"^author contributions\b",
    r"^credit authorship contribution statement\b",
    r"^supplemental information\b",
    r"^supplementary information\b",
    r"^supplementary material\b",
    r"^supplementary materials\b",
    r"^care guideline adherence\b",
    r"^patient consent\b",
    r"^correspondence\b",
]

BOUNDARY_HINTS = [
    "abstract",
    "background",
    "introduction",
    "discussion",
    "discussion and conclusion",
    "discussion and conclusions",
    "conclusion",
    "conclusions",
    "references",
    "reference",
    "acknowledgments",
    "acknowledgements",
    "funding",
    "ethics",
    "disclosures",

    "case summary",
    "case presentation",
    "case narrative",
    "case report",
    "presentation of case",
    "illustrative case",
    "history of presentation",
    "past medical history",
    "medical past history",
    "differential diagnosis",
    "diagnostic assessment",
    "diagnosis",
    "investigations",
    "laboratory findings",
    "physical examination",
    "management",
    "treatment",
    "therapeutic interventions",
    "procedures and surgeries",
    "surgical planning",
    "reconstruction surgery",
    "post-surgical evaluation",
    "prenatal care",
    "pregnancy outcome",
    "timeline and clinical course",
    "clinical course",
    "outcome and follow-up",
    "follow-up and outcomes",
    "follow-up",
    "patient information",
    "patient perspective",
    "what would you do",
    "what we did and why",
    "strengths and limitations",
]


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported file type: {path}")


def normalize_pmcid(value):
    if pd.isna(value):
        return None
    value = str(value).strip().upper()
    match = re.search(r"(PMC\d+)", value)
    return match.group(1) if match else value


def extract_pmcid_from_custom_id(custom_id):
    if pd.isna(custom_id):
        return None

    text = str(custom_id).strip()

    match = re.search(r"pmcid_(PMC\d+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    match = re.search(r"(PMC\d+)", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()

    return None


def parse_possible_json(value):
    if isinstance(value, dict):
        return value

    if pd.isna(value):
        return None

    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None

        try:
            return json.loads(value)
        except Exception:
            pass

        try:
            import ast
            parsed = ast.literal_eval(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return None


def extract_response_content(resp):
    parsed = parse_possible_json(resp)
    if parsed is None:
        return None

    try:
        return parsed["body"]["choices"][0]["message"]["content"]
    except Exception:
        return None


def strip_code_fence(text) -> str:
    """Remove a leading/trailing ``` fence (optionally ```json) if present."""
    value = str(text).strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    return value


def extract_label_and_fields(content):
    """
    Parse the assistant content into (label, patient_count, reasoning).

    The filter prompt now returns a JSON object:
        {"reasoning": "...", "patient_count": <int>, "label": 0 or 1}

    Older prompt versions returned just "0" / "1". Both shapes (and a stray
    ```json fence) are handled here. `label` is returned as the string "0"/"1"
    (or None if it cannot be determined); patient_count and reasoning are None
    when unavailable.
    """
    if content is None:
        return None, None, None

    value = strip_code_fence(content)
    if not value:
        return None, None, None

    # Older prompt versions answered with a bare 0/1.
    if value in {"0", "1"}:
        return value, None, None

    parsed = parse_possible_json(value)
    if isinstance(parsed, dict):
        raw_label = parsed.get("label")
        label = str(raw_label).strip() if raw_label is not None else ""
        if label not in {"0", "1"}:
            match = re.search(r"[01]", label)
            label = match.group(0) if match else None
        return label, parsed.get("patient_count"), parsed.get("reasoning")

    # Last resort: pull a standalone 0/1 out of the text.
    match = re.search(r"\b[01]\b", value)
    return (match.group(0) if match else None), None, None


def save_jsonl(df: pd.DataFrame, path: Path):
    with open(path, "w", encoding="utf-8") as f:
        for record in df.to_dict(orient="records"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_heading_text(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"^[\s\W\d_]+", "", text)
    text = re.sub(r"[:\-\s>]+$", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def split_heading_path(heading: str):
    return [
        normalize_heading_text(part)
        for part in str(heading).split(">")
        if normalize_heading_text(part)
    ]


def get_heading_first_part(heading: str) -> str:
    parts = split_heading_path(heading)
    return parts[0] if parts else ""


def get_heading_last_part(heading: str) -> str:
    parts = split_heading_path(heading)
    return parts[-1] if parts else ""


def is_excluded_heading(heading: str) -> bool:
    """
    Decide whether a section should be removed.

    RULES:
    - If heading starts with "Abstract" → ALWAYS remove
    - Otherwise:
        Only the LAST part of a hierarchical heading is checked

    Examples:
        "Abstract > Case presentation" → REMOVED
        "Background > Case presentation" → KEPT
        "Introduction > Prenatal care" → KEPT
        "Discussion > Summary" → REMOVED

    This prevents losing case content embedded under Background/Introduction.
    """
    parts = split_heading_path(heading)
    if not parts:
        return False

    first_part = parts[0]
    last_part = parts[-1]

    # Always exclude anything in the Abstract hierarchy
    if re.match(r"^abstract\b", first_part, flags=re.IGNORECASE):
        return True

    # For nested headings outside abstract, only the LAST part decides exclusion
    for pattern in EXCLUDED_HEADING_PATTERNS:
        if re.match(pattern, last_part, flags=re.IGNORECASE):
            return True

    return False


def is_probable_heading(line: str) -> bool:
    """
    Heuristic heading detector used only to split content into sections.

    This function does NOT decide whether a section is kept or removed.
    It only tries to detect likely heading lines so the article can be
    split into sections.

    Signals used:
    - the line contains ">"
    - the line ends with ":"
    - the normalized line starts with a known boundary hint
    - very short title-like lines without sentence-ending punctuation
    """
    s = str(line).strip()
    if not s:
        return False

    if len(s) > 220:
        return False

    normalized = normalize_heading_text(s)

    if ">" in s:
        return True

    if s.endswith(":"):
        return True

    if any(normalized.startswith(hint) for hint in BOUNDARY_HINTS):
        return True

    words = s.split()
    if 1 <= len(words) <= 8 and not re.search(r"[.!?]$", s):
        return True

    return False


def classify_heading(line: str):
    """
    Classify headings into categories used for trimming.

    IMPORTANT:
    - For hierarchical headings ("A > B"):
        → ONLY B is used for classification
    - EXCEPTION:
        If A == Abstract → treated as Abstract

    Used for:
        - front trimming (Background/Introduction/Abstract)
        - end trimming (Discussion/Conclusion/etc.)
    """
    s = str(line).strip()
    if not is_probable_heading(s):
        return None

    first_part = get_heading_first_part(s)
    last_part = get_heading_last_part(s)

    if not last_part:
        return None

    # Any Abstract hierarchy is abstract
    if re.match(r"^abstract\b", first_part, flags=re.IGNORECASE):
        return "abstract"

    # For everything else, use only the LAST part
    part = last_part

    # start anchors
    if re.match(r"^background\b", part, flags=re.IGNORECASE):
        return "background"
    if re.match(r"^introduction\b", part, flags=re.IGNORECASE):
        return "introduction"

    # end anchors
    if re.match(r"^discussion\b", part, flags=re.IGNORECASE):
        return "discussion"
    if re.match(r"^discussions\b", part, flags=re.IGNORECASE):
        return "discussion"
    if re.match(r"^discussion and conclusion\b", part, flags=re.IGNORECASE):
        return "discussion"
    if re.match(r"^discussion and conclusions\b", part, flags=re.IGNORECASE):
        return "discussion"

    if re.match(r"^conclusion\b", part, flags=re.IGNORECASE):
        return "conclusion"
    if re.match(r"^conclusions\b", part, flags=re.IGNORECASE):
        return "conclusion"

    if re.match(r"^reference\b", part, flags=re.IGNORECASE):
        return "reference"
    if re.match(r"^references\b", part, flags=re.IGNORECASE):
        return "reference"

    if re.match(r"^acknowledg(e)?ment\b", part, flags=re.IGNORECASE):
        return "acknowledgment"
    if re.match(r"^acknowledg(e)?ments\b", part, flags=re.IGNORECASE):
        return "acknowledgment"

    if re.match(r"^funding\b", part, flags=re.IGNORECASE):
        return "funding"

    if re.match(r"^ethic\b", part, flags=re.IGNORECASE):
        return "ethics"
    if re.match(r"^ethics\b", part, flags=re.IGNORECASE):
        return "ethics"
    if re.match(r"^statement of ethics\b", part, flags=re.IGNORECASE):
        return "ethics"

    if re.match(r"^disclosure\b", part, flags=re.IGNORECASE):
        return "disclosure"
    if re.match(r"^disclosures\b", part, flags=re.IGNORECASE):
        return "disclosure"
    if re.match(r"^conflict of interest\b", part, flags=re.IGNORECASE):
        return "disclosure"
    if re.match(r"^conflicts of interest\b", part, flags=re.IGNORECASE):
        return "disclosure"
    if re.match(r"^declaration of competing interest\b", part, flags=re.IGNORECASE):
        return "disclosure"
    if re.match(r"^declaration of competing interests\b", part, flags=re.IGNORECASE):
        return "disclosure"

    return None


def clean_case_content(text):
    """
    Extract ONLY the clinical case content from a full paper.

    PROCESS:

    1) FRONT TRIMMING (REMOVE BEGINNING)
       ---------------------------------
       Remove everything BEFORE the first occurrence of:
           Background > Introduction > Abstract

       Purpose:
       Removes journal metadata, headers, and irrelevant opening text.

       Code:
           start_candidates + start_idx

    2) END TRIMMING (REMOVE END)
       ---------------------------------
       Remove everything FROM the first occurrence of:
           Discussion > Conclusion > References > etc.

       Purpose:
       Removes interpretation, summary, and references.

       Code:
           end_candidates + end_idx

    3) SECTION SPLITTING
       ---------------------------------
       Split text into sections based on detected headings.

       Code:
           is_probable_heading()

    4) SECTION FILTERING
       ---------------------------------
       Remove sections that are NOT part of case narrative
       (abstract, introduction, discussion, etc.)

       Code:
           is_excluded_heading()

    5) KEEP EVERYTHING ELSE
       ---------------------------------
       Includes:
           - case presentation
           - patient history
           - investigations
           - treatment
           - outcomes

    IMPORTANT:
       Hierarchical headings like "A > B" are handled using ONLY "B"
       unless A == Abstract (which is always removed).
    """
    if pd.isna(text):
        return None

    text = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return None

    lines = text.split("\n")

    # ----- trim front -----
    # This is WHERE content that comes BEFORE the relevant paper body is excluded.
    # We look for the first heading classified as:
    #   Background, Introduction, or Abstract
    #
    # Once found, everything BEFORE that heading is removed:
    #   lines = lines[start_idx:]
    #
    # Priority:
    #   Background first, else Introduction, else Abstract
    start_candidates = {
        "background": None,
        "introduction": None,
        "abstract": None,
    }

    for i, line in enumerate(lines):
        cls = classify_heading(line)
        if cls in start_candidates and start_candidates[cls] is None:
            start_candidates[cls] = i

    start_idx = None
    if start_candidates["background"] is not None:
        start_idx = start_candidates["background"]
    elif start_candidates["introduction"] is not None:
        start_idx = start_candidates["introduction"]
    elif start_candidates["abstract"] is not None:
        start_idx = start_candidates["abstract"]

    if start_idx is not None:
        lines = lines[start_idx:]

    if not lines:
        return None

    # ----- trim end -----
    # This is WHERE content that comes AFTER the case narrative is excluded.
    # We look for the first heading classified as:
    #   Discussion, Conclusion, Reference, Acknowledgment,
    #   Funding, Ethics, or Disclosure
    #
    # Once found, everything FROM that heading TO THE END is removed:
    #   lines = lines[:end_idx]
    #
    # Priority:
    #   Discussion first, else Conclusion, else References, etc.
    end_candidates = {
        "discussion": None,
        "conclusion": None,
        "reference": None,
        "acknowledgment": None,
        "funding": None,
        "ethics": None,
        "disclosure": None,
    }

    for i, line in enumerate(lines):
        cls = classify_heading(line)
        if cls in end_candidates and end_candidates[cls] is None:
            end_candidates[cls] = i

    end_idx = None
    for key in ["discussion", "conclusion", "reference", "acknowledgment", "funding", "ethics", "disclosure"]:
        if end_candidates[key] is not None:
            end_idx = end_candidates[key]
            break

    if end_idx is not None:
        lines = lines[:end_idx]

    trimmed_text = "\n".join(lines).strip()
    if not trimmed_text:
        return None

    # ----- split into sections -----
    # After front/end trimming, split the remaining middle part into sections.
    # Section boundaries are detected by is_probable_heading().
    sections = []
    current_heading = None
    current_body = []
    preamble = []
    found_any_heading = False

    def flush_section():
        nonlocal current_heading, current_body
        if current_heading is not None:
            body = "\n".join(current_body).strip()
            sections.append((current_heading, body))
        current_heading = None
        current_body = []

    for line in lines:
        if is_probable_heading(line):
            found_any_heading = True
            flush_section()
            current_heading = line.strip()
        else:
            if current_heading is None:
                preamble.append(line)
            else:
                current_body.append(line)

    flush_section()

    if not found_any_heading:
        return trimmed_text

    kept_parts = []

    preamble_text = "\n".join(preamble).strip()
    if preamble_text:
        kept_parts.append(preamble_text)

    # This is WHERE section-level exclusion happens.
    # Each section heading is checked by is_excluded_heading().
    # If excluded, that whole section is removed.
    # Otherwise, it is kept.
    for heading, body in sections:
        if is_excluded_heading(heading):
            continue

        part = heading.strip()
        if body:
            part += "\n" + body.strip()
        kept_parts.append(part.strip())

    result = "\n\n".join(part for part in kept_parts if part.strip())
    return result if result else None


def main():
    parser = argparse.ArgumentParser(description="Join case candidates with eligibility responses and clean accepted reports.")
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--batches", required=True, type=Path, nargs="+")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    case_df = load_table(args.cases)
    batch_df = pd.concat([load_table(path) for path in args.batches], ignore_index=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare case candidates
    case_cols = {c.lower(): c for c in case_df.columns}

    pmcid_col = case_cols.get("pmcid")
    title_col = case_cols.get("title") or case_cols.get("article_title")
    content_col = case_cols.get("content")

    if pmcid_col is None:
        raise ValueError(f"Could not find 'pmcid' column in {args.cases}. Columns: {list(case_df.columns)}")
    if title_col is None:
        raise ValueError(f"Could not find 'title' or 'article_title' column in {args.cases}. Columns: {list(case_df.columns)}")
    if content_col is None:
        raise ValueError(f"Could not find 'content' column in {args.cases}. Columns: {list(case_df.columns)}")

    case_df = case_df[[pmcid_col, title_col, content_col]].copy()
    case_df.columns = ["pmcid", "title", "content"]
    case_df["pmcid"] = case_df["pmcid"].apply(normalize_pmcid)

    print(f"Case candidate rows: {len(case_df)}")

    # Combine batch files
    print(f"Combined batch rows: {len(batch_df)}")

    batch_cols = {c.lower(): c for c in batch_df.columns}
    custom_id_col = batch_cols.get("custom_id")
    response_col = batch_cols.get("response")

    if custom_id_col is None:
        raise ValueError(f"Could not find 'custom_id' column in batch files. Columns: {list(batch_df.columns)}")
    if response_col is None:
        raise ValueError(f"Could not find 'response' column in batch files. Columns: {list(batch_df.columns)}")

    batch_df = batch_df[[custom_id_col, response_col]].copy()
    batch_df.columns = ["custom_id", "response"]

    batch_df["pmcid"] = batch_df["custom_id"].apply(extract_pmcid_from_custom_id)
    batch_df["content_response"] = batch_df["response"].apply(extract_response_content)

    # The content is now a JSON object string ({"reasoning", "patient_count",
    # "label"}); parse out the 0/1 label used for filtering, keeping the raw
    # content plus reasoning / patient_count for inspection.
    parsed_fields = batch_df["content_response"].apply(extract_label_and_fields)
    batch_df["label"] = parsed_fields.apply(lambda fields: fields[0])
    batch_df["patient_count"] = parsed_fields.apply(lambda fields: fields[1])
    batch_df["reasoning"] = parsed_fields.apply(lambda fields: fields[2])

    missing_pmcid_count = batch_df["pmcid"].isna().sum()
    if missing_pmcid_count:
        print(f"Warning: {missing_pmcid_count} batch rows are missing an extractable PMCID.")

    batch_df = batch_df[["pmcid", "content_response", "label", "patient_count", "reasoning"]].copy()
    batch_df = batch_df.dropna(subset=["pmcid"])
    batch_df = batch_df.drop_duplicates(subset=["pmcid"], keep="last").reset_index(drop=True)

    print(f"Unique PMCID responses after deduplication: {len(batch_df)}")
    print(f"Rows with non-null content_response: {batch_df['content_response'].notna().sum()}")
    print(f"Rows with label == 1: {(batch_df['label'].astype(str).str.strip() == '1').sum()}")
    print(f"Rows with label == 0: {(batch_df['label'].astype(str).str.strip() == '0').sum()}")

    # Merge full content with extracted response
    cases_candidates_response_df = case_df.merge(batch_df, on="pmcid", how="left")

    print(f"Merged rows: {len(cases_candidates_response_df)}")
    print(f"Matched content_response rows: {cases_candidates_response_df['content_response'].notna().sum()}")
    print(f"Unmatched rows: {cases_candidates_response_df['content_response'].isna().sum()}")

    # Save full merged file WITHOUT cleaning content
    # This file intentionally preserves the FULL original content.
    # No title/content removal happens here.
    cases_candidates_response_df.to_csv(args.output_dir / "cases_candidates_response.csv", index=False)
    save_jsonl(cases_candidates_response_df, args.output_dir / "cases_candidates_response.jsonl")


    # Build filtered cases and clean ONLY here.
    # Keep only rows the LLM labeled as a valid single-patient case report (label == 1).
    filtered_cases_df = cases_candidates_response_df[
        cases_candidates_response_df["label"].astype(str).str.strip() == "1"
    ][["pmcid", "title", "content"]].copy()

    print(f"Rows with label == 1 before content cleaning: {len(filtered_cases_df)}")

    # Apply cleaning but keep both versions
    filtered_cases_df["cleaned_content"] = filtered_cases_df["content"].apply(clean_case_content)

    # Save removed rows for inspection
    # These are rows where cleaning removed everything
    # (cleaned_content is None or empty).
    removed_df = filtered_cases_df[
        filtered_cases_df["cleaned_content"].isna() |
        (filtered_cases_df["cleaned_content"].astype(str).str.strip() == "")
    ].copy()

    print(f"Rows removed by cleaning: {len(removed_df)}")

    removed_df.to_csv(args.output_dir / "filtered_cases_removed_by_cleaning.csv", index=False)
    save_jsonl(removed_df, args.output_dir / "filtered_cases_removed_by_cleaning.jsonl")


    # Keep only valid cleaned rows
    filtered_cases_df = filtered_cases_df[
        filtered_cases_df["cleaned_content"].notna() &
        (filtered_cases_df["cleaned_content"].astype(str).str.strip() != "")
    ].copy()

    # Replace content with cleaned version
    filtered_cases_df["content"] = filtered_cases_df["cleaned_content"]
    filtered_cases_df = filtered_cases_df.drop(columns=["cleaned_content"])

    print(f"Final filtered cases rows: {len(filtered_cases_df)}")

    # Save filtered cases
    filtered_cases_df.to_csv(args.output_dir / "filtered_cases.csv", index=False)
    save_jsonl(filtered_cases_df, args.output_dir / "filtered_cases.jsonl")



if __name__ == "__main__":
    main()
