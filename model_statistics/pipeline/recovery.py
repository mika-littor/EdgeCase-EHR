"""Presentation recovery from the frozen November forecast analysis."""

import json
import re

from .metrics import BINARY, POD

MARKER = re.compile(r"(?m)^\s*(?:[-*•]\s+|\d+[.):]\s*)")
CODE = re.compile(r"[A-Z][0-9][A-Z0-9](?:\.?[A-Z0-9]{1,4})?", re.I)
PROSE = re.compile(
    r"(?im)^\s*(?:\*{1,2})?(?:rationale|analysis|reasoning|explanation|thought)\b"
)
ABSTAIN = object()
CAP_REASONS = {"length", "max_tokens", "max_output_tokens", "repetition_limit"}


def icd_categories(tokens):
    return list(dict.fromkeys(token[:3].upper() for token in tokens))


def code_list(text):
    """Parse an entire answer block. Every non-separator must belong to a code."""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(
        r"^\s*```(?:text|plaintext|json)?\s*\n|\n\s*```\s*$", "", text, flags=re.I
    )
    text = MARKER.sub("", text).strip().rstrip(".")
    text = re.sub(
        r"(?i)^\s*(?:the final answer is\s*)?\$?\\boxed\{(.+)\}\$?\s*$", r"\1", text
    )
    text = re.sub(
        r"(?i)^\s*(?:predicted (?:discharge )?diagnoses|(?:discharge )?diagnoses|ICD(?:-10(?:-CM)?)? (?:codes|categories))\s*:\s*",
        "",
        text,
    )
    if text.strip().casefold() == "none":
        return []
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    tokens = [
        v.strip("`*\"'").rstrip(".") for v in re.split(r"[,;\s]+", text.strip()) if v
    ]
    if not tokens or not all(CODE.fullmatch(v) for v in tokens):
        return ABSTAIN
    return icd_categories(tokens)


def repeated_icd_answer(text):
    """Recover a code-only stream that ends in an established repetition loop."""
    tokens = re.split(r"[,;\s]+", text.strip().rstrip(",;").strip().upper())
    fragment = None
    if tokens and not CODE.fullmatch(tokens[-1]):
        fragment = tokens.pop()
    if len(tokens) < 24 or not all(CODE.fullmatch(token) for token in tokens):
        return ABSTAIN
    for size in range(1, len(tokens) // 4 + 1):
        if tokens[-1 - size] != tokens[-1]:
            continue
        repeats = max(4, (24 + size - 1) // size)
        cycle = tokens[-size:]
        if fragment is not None and not cycle[0].startswith(fragment):
            continue
        if (
            tokens[-size * 2 : -size] == cycle
            and tokens[-size * repeats :] == cycle * repeats
        ):
            return icd_categories(tokens)
    return ABSTAIN


def icd_answer(text):
    """Use a final answer or an opening list with a clearly separated explanation."""
    text = re.sub(r"(?<!\w)\*{1,2}(?![\s*])|(?<=[^\s*])\*{1,2}(?!\w)", "", text).strip()
    value = icd_answer_blocks(text)
    if value is not ABSTAIN:
        return value
    explicit = re.search(
        r"(?im)^[ \t]*(?:therefore,\s+)?(?:the )?"
        r"(?:(?:final|refined|revised|corrected) (?:answer|prediction|output|selection|list)|"
        r"(?:(?:final|refined|revised|corrected|selected|predicted) )?ICD(?:-10(?:-CM)?)? (?:categories|codes))"
        r"(?:\s*:\s*| (?:is|are)\s+)([^\n]+)\s*$",
        text,
    )
    if explicit:
        body = explicit[1].strip()
        value = code_list(re.sub(r"(?i)\band\s+", "", body))
        if value is not ABSTAIN:
            return value
        item = rf"({CODE.pattern})(?:[ \t]+\([^()\n]+\))?"
        if re.fullmatch(rf"{item}(?:[ \t]*[,;][ \t]*{item})*\.?", body, re.I):
            return icd_categories(m[1] for m in re.finditer(item, body, re.I))
        gloss = re.fullmatch(r"(?i)(.+?)\s+represent the most likely\b.+", body)
        if gloss:
            return code_list(gloss[1])
    opening, _, explanation = text.partition("\n\n")
    conclusion = re.search(
        r"(?im)(?:^|(?<=[.!?] ))\s*therefore,\s+([^\n]+?)\s+are the most appropriate\b[^\n]*\s*$",
        explanation,
    )
    if conclusion:
        first = code_list(opening)
        if (
            first is not ABSTAIN
            and code_list(re.sub(r"(?i)\band\s+", "", conclusion[1])) == first
        ):
            return first
    return ABSTAIN


def icd_answer_blocks(text):
    final = list(
        re.finditer(
            r"(?im)^[ \t]*(?:(?:final|refined|revised|corrected) (?:answer|prediction|output|"
            r"ICD(?:-10(?:-CM)?)? (?:categories|codes)|selection|list))"
            r"(?: (?:based on [^:\n]+|\([^:\n]+\)|should be))?\s*:\s*",
            text,
        )
    )
    if final:
        text = text[final[-1].end() :]
        # A headed final list may give each code a short description.
        annotated = [
            re.fullmatch(
                rf"({CODE.pattern})\s*(?::\s*\S.*|\([^()]+\))", line.strip(), re.I
            )
            for line in MARKER.sub("", text).splitlines()
            if line.strip()
        ]
        if annotated and all(annotated):
            return icd_categories(match[1] for match in annotated)
        named = re.search(r"(?i)\bthese are represented by ([^\n]+)\.?$", text.strip())
        if named:
            return code_list(re.sub(r"(?i)\band\s+", "", named[1]))
    value = code_list(text)
    if value is not ABSTAIN:
        return value
    blocks = re.split(r"\n\s*\n", text.strip())
    for i in range(len(blocks) - 2, 0, -1):
        # A model can revise its first answer. Use its last introduced list
        # when the remaining paragraphs expressly describe that list.
        candidate = code_list(blocks[i])
        if candidate is ABSTAIN or not blocks[i - 1].rstrip().endswith(":"):
            continue
        tail = blocks[i + 1 :]
        if all(
            re.match(
                r"(?i)^(?:this (?:includes|reflects|list includes|set of codes (?:more accurately )?reflects)|"
                r"these codes (?:cover|represent))\b",
                paragraph,
            )
            for paragraph in tail
        ) and not re.search(
            r"(?i)\b(?:instead|replace|revis(?:e|ed)|corrected answer)\b",
            "\n".join(tail),
        ):
            return candidate
    sections = re.split(
        r"(?im)^\s*(?:(?:rationale|reasoning|explanation|this includes)\s*:|"
        r"this (?:list|set of codes) (?:includes|reflects)\b)\s*",
        text,
        maxsplit=1,
    )
    if len(sections) == 2:
        opening = code_list(sections[0])
        if opening is ABSTAIN or re.search(
            r"(?i)\b(?:revised (?:list|answer)|corrected (?:list|answer)|instead return)\b",
            sections[1],
        ):
            return ABSTAIN
        for paragraph in re.split(r"\n\s*\n", sections[1]):
            other = code_list(paragraph)
            if other is not ABSTAIN and set(other) != set(opening):
                return ABSTAIN
        return opening
    # A standalone last answer following an introduction was also supported by v1.
    last = re.split(r"\n\s*\n|:\s*(?=\n)", text)[-1]
    return code_list(last) if last != text else ABSTAIN


def answer_text(text):
    text = text.strip()
    endings = list(
        re.finditer(
            r"<unused95>|</think>|<end_of_thought>|<\|channel\|>final(?:<\|message\|>)?",
            text,
        )
    )
    if endings:
        text = text[endings[-1].end() :].strip()
    elif "<unused94>thought" in text or "<think>" in text:
        label = list(
            re.finditer(r"(?im)^\s*(?:final answer|final prediction)\s*:\s*", text)
        )
        if not label:
            return ""
        text = text[label[-1].end() :].strip()
    return re.sub(r"^\s*```(?:text|plaintext)?\s*\n|\n\s*```\s*$", "", text).strip()


def scalar(task, text):
    value = r"[01]" if task in BINARY else r"\d+|None"
    atom = rf"(?P<value>{value})"
    tidy = re.sub(r"[*_`]", "", text).strip()
    if task in POD:
        boxed = re.fullmatch(
            r"(?i)(?:the final answer is\s+)?\$?\\boxed\{\s*(None|\d+)\s*\}\$?[.!]?",
            tidy,
        )
        if boxed:
            tidy = boxed[1]
        integral = re.fullmatch(r"(\d+)\.0+", tidy)
        if integral:
            tidy = integral[1]
    labels = r"(?:(?:final\s+)?(?:answer|prediction|result)|POD(?: at discharge)?|postoperative day(?: at discharge)?)"
    explicit = list(
        re.finditer(
            rf"(?im)^\s*{labels}\s*[:=]\s*{atom}(?![\w.])(?:\s*[:—-]\s*[^\n]+|[.!]?\s*)$",
            tidy,
        )
    )
    if not explicit:
        explicit = list(re.finditer(rf"(?im)^\s*{atom}\s*[.!]?\s*$", tidy))
    candidates = {m.group("value").lower() for m in explicit}
    if not candidates and task in BINARY:
        # A short answer plus gloss is recoverable. Clinical numbers in prose are not predictions.
        annotated = re.findall(
            r"(?im)^\s*([01])\s*(?:\([^\n]+\)|[:—-]\s+[^\n]+)\s*$", tidy
        )
        final = re.findall(
            r"(?i)\b(?:answer|predict(?:ion)?|return)(?:\s+is)?\s*[:=]?\s*\(?([01])\)?[.!]?\s*$",
            tidy,
        )
        candidates = set(annotated + final)
    if len(candidates) != 1:
        return ABSTAIN
    answer = candidates.pop()
    return None if answer == "none" else int(answer)


def text_diagnosis_answer(text):
    """Normalize the presentation of an explicitly returned diagnosis list."""
    text = text.strip()
    final_label = r"final (?:answer|list|prediction|(?:discharge )?diagnoses)"
    list_label = r"(?:predicted )?(?:discharge )?diagnoses|ICD(?:-10(?:-CM)?)? (?:codes|categories)"
    explanation = r"rationale|reasoning|analysis|explanation"
    labels = rf"{final_label}|{list_label}|{explanation}"
    text = re.sub(
        rf"(?im)^[ \t]*(?:#{{1,6}}[ \t]+|\*{{1,2}})?({labels})\*{{0,2}}"
        r"[ \t]*(?::\*{0,2}[ \t]*|$)",
        r"\1: ",
        text,
    )
    final = list(re.finditer(rf"(?im)^\s*(?:{final_label}):[ \t]*", text))
    if final:
        text = text[final[-1].end() :]
    else:
        text = re.sub(rf"(?im)^\s*(?:{list_label}):[ \t]*", "", text, count=1)
    text = re.split(rf"(?im)^\s*(?:{explanation}):", text, maxsplit=1)[0].strip()
    text = re.sub(r"(?i)^\s*```(?:text|plaintext|json)?\s*\n|\n\s*```\s*$", "", text)
    if text.rstrip(". ").casefold() == "none":
        return []
    if text.startswith("["):
        try:
            values = json.loads(text)
        except ValueError:
            return ABSTAIN
        if not isinstance(values, list) or not all(
            isinstance(item, str) for item in values
        ):
            return ABSTAIN
    else:
        values = [line for line in MARKER.sub("", text).splitlines() if line.strip()]
        if not values:
            return ABSTAIN
    seen = set()
    unique = []
    for item in values:
        value = re.sub(r"\s+", " ", item.strip().strip("*`").strip())
        value = re.sub(
            rf"\s+(?:\((?:ICD(?:-10(?:-CM)?)?\s*:\s*)?{CODE.pattern}\)|"
            rf"\[(?:ICD(?:-10(?:-CM)?)?\s*:\s*)?{CODE.pattern}\])$",
            "",
            value,
            flags=re.I,
        )
        key = value.rstrip(". ").casefold()
        if (
            not key
            or key == "none"
            or CODE.fullmatch(key)
            or re.match(
                r"(?i)^(?:here (?:is|are)|i (?:can|cannot|would)|based on|thought\b)",
                value,
            )
        ):
            return ABSTAIN
        if key not in seen:
            unique.append(value)
            seen.add(key)
    return unique


def repeat_list(text):
    if PROSE.search(text):
        return None
    lines = [
        re.sub(r"\s+", " ", line.strip()) for line in text.splitlines() if line.strip()
    ]
    tokens = [line.casefold() for line in lines]
    for end in (len(tokens), len(tokens) - 1):
        if end < 24:
            continue
        for period in range(1, end // 4 + 1):
            if tokens[end - 1] != tokens[end - period - 1]:
                continue
            repeats = max(4, (24 + period - 1) // period)
            cycle = tokens[end - period : end]
            if end < len(tokens) and not cycle[0].startswith(tokens[-1]):
                continue
            if (
                tokens[end - 2 * period : end - period] == cycle
                and tokens[end - repeats * period : end] == cycle * repeats
            ):
                selected = {}
                for line in lines[:end]:
                    selected.setdefault(line.casefold(), line)
                return list(selected.values())
    return None


def recover_prediction(task, row, model):
    """Recover an identified answer with independently verified transport and finish."""
    failure = row.get("failure")
    finish = row.get("finish_reason")
    if (
        not row.get("transport_success", True)
        or row.get("http_status", 200) != 200
        or failure in {"refusal", "reasoning_effort_mismatch", "model_mismatch"}
    ):
        return ABSTAIN
    actual = row.get("actual_model") or ""
    if not re.fullmatch(re.escape(model) + r"(?:-\d{4}(?:-?\d{2}){2})?", actual, re.I):
        return ABSTAIN
    text = answer_text(row.get("raw_text") or "")
    if not text or re.match(r"(?i)^(?:<\|channel>)?thought\s*\n", text):
        return ABSTAIN
    if finish in CAP_REASONS or (
        finish == "incomplete"
        and (row.get("incomplete_reason") or failure) in CAP_REASONS
    ):
        if task == "icd_codes":
            return repeated_icd_answer(text)
        if task == "diagnosis_text" and model == "google/medgemma-27b-text-it":
            values = repeat_list(text)
            return values if values else ABSTAIN
        return ABSTAIN
    normal = (
        "completed"
        if model.startswith("gpt")
        else "end_turn" if model.startswith("claude") else "stop"
    )
    if finish != normal or failure not in {None, "invalid_format"}:
        return ABSTAIN
    if task == "icd_codes":
        return icd_answer(text)
    if task == "diagnosis_text":
        return text_diagnosis_answer(text)
    if task in BINARY or task in POD:
        return scalar(task, text)
    return ABSTAIN
