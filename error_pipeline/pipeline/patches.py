"""Resolve edit locations and apply nonoverlapping patches without changing headers."""

from .sections import section_spans


def quote_present(quote, text):
    return bool(quote.strip()) and quote != "NONE" and quote in text


def layout(text):
    return [(label, text[start:end]) for label, start, end, _ in section_spans(text)]


def overlap(a, b):
    if a["start"] == a["end"] and b["start"] == b["end"]:
        return a["start"] == b["start"]
    if a["start"] == a["end"]:
        return b["start"] <= a["start"] <= b["end"]
    if b["start"] == b["end"]:
        return a["start"] <= b["start"] <= a["end"]
    return max(a["start"], b["start"]) < min(a["end"], b["end"])


def apply_patches(original, patches):
    for i, p in enumerate(patches):
        for q in patches[i + 1 :]:
            if overlap(p, q):
                raise ValueError("Overlapping or dependent patches")
    result = original
    for p in sorted(patches, key=lambda x: (x["start"], x["end"]), reverse=True):
        result = result[: p["start"]] + p["text"] + result[p["end"] :]
    if layout(result) != layout(original):
        raise ValueError("Section headers changed")
    return result
