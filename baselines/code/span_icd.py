"""Compare lexical and SapBERT links from admission spans to ICD-10-CM categories."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tokenizers import Tokenizer

from forecast import code_set, icd_metrics, read_cohort


CHECKPOINT_REVISION = "84f14c64141bd096a5101e444ab8f20ddc88fe0d"
BOUNDARY = re.compile(r"[^\n]+?(?:[.!?](?=\s|$)|$|(?=\n))")
HEADER = re.compile(r"[A-Za-z ]+:")
EMPTY = re.compile(r"(?:none|no known allergies|not (?:reported|documented|recorded|provided|available)|n/a)\.?$", re.I)


def spans(note):
    for match in BOUNDARY.finditer(note):
        raw = match.group()
        if HEADER.fullmatch(raw.strip()) or EMPTY.fullmatch(raw.strip()):
            continue
        tokens = list(re.finditer(r"\S+", raw))
        for start in range(0, len(tokens), 24):
            chunk = tokens[start : start + 24]
            begin = match.start() + chunk[0].start()
            end = match.start() + chunk[-1].end()
            yield note[begin:end], begin, end


def encode(texts, folder):
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(96)
    tokenizer.enable_padding()
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 8
    session = ort.InferenceSession(
        str(folder / "model_quantized.onnx"), sess_options=settings, providers=["CPUExecutionProvider"]
    )
    feature_keys = {item.name for item in session.get_inputs()}
    ordering = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = range(0, len(texts), 64)
    embeddings = None
    print(f"Encoding {len(texts):,} unique spans and descriptions", flush=True)
    for start in batches:
        ids = ordering[start : start + 64]
        batch = tokenizer.encode_batch([texts[i] for i in ids])
        fields = {
            "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in batch], dtype=np.int64),
        }
        hidden = session.run(None, {k: v for k, v in fields.items() if k in feature_keys})[0]
        pooled = normalize(hidden[:, 0, :])
        if embeddings is None:
            embeddings = np.empty((len(texts), pooled.shape[1]), dtype=np.float32)
        embeddings[ids] = pooled
        if start and start % 8192 == 0:
            print(f"Encoded {start:,}/{len(texts):,}", flush=True)
    return embeddings


def rank(cohort, evidence, codes, similarity):
    selections = {}
    predictions = []
    for row, spans_for_note in zip(cohort, evidence, strict=True):
        predicted = {}
        if spans_for_note:
            indices, starts, ends = zip(*spans_for_note)
            scores = similarity(list(indices))
            best_span = scores.argmax(axis=0)
            best_score = scores[best_span, np.arange(len(codes))]
            top = np.argsort(-best_score, kind="stable")[:3]
            for j in top:
                if best_score[j] > 0:
                    span = best_span[j]
                    predicted[codes[j]] = [starts[span], ends[span]]
        selections[row["pmcid"]] = predicted
        predictions.append(set(predicted))
    return predictions, selections


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def link_notes(cohort, descriptions, actual, model):
    codes = sorted(descriptions)
    texts = {}
    evidence = []
    for row in cohort:
        ranges = [(texts.setdefault(text, len(texts)), start, end)
                  for text, start, end in spans(row["admission_note"])]
        evidence.append(ranges)
    templates = [descriptions[code] for code in codes]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
    lex_templates = vectorizer.fit_transform(templates).T.tocsr()
    lex_values = vectorizer.transform(list(texts))
    lexical, lex_evidence = rank(
        cohort, evidence, codes, lambda indices: (lex_values[indices] @ lex_templates).toarray()
    )
    print("Lexical:", icd_metrics(actual, lexical), flush=True)
    values = encode(list(texts) + templates, model)
    dense_values = values[:len(texts)]
    dense_templates = values[len(texts):]
    semantic, dense_evidence = rank(
        cohort, evidence, codes, lambda indices: dense_values[indices] @ dense_templates.T
    )
    return {
        "category_count": len(codes),
        "evidence_spans": sum(map(len, evidence)),
        "spanless_admissions": sum(not item for item in evidence),
        "scores": {"lexical": icd_metrics(actual, lexical), "sapbert": icd_metrics(actual, semantic)},
        "evidence_offsets": {"lexical": lex_evidence, "sapbert": dense_evidence},
    }


def main(args):
    cohort = read_cohort(args.cohort)
    descriptions = json.loads(args.catalog.read_bytes())
    actual = [code_set(row["icd_10_cm_codes"]) for row in cohort]
    if set().union(*actual) - descriptions.keys():
        raise ValueError("The category catalog is missing one or more reference categories.")
    result = {
        "cohort_sha256": digest(args.cohort),
        "catalog_sha256": digest(args.catalog),
        "checkpoint": CHECKPOINT_REVISION,
        "model_sha256": digest(args.model / "model_quantized.onnx"),
        "tokenizer_sha256": digest(args.model / "tokenizer.json"),
        **link_notes(cohort, descriptions, actual, args.model),
    }
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print(result["scores"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    main(parser.parse_args())
