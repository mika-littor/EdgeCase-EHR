"""Score admission-independent CodiEsp diagnosis coding on the official test cases."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sqlite3

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from span_icd import encode, digest


def code_key(value):
    return value.strip().upper().replace(".", "")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.reader(source, delimiter="\t"))


def shared_span_methods(extractions, catalog, model):
    codes = sorted(catalog)
    descriptions = [catalog[code][1] for code in codes]
    phrases = sorted({entry["phrase"] for entries in extractions.values() for entry in entries})
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
    matrix = tfidf.fit_transform(descriptions).T.tocsr()
    queries = tfidf.transform(phrases)
    candidates = {}
    for i, phrase in enumerate(phrases):
        scores = (queries[i] @ matrix).tocsr()
        order = np.lexsort((scores.indices, -scores.data))
        candidates[phrase] = scores.indices[order[:10]]
    used = sorted({int(i) for ids in candidates.values() for i in ids})
    positions = {id_: pos for pos, id_ in enumerate(used)}
    embeddings = encode(phrases + [descriptions[i] for i in used], model)
    lookup = {}
    for i, phrase in enumerate(phrases):
        candidates_for_phrase = candidates[phrase]
        if not len(candidates_for_phrase):
            lookup[phrase] = ([], [])
            continue
        ids = [len(phrases) + positions[j] for j in candidates_for_phrase]
        semantic_best = int(np.argmax(embeddings[ids] @ embeddings[i]))
        lookup[phrase] = ([codes[candidates_for_phrase[0]]], [codes[candidates_for_phrase[semantic_best]]])
    return {
        method: {
            case: [{"codes": lookup[entry["phrase"]][i], "span": entry["span"]} for entry in entries]
            for case, entries in extractions.items()
        }
        for i, method in enumerate(("lexical_shared", "sapbert_shared"))
    }


def average_precision(gold, ranked):
    if not gold:
        return 0.0
    correct = 0
    numerator = 0.0
    for rank, code in enumerate(ranked, 1):
        if code in gold:
            correct += 1
            numerator += correct / rank
    return numerator / len(gold)


def ranked_codes(entries, allowed=None, category=False):
    ranked = (code_key(code) for entry in entries for code in entry["codes"])
    if allowed is not None:
        ranked = (code for code in ranked if code in allowed)
    return list(dict.fromkeys(code[:3] if category else code for code in ranked))


def diagnosis_results(gold, data, allowed=None, category=False):
    if category:
        gold = {case: {c[:3] for c in codes} for case, codes in gold.items()}
    ranking = {case: ranked_codes(entries, allowed, category) for case, entries in data.items()}
    assert ranking.keys() >= gold.keys()
    result = {
        "map": sum(average_precision(codes, ranking[case]) for case, codes in gold.items()) / len(gold),
        "predicted": sum(map(len, ranking.values())),
        "gold": sum(map(len, gold.values())),
    }
    if allowed is not None:
        result["removed_unsupported_codes"] = sum(
            len(ranked_codes(entries)) - len(ranking[case]) for case, entries in data.items()
        )
    return result, ranking


def evidence_results(gold, data, visible_codes):
    submitted = defaultdict(list)
    for case, entries in data.items():
        for entry in entries:
            for code in entry["codes"]:
                normalized = code_key(code)
                if normalized in visible_codes:
                    submitted[case, normalized].append(tuple(entry["span"]))
    hits = sum(
        any(
            0 <= g_start - p_start <= 10 and 0 <= p_end - g_end <= 10
            for p_start, p_end in predicted for g_start, g_end in gold.get(key, ())
        )
        for key, predicted in submitted.items()
    )
    return {
        "tp": hits, "predicted": len(submitted), "gold": len(gold),
        "precision": hits / len(submitted) if submitted else 0,
        "recall": hits / len(gold),
        "f1": 2 * hits / (len(submitted) + len(gold)),
    }, submitted


def main(args):
    allowed = {
        code_key(code): (code.lower(), english)
        for code, _, english in rows(args.official / "codiesp-D_codes.tsv")
    }
    gold = defaultdict(set)
    for case, code in rows(args.official / "testD.tsv"):
        gold[case].add(code_key(code))
    evidence = defaultdict(list)
    for case, label, code, _, offsets in rows(args.official / "testX.tsv"):
        if label == "DIAGNOSTICO":
            coords = list(map(int, re.findall(r"\d+", offsets)))
            evidence[case, code_key(code)].append((coords[0], coords[-1]))
    if not gold or not evidence:
        raise ValueError("Expected labeled documents and diagnosis evidence spans.")
    methods = {}
    stage = args.output
    stage.mkdir(exist_ok=True, parents=True)
    if args.shared:
        with sqlite3.connect(args.run / "results.sqlite") as db:
            extractions = dict((key, json.loads(value)) for key, value in db.execute(
                "select key,value from result where stage='extract'"
            ))
        if extractions.keys() != gold.keys():
            raise ValueError("Extraction records must cover the labeled test roster.")
        shared = shared_span_methods(extractions, allowed, args.model)
        (stage / "shared_predictions.json").write_text(json.dumps(shared), encoding="utf-8")
    if (stage / "shared_predictions.json").is_file():
        methods.update(json.loads((stage / "shared_predictions.json").read_bytes()))
    if (args.run / "predictions.json").is_file():
        methods["two_pass"] = json.loads((args.run / "predictions.json").read_bytes())
    result = {"shared_and_two_pass": {}, "english_category_only": {}}
    for method, cases in methods.items():
        diag, ranking = diagnosis_results(gold, cases, allowed)
        span, submitted = evidence_results(evidence, cases, allowed)
        result["shared_and_two_pass"][method] = {"D": diag, "diagnosis_X": span}
        with (stage / f"{method}_D.tsv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerows(
                (case, allowed[code][0]) for case, codes in ranking.items() for code in codes
            )
        with (stage / f"{method}_X.tsv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, delimiter="\t").writerows(
                (case, f"{start} {end}", "DIAGNOSTICO", allowed[code][0])
                for (case, code), locations in submitted.items() for start, end in locations
            )
    en = json.loads(args.english.read_bytes())
    for method, cases in en["evidence_offsets"].items():
        result["english_category_only"][method], _ = diagnosis_results(
            gold, {case: [{"codes": list(codes)}] for case, codes in cases.items()}, category=True
        )
    result["diagnostic_gold_spans"] = sum(map(len, evidence.values()))
    result["codiesp_D_gold_sha256"] = digest(args.official / "testD.tsv")
    result["codiesp_X_gold_sha256"] = digest(args.official / "testX.tsv")
    (stage / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("official", "run", "model", "english", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--shared", action="store_true")
    main(parser.parse_args())
