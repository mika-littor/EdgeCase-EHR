"""Error statistics per outcome for several forecast sets, with paired overlaps. No API calls.

Writes report.md and results.json: decoded binary answers with AUROC and AUPRC from P(yes),
paired error overlaps, surgery F1 by subgroup, rare-outcome recall by note length, postoperative
day errors, ICD-10-CM errors by list length, position and chapter, and clinically matched
diagnosis recall split by whether the admission note already names the diagnosis."""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

import loaders as L
from loaders import BINARY, HEADLINE, binary, f1, pct


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ss = s[order]
    rk = np.empty(len(s))
    i = 0
    while i < len(s):  # average ranks for ties
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        rk[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    ranks[order] = rk
    n1 = y.sum()
    n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(y, s):
    """Average precision over distinct thresholds."""
    y = np.asarray(y)
    s = np.asarray(s)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    s = s[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    idx = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    recall = tp[idx] / y.sum()
    previous = np.r_[0, recall[:-1]]
    return float(((recall - previous) * precision[idx]).sum())


CHAPTERS = [
    ("A00", "B99", "Infectious"), ("C00", "D49", "Neoplasms"), ("D50", "D89", "Blood/immune"),
    ("E00", "E89", "Endocrine/metabolic"), ("F01", "F99", "Mental"), ("G00", "G99", "Nervous"),
    ("H00", "H59", "Eye"), ("H60", "H95", "Ear"), ("I00", "I99", "Circulatory"),
    ("J00", "J99", "Respiratory"), ("K00", "K95", "Digestive"), ("L00", "L99", "Skin"),
    ("M00", "M99", "Musculoskeletal"), ("N00", "N99", "Genitourinary"), ("O00", "O9A", "Pregnancy"),
    ("P00", "P96", "Perinatal"), ("Q00", "Q99", "Congenital"), ("R00", "R99", "Symptoms/signs (R)"),
    ("S00", "T88", "Injury/poisoning"), ("V00", "Y99", "External causes"), ("Z00", "Z99", "Factors (Z)"),
    ("U00", "U99", "Special (U)"),
]


def chapter(code):
    for low, high, name in CHAPTERS:
        if low <= code <= high:
            return name
    return "other"


def runaway(codes, length=8):
    """True when the list has a run of `length` codes in sequence, such as G61, G62, G63, ..."""
    best = run = 1
    for a, b in zip(codes, codes[1:]):
        try:
            step = a[0] == b[0] and int(b[1:3]) == int(a[1:3]) + 1
        except (ValueError, IndexError):
            step = False
        run = run + 1 if step else 1
        best = max(best, run)
    return best >= length


QUALIFIERS = set(
    "with without secondary due acute chronic left right bilateral severe mild moderate status post "
    "history type grade stage likely possible suspected probable primary unspecified other associated "
    "following after from and the of in to on at for related induced complicated uncomplicated "
    "recurrent new onset known prior previous underlying a an or by as s".split()
)


def content_words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in QUALIFIERS]


def pod_answer(row):
    if not L.usable(row):
        return "bad"
    value = row.get("parsed_prediction")
    if value is None or str(value).strip().lower() in ("none", "null"):
        return "none"
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return "bad"


def pair(text):
    a, sep, b = text.partition(",")
    if not sep:
        raise SystemExit(f"Expected A,B for a pair, got {text!r}.")
    return a, b


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py outcomes", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--forecasts", action="append", required=True, metavar="NAME=PATH[#MODEL:EFFORT]",
                    help="a forecast export or run folder (repeatable). Add #MODEL:EFFORT to pick one "
                         "setting from a multi-setting export.")
    ap.add_argument("--pair", action="append", default=[], metavar="A,B", type=pair,
                    help="compare forecast set A with B, usually fine-tuned with zero-shot (repeatable)")
    ap.add_argument("--judge", action="append", default=[], metavar="NAME=PATH[#MODEL:EFFORT]",
                    help="diagnosis-judge run for forecast set NAME (repeatable)")
    ap.add_argument("--subset", action="append", default=[], metavar="NAME=FILE",
                    help="PMCID list, one per line, for the surgery subgroup table (repeatable)")
    ap.add_argument("--focus", type=pair, metavar="A,B",
                    help="pair for the most-missed and false-positive ICD tables (default: first --pair)")
    ap.add_argument("--out", required=True, type=Path, help="output folder")
    args = ap.parse_args(argv)

    records = L.cohort(args.cohort)
    labels = {r["pmcid"]: r["labels"] for r in records}
    notes = {r["pmcid"]: L.admission(r) for r in records}
    P = sorted(labels)
    F = dict(L.forecasts(x) for x in args.forecasts)
    models = list(F)
    pairs = args.pair
    for a, b in pairs:
        if a not in F or b not in F:
            raise SystemExit(f"Pair {a},{b} names a forecast set that was not given.")
    focus = args.focus or (pairs[0] if pairs else None)

    def having(task):
        return [m for m in models if any(k[0] == task for k in F[m])]

    md = L.Report()
    res = {}

    # Binary outcomes
    md.add("## 1. Binary outcomes: decoded answers (0/1 as generated) and ranking by P(yes)\n")
    md.add('Decoded = the generated 0/1 answer. "Pred+ rate" = share of usable notes predicted '
           "positive. AUROC and AUPRC use P(yes) where the forecast file saved it.\n")
    for t, lab in BINARY.items():
        eligible = [p for p in P if labels[p][lab] in (0, 1)]
        y = {p: labels[p][lab] for p in eligible}
        npos = sum(y.values())
        if not eligible:
            continue
        md.add(f"**{t}**: {len(eligible)} eligible, {npos} positive ({pct(npos / len(eligible))}%)\n")
        rows = []
        res[t] = {}
        for m in having(t):
            tp = fp = fn = tn = bad = 0
            ys, ss = [], []
            for p in eligible:
                r = F[m].get((t, p))
                v = binary(r)
                if v is None:
                    bad += 1
                    continue
                if v and y[p]:
                    tp += 1
                elif v:
                    fp += 1
                elif y[p]:
                    fn += 1
                else:
                    tn += 1
                if r.get("p1") is not None:
                    ys.append(y[p])
                    ss.append(float(r["p1"]))
            n = tp + fp + fn + tn
            a = auc(ys, ss) if len(ys) == n and 0 < sum(ys) < n else None
            ap_ = auprc(ys, ss) if a is not None else None
            res[t][m] = dict(tp=tp, fp=fp, fn=fn, tn=tn, unusable=bad, auroc=a, auprc=ap_,
                             mean_p1=float(np.mean(ss)) if ss else None)
            rows.append([m, bad, pct((tp + fp) / n) if n else "–", tp, fp, fn,
                         pct(tp / (tp + fp)) if tp + fp else "–", pct(tp / (tp + fn)) if tp + fn else "–",
                         pct(f1(tp, fp, fn)), f"{a:.3f}" if a is not None else "–",
                         pct(ap_) if ap_ is not None else "–",
                         f"{np.mean(ss):.3f}" if ss and a is not None else "–"])
        md.table(["Model", "Unusable", "Pred+ rate %", "TP", "FP", "FN", "Precision", "Recall", "F1",
                  "AUROC", "AUPRC %", "Mean P(yes)"], rows)

    if pairs:
        md.add("### Error overlap within each pair (decoded; usable in both)\n")
        md.add('"First fixes" = the second set wrong and the first right; "first breaks" = the reverse.\n')
        rows = []
        for t in HEADLINE:
            lab = BINARY[t]
            for a, b in pairs:
                c = collections.Counter()
                for p in P:
                    if labels[p][lab] not in (0, 1):
                        continue
                    va, vb = binary(F[a].get((t, p))), binary(F[b].get((t, p)))
                    if va is None or vb is None:
                        continue
                    cls = "pos" if labels[p][lab] else "neg"
                    c[(cls, va == labels[p][lab], vb == labels[p][lab])] += 1
                for cls in ("pos", "neg"):
                    rows.append([t, f"{a} vs {b}", cls, c[(cls, True, True)], c[(cls, True, False)],
                                 c[(cls, False, True)], c[(cls, False, False)]])
        md.table(["Outcome", "Pair", "Reference", "Both right", "First fixes", "First breaks", "Both wrong"], rows)

    md.add("### How many of the forecast sets detect each positive (decoded)\n")
    rows = []
    width = max(len(having(t)) for t in HEADLINE)
    for t in HEADLINE:
        lab = BINARY[t]
        count = collections.Counter()
        for p in P:
            if labels[p][lab] != 1:
                continue
            count[sum(binary(F[m].get((t, p))) == 1 for m in having(t))] += 1
        rows.append([t, sum(count.values())] + [count[k] for k in range(width + 1)])
    md.table(["Outcome", "Positives"] + [f"{k} models" for k in range(width + 1)], rows)

    # Subgroups
    groups = {}
    for text in args.subset:
        name, _, path = text.partition("=")
        with open(path, encoding="utf-8") as handle:
            groups[name] = {x.strip() for x in handle if x.strip()} & set(P)
    words = {p: len(notes[p].split()) for p in P}
    q = np.quantile(list(words.values()), [1 / 3, 2 / 3])
    groups["short note"] = {p for p in P if words[p] <= q[0]}
    groups["medium note"] = {p for p in P if q[0] < words[p] <= q[1]}
    groups["long note"] = {p for p in P if words[p] > q[1]}
    surgery = having("major_surgery")
    md.add(f"### Surgery F1 (decoded) by subgroup\n\nNote-length terciles by admission-note words: "
           f"≤{int(q[0])}, ≤{int(q[1])}, longer. Unusable answers count as negative.\n")
    rows = []
    for g in [*groups]:
        S = groups[g]
        row = [g, len(S), pct(np.mean([labels[p]["operating_room_surgery"] for p in S])) if S else "–"]
        for m in surgery:
            tp = fp = fn = 0
            for p in S:
                v = binary(F[m].get(("major_surgery", p))) or 0
                y = labels[p]["operating_room_surgery"]
                tp += v and y
                fp += v and not y
                fn += (not v) and y
            row.append(pct(f1(tp, fp, fn)))
        rows.append(row)
    md.table(["Subgroup", "Notes", "Surgery prevalence %"] + surgery, rows)

    md.add("### Recall on rare outcomes by note length (decoded)\n")
    rows = []
    rare = [m for m in models if m in having("mortality") or m in having("aof")]
    for t in ["mortality", "aof"]:
        lab = BINARY[t]
        for g in ["short note", "medium note", "long note"]:
            S = [p for p in groups[g] if labels[p][lab] == 1]
            row = [t, g, len(S)]
            for m in rare:
                k = sum(binary(F[m].get((t, p))) == 1 for p in S)
                row.append(pct(k / len(S)) if S else "–")
            rows.append(row)
    md.table(["Outcome", "Length", "Positives"] + rare, rows)

    # Postoperative day, full arm
    truth = {}
    for p in P:
        s = labels[p]["operating_room_surgery"]
        d = labels[p]["postoperative_day_of_discharge"]
        if s == 0:
            truth[p] = "none"
        elif isinstance(d, int) and d >= 0:
            truth[p] = d
    known = [v for v in truth.values() if v != "none"]
    md.add(f"## 2. Postoperative length of stay (full arm: no surgery or known day; {len(truth):,} notes)\n")
    rows, rows2 = [], []
    for m in having("pod_all"):
        c = collections.Counter()
        err, preds = [], []
        for p, tv in truth.items():
            v = pod_answer(F[m].get(("pod_all", p)))
            if v == "bad":
                c["unusable"] += 1
                continue
            if tv == "none":
                c["right none" if v == "none" else "day for none"] += 1
            else:
                if v == "none":
                    c["none for surgical"] += 1
                elif v == tv:
                    c["right day"] += 1
                else:
                    c["wrong day"] += 1
                    err.append(v - tv)
                if v != "none":
                    preds.append(v)
        right = c["right none"] + c["right day"]
        rows.append([m, len(truth), right, pct(right / len(truth)) if truth else "–", c["right none"], c["right day"],
                     c["none for surgical"], c["day for none"], c["wrong day"], c["unusable"]])
        e = np.array(err) if err else np.array([0])
        top = collections.Counter(preds).most_common(1)
        rows2.append([m, len(preds), f"{np.median(e):+.0f}", f"{np.mean(e):+.1f}",
                      pct(np.mean(e > 0)) if err else "–", pct(np.mean(np.abs(e) <= 2)) if err else "–",
                      f"{top[0][0]} ({pct(top[0][1] / len(preds))}%)" if top else "–"])
    md.table(["Model", "Notes", "Right", "Exact acc %", 'Right "none"', "Right day", '"None" for surgical',
              "Day for non-surgical", "Wrong day", "Unusable"], rows)
    if known:
        md.add(f"Known-day references ({len(known)}): median {np.median(known):.0f}, mean {np.mean(known):.1f}, "
               f"most common {collections.Counter(known).most_common(1)[0]}. Always \"none\" = "
               f"{pct(sum(v == 'none' for v in truth.values()) / len(truth))}%.\n")
    md.table(["Model", "Day predicted on known-day note", "Median error (wrong days)", "Mean error",
              "% overestimate", "% within ±2 (wrong days)", "Most common predicted day"], rows2)

    # ICD-10-CM categories
    md.add("## 3. ICD-10-CM (three-character categories)\n")
    refs = {p: list(dict.fromkeys(labels[p]["icd_10_cm_categories"])) for p in P}
    nref = sum(len(v) for v in refs.values())
    rows = []
    by_chapter, missed, false_pos, by_position = {}, {}, {}, {}
    icd_models = having("icd_codes")
    for m in icd_models:
        tp = fp = fn = fn_unusable = bad = runs = 0
        lengths = []
        cs = collections.defaultdict(lambda: [0, 0, 0])
        mc, fc = collections.Counter(), collections.Counter()
        pos = collections.defaultdict(lambda: [0, 0])
        for p in P:
            ref = refs[p]
            R = set(ref)
            codes = L.categories(F[m].get(("icd_codes", p)))
            if codes is None:
                bad += 1
                fn_unusable += len(R)
                for c in R:
                    cs[chapter(c)][2] += 1
                continue
            Pr = set(codes)
            lengths.append(len(Pr))
            runs += runaway(codes)
            tp += len(Pr & R)
            fp += len(Pr - R)
            fn += len(R - Pr)
            for c in Pr & R:
                cs[chapter(c)][0] += 1
            for c in Pr - R:
                cs[chapter(c)][1] += 1
                fc[c] += 1
            for c in R - Pr:
                cs[chapter(c)][2] += 1
                mc[c] += 1
            for i, c in enumerate(ref):
                pos[min(i, 3)][0] += c in Pr
                pos[min(i, 3)][1] += 1
        lengths = np.array(lengths if lengths else [0])
        rows.append([m, bad, runs, f"{lengths.mean():.1f}", f"{np.median(lengths):.0f}", pct(np.mean(lengths > 30)),
                     pct(tp / (tp + fp)) if tp + fp else "–", pct(tp / (tp + fn)) if tp + fn else "–",
                     pct(f1(tp, fp, fn)), pct(f1(tp, fp, fn + fn_unusable))])
        by_chapter[m], missed[m], false_pos[m], by_position[m] = cs, mc, fc, pos
    md.add(f"References: {nref} categories over {len(P):,} notes, mean {nref / len(P):.2f} per note. "
           "Runaway = a list with ≥8 consecutive codes in sequence (e.g. G61, G62, G63, …).\n")
    md.table(["Model", "Unusable", "Runaway lists", "Mean list length", "Median", "% lists >30",
              "Precision (usable)", "Recall (usable)", "Micro-F1 (usable)", "Micro-F1 (unusable = empty)"], rows)
    md.add("### ICD recall by position of the reference category (first-listed ≈ principal diagnosis)\n")
    md.table(["Model", "1st", "2nd", "3rd", "4th+"],
             [[m] + [pct(by_position[m][i][0] / by_position[m][i][1]) if by_position[m][i][1] else "–"
                     for i in range(4)] for m in icd_models])
    md.add("### ICD recall and precision by chapter (usable lists)\n")
    in_refs = collections.Counter(chapter(c) for p in P for c in refs[p])
    rows = []
    for ch, n in in_refs.most_common():
        if n < 150:
            continue
        row = [ch, n]
        for m in icd_models:
            tp, fp, fn = by_chapter[m][ch]
            row.append(f'{pct(tp / (tp + fn)) if tp + fn else "–"} / {pct(tp / (tp + fp)) if tp + fp else "–"}')
        rows.append(row)
    md.table(["Chapter", "Reference codes"] + [f"{m} R/P" for m in icd_models], rows)
    if focus and focus[0] in missed and focus[1] in missed:
        a, b = focus
        md.add(f"### Most-missed reference categories, {a} (count missed / count in references)\n")
        ref_count = collections.Counter(c for p in P for c in refs[p])
        md.table(["Category", "Chapter", f"Missed by {a}", "In references", f"{a} recall", f"{b} recall"],
                 [[c, chapter(c), missed[a][c], ref_count[c], pct(1 - missed[a][c] / ref_count[c]),
                   pct(1 - missed[b][c] / ref_count[c])] for c, _ in missed[a].most_common(15)])
        md.add(f"### Most frequent false-positive categories, {a} vs {b}\n")
        top_a, top_b = false_pos[a].most_common(12), false_pos[b].most_common(12)
        md.table([a, b], [[f"{x[0]} ({x[1]})", f"{y[0]} ({y[1]})"] for x, y in zip(top_a, top_b)])

    # Clinically matched discharge diagnoses
    J = dict(L.judged(x) for x in args.judge)
    if J:
        md.add("## 4. Discharge diagnoses, clinically matched (judge outputs)\n")
        tokens = {p: set(re.findall(r"[a-z0-9]+", notes[p].lower())) for p in P}

        def named(p, item):
            t = content_words(item)
            return bool(t) and sum(w in tokens[p] for w in t) / len(t) >= 0.8

        rows = []
        recovered = {}
        res["dx"] = {}
        for m in J:
            status = collections.Counter()
            pc, rc = [], []
            tp = fp = fn = zero = 0
            hit = collections.defaultdict(lambda: [0, 0])
            per = {}
            for p in P:
                r = J[m].get(p)
                if r is None:
                    status["missing"] += 1
                    continue
                status[r["status"]] += 1
                found = set()
                if r["status"] == "scored":
                    tp += r["tp"]
                    fp += r["fp"]
                    fn += r["fn"]
                    pc.append(r["predicted_count"])
                    rc.append(r["reference_count"])
                    found = L.matched(r)[1]
                    zero += r["tp"] == 0
                for i, item in enumerate(labels[p]["textual_discharge_diagnoses"]):
                    k = ("stated" if named(p, item) else "not stated", min(i, 2))
                    ok = i in found
                    hit[k][0] += ok
                    hit[k][1] += 1
                    per[(p, i)] = ok
            recovered[m] = per
            res["dx"][m] = {f"{k[0]}|{k[1]}": v for k, v in hit.items()}
            n = status["scored"]
            if not n:
                continue
            rows.append([m, n, sum(v for k, v in status.items() if k != "scored"), f"{np.mean(pc):.2f}",
                         f"{np.mean(rc):.2f}", pct(tp / (tp + fp)) if tp + fp else "–",
                         pct(tp / (tp + fn)) if tp + fn else "–", pct(f1(tp, fp, fn)),
                         pct(zero / n)])
        md.add('Status other than "scored" = unusable forecast, counted as missing by the scorer.\n')
        md.table(["Model", "Scored", "Not scored", "Mean predicted items", "Mean reference items", "Precision",
                  "Recall", "Micro-F1", "% scored notes with 0 matches"], rows)
        all_items = [(p, it) for p in P for it in labels[p]["textual_discharge_diagnoses"]]
        n_named = sum(named(p, it) for p, it in all_items)
        md.add("### Dx recall: diagnosis already named in the admission note or not, and its position in the "
               f'reference list\n\n"Named" = at least 80% of the reference diagnosis\'s content words '
               "(qualifiers like acute, left, secondary removed) appear in the admission note; a rough lexical "
               f"screen. {n_named} of {len(all_items)} reference diagnoses ({pct(n_named / len(all_items))}%) are "
               "named. Unusable forecasts count as misses here.\n")
        first = next(iter(J))
        rows = []
        for k in [("stated", 0), ("stated", 1), ("stated", 2), ("not stated", 0), ("not stated", 1), ("not stated", 2)]:
            key = f"{k[0]}|{k[1]}"
            row = ["named" if k[0] == "stated" else "not named", ["1st (principal)", "2nd", "3rd+"][k[1]],
                   res["dx"][first].get(key, [0, 0])[1]]
            for m in J:
                h = res["dx"][m].get(key, [0, 0])
                row.append(pct(h[0] / h[1]) if h[1] else "–")
            rows.append(row)
        for kind in ["stated", "not stated"]:
            row = ["named" if kind == "stated" else "not named", "all"]
            for i, m in enumerate(J):
                a = sum(v[0] for k, v in res["dx"][m].items() if k.startswith(kind + "|"))
                b = sum(v[1] for k, v in res["dx"][m].items() if k.startswith(kind + "|"))
                if i == 0:
                    row.append(b)
                row.append(pct(a / b) if b else "–")
            rows.append(row)
        md.table(["In admission note", "Position", "Reference items"] + list(J), rows)
        judged_pairs = [(a, b) for a, b in pairs if a in J and b in J]
        if judged_pairs:
            md.add("### Which reference diagnoses each pair recovers, by named/not named (same notes)\n")
            rows = []
            for a, b in judged_pairs:
                c = collections.Counter()
                for (p, i), ok in recovered[a].items():
                    k = "named" if named(p, labels[p]["textual_discharge_diagnoses"][i]) else "not named"
                    c[(k, ok, recovered[b][(p, i)])] += 1
                for k in ["named", "not named"]:
                    rows.append([f"{a} vs {b}", k, c[(k, True, True)], c[(k, True, False)], c[(k, False, True)],
                                 c[(k, False, False)]])
            md.table(["Pair", "Reference diagnosis", "Both recover", "Only first", "Only second", "Neither"], rows)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text(md.text(), encoding="utf-8")
    with (args.out / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(res, handle, default=str)
    print(md.text())


if __name__ == "__main__":
    main()
