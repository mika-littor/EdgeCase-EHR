"""Inference with vLLM, zero-shot or with a LoRA adapter.

Writes forecasts.jsonl in the row format of the zero-shot prediction files
(zero_shot/pipeline/gpu.py and predictions.parse_finished), so model_statistics/run.py scores it
unchanged. Binary rows can also carry p1 = p("1") / (p("0") + p("1")) at the first answer token
(--p1), which `run.py pool` uses for tuned cutoffs, AUPRC and AUROC.

vLLM starts its engine with 'spawn', which re-imports the main module in the child process, so
everything runs inside main().
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import chat as C
import examples as E
from zero_shot.pipeline.predictions import parse_finished


def main(argv=None):
    ap = argparse.ArgumentParser(prog="run.py infer")
    ap.add_argument("--cohort", required=True, help="cohort file or task-labeling dataset folder")
    ap.add_argument("--folds", default=None, help="fold file (run.py folds), for --notes test:K or val:K")
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--name", required=True, help="model field of the output rows")
    ap.add_argument("--effort", required=True, help="setting label, e.g. greedy, off, on")
    ap.add_argument("--decoding", choices=["greedy", "sample"], required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off")
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=54)
    ap.add_argument("--thinking", action="store_true", help="thinking on (Gemma 4, Qwen3.x chat templates)")
    ap.add_argument("--notes", default="all", help="all | test:K | val:K (outer fold K) | list:PATH")
    ap.add_argument("--pids", default=",".join(E.PIDS))
    ap.add_argument("--no-pod-positive", action="store_true")
    ap.add_argument("--cap-profile", default=None, help="zero_shot/configs/settings.json key whose caps to use")
    ap.add_argument("--caps", default="{}", help='JSON overrides {task: max tokens}')
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max-lora-rank", type=int, default=16)
    ap.add_argument("--p1", action="store_true")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=None, help="first N notes only (quick checks)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.revision.lower() == "none":  # a local folder, e.g. merged weights
        args.revision = None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = E.load(args.cohort)
    ids = E.note_ids(recs, E.read_folds(args.folds) if args.folds else None, args.notes)
    ids = ids[:args.limit] if args.limit else ids
    pids = args.pids.split(",")
    items = E.inference_items(recs, ids, pids, pod_positive=not args.no_pod_positive)

    settings = json.loads((E.ROOT / "zero_shot/configs/settings.json").read_text())
    caps = dict(settings["caps"])
    if args.cap_profile:
        caps.update(settings["settings"][args.cap_profile].get("caps", {}))
    caps.update(json.loads(args.caps))

    from transformers import AutoTokenizer  # noqa: E402

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kw = C.template_kwargs(args.model, args.thinking)
    eos = C.eos_ids(args.model, args.revision, tok)
    P = [C.prompt_ids(tok, it["prompt"], kw) for it in items]
    ans = C.answer_token_ids(tok, kw, eos) if args.p1 else None
    if args.p1 and args.thinking:
        raise SystemExit("--p1 reads the first answer token, which thinking mode does not start with")
    think_end = tok.convert_tokens_to_ids("</think>") if args.thinking else None
    if args.thinking and (think_end is None or think_end == tok.unk_token_id):
        raise SystemExit("no </think> token in this tokenizer")
    need = max(len(p) for p in P) + max(caps[it["task"]] for it in items)
    mml = args.max_model_len or need

    from vllm import LLM, SamplingParams  # noqa: E402
    from vllm.inputs import TokensPrompt  # noqa: E402

    llm_kw = dict(model=args.model, revision=args.revision, tokenizer_revision=args.revision, dtype="bfloat16",
                  seed=args.seed, tensor_parallel_size=args.tp, max_model_len=mml,
                  gpu_memory_utilization=args.gpu_mem, max_logprobs=20)
    from transformers import AutoConfig  # noqa: E402

    if hasattr(AutoConfig.from_pretrained(args.model, revision=args.revision), "vision_config"):
        llm_kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}  # text-only use of a multimodal checkpoint
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest
        llm_kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
        lora = LoRARequest("adapter", 1, args.adapter)
    llm = LLM(**llm_kw)


    def sampling(task, n_prompt):
        cap = min(caps[task], mml - n_prompt)
        s = dict(max_tokens=cap, seed=args.seed, skip_special_tokens=True)
        if args.decoding == "greedy":
            s["temperature"] = 0.0
        else:
            s.update(temperature=args.temperature, top_p=args.top_p, presence_penalty=args.presence_penalty)
            if args.top_k > 0:
                s["top_k"] = args.top_k
        if task in {E.TASK_OF[p] for p in E.BINARY}:
            s["logprobs"] = 20
        return SamplingParams(**s), cap


    params = [sampling(it["task"], len(p)) for it, p in zip(items, P)]
    t0 = time.time()
    gens = llm.generate([TokensPrompt(prompt_token_ids=p) for p in P], [s for s, _ in params],
                        lora_request=lora, use_tqdm=True)
    t_decode = time.time() - t0
    key = args.name.replace("/", "_")
    rows, reasoning_rows = [], []
    for it, p, (s, cap), g in zip(items, P, params, gens):
        o = g.outputs[0]
        text, extra = o.text, {}
        if args.thinking:
            # Split at the last </think> token: the answer is what follows; the reasoning goes to
            # reasoning.jsonl. Without a closing </think> there is no answer.
            tid = list(o.token_ids)
            cut = max((i for i, t in enumerate(tid) if t == think_end), default=None)
            if cut is None:
                extra = dict(reasoning_tokens=len(tid), answer_tokens=0)
                text = ""
            else:
                text = tok.decode(tid[cut + 1:], skip_special_tokens=True).strip()
                extra = dict(reasoning_tokens=cut, answer_tokens=len(tid) - cut - 1)
                reasoning_rows.append({"custom_id": "__".join((key, args.effort, it["task"], it["pmcid"])),
                                       "reasoning": tok.decode(tid[:cut], skip_special_tokens=True)})
        row = dict(custom_id="__".join((key, args.effort, it["task"], it["pmcid"])), pmcid=it["pmcid"],
                   task=it["task"], provider="gpu", model=args.name, effort=args.effort,
                   prompt_sha256=E.PROMPT_SHA[it["pid"]], valid_output=False, actual_model=args.model,
                   model_revision=args.revision, adapter=args.adapter, raw_text=text,
                   input_tokens=len(p), output_tokens=len(o.token_ids), cap=cap,
                   finish_reason="stop" if o.finish_reason == "stop" else "length", **extra)
        if row["finish_reason"] != "stop":
            row = dict(row, failure="incomplete")
        elif args.thinking and cut is None:
            row = dict(row, failure="no_final_answer")
        else:
            row = parse_finished(row, text)
        if ans and o.logprobs:
            first = o.logprobs[0]
            if ans["0"] in first and ans["1"] in first:
                row["p1_top20"] = 1 / (1 + math.exp(first[ans["0"]].logprob - first[ans["1"]].logprob))
        rows.append(row)

    t_p1 = 0.0
    if args.p1:
        # Two one-token requests per binary prompt, each restricted to one answer token; the raw
        # (unprocessed) log-probability of the forced token is log p(d | prompt). Prefix caching
        # makes the second prefill nearly free.
        t1 = time.time()
        binary = [i for i, it in enumerate(items) if it["pid"] in E.BINARY]
        reqs = [(i, d) for i in binary for d in "01"]
        sps = [SamplingParams(max_tokens=1, temperature=1.0, allowed_token_ids=[ans[d]], logprobs=1)
               for _, d in reqs]
        gens = llm.generate([TokensPrompt(prompt_token_ids=P[i]) for i, _ in reqs], sps,
                            lora_request=lora, use_tqdm=True)
        lp = {}
        for (i, d), g in zip(reqs, gens):
            o = g.outputs[0]
            assert o.token_ids[0] == ans[d], (o.token_ids, ans)
            lp[i, d] = o.logprobs[0][ans[d]].logprob
        for i in binary:
            l0, l1 = lp[i, "0"], lp[i, "1"]
            rows[i].update(logp0=l0, logp1=l1, p1=1 / (1 + math.exp(l0 - l1)))
        t_p1 = time.time() - t1

    with open(out / "forecasts.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if reasoning_rows:
        with open(out / "reasoning.jsonl", "w") as f:
            for r in reasoning_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))] if v else None


    lengths = {}
    for t in sorted({r["task"] for r in rows}):
        v = [r["output_tokens"] for r in rows if r["task"] == t]
        lengths[t] = dict(p50=pct(v, 0.5), p95=pct(v, 0.95), max=max(v), at_cap=sum(r["finish_reason"] == "length" for r in rows if r["task"] == t))

    valid = Counter(r["task"] for r in rows if r["valid_output"])
    fail = Counter((r["task"], r.get("failure")) for r in rows if not r["valid_output"])
    diffs = [abs(r["p1"] - r["p1_top20"]) for r in rows if "p1" in r and "p1_top20" in r]
    in_tok, out_tok = sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows)
    try:
        import torch
        gpu = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        gpu = []
    C.write_json(out / "run.json", dict(
        args=vars(args), code_git=C.git_hash(E.ROOT), versions=C.versions(),
        gpu=gpu, max_model_len=mml, caps={t: caps[t] for t in sorted({it["task"] for it in items})},
        answer_token_ids=ans, chat_template_kwargs=kw, model_registry=C.registry(args.model, args.revision),
        output_token_lengths=lengths, notes=len(ids), requests=len(rows), valid=dict(valid),
        failures={f"{t}:{k}": v for (t, k), v in fail.items()},
        p1_vs_top20_max_abs_diff=max(diffs) if diffs else None, p1_vs_top20_n=len(diffs),
        seconds_decode=round(t_decode, 1), seconds_p1=round(t_p1, 1), input_tokens=in_tok, output_tokens=out_tok,
        decode_tokens_per_s=round((in_tok + out_tok) / max(t_decode, 1e-9), 1)))
    print(json.dumps({"valid": dict(valid), "failures": len(fail), "seconds": round(t_decode + t_p1)}))
