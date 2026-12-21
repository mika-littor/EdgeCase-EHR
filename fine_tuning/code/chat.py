"""Chat rendering shared by training and inference, so both see identical token ids.

Mirrors zero_shot/pipeline/gpu.py: one user message holding the filled prompt, the
model's native chat template with add_generation_prompt, and enable_thinking for models whose
templates toggle thinking (Gemma 4, Qwen3.x).
"""
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

PATHS = Counter()  # how completion ids were built: "template" or "appended"


def has_thinking_toggle(model):
    m = model.lower()
    return "gemma-4" in m or re.search(r"qwen3(\.\d+)?-", m) is not None


def template_kwargs(model, thinking):
    return {"enable_thinking": bool(thinking)} if has_thinking_toggle(model) else {}


def _ids(out):
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], list):
        assert len(out) == 1
        out = out[0]
    return list(out)


def prompt_ids(tok, text, kwargs):
    return _ids(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True,
                                        add_generation_prompt=True, return_dict=True, **kwargs))


def eos_ids(model, revision, tok):
    """End-of-turn ids: generation_config.json if the checkpoint has one, else the model config
    (text config for multimodal checkpoints) and the tokenizer."""
    from transformers import AutoConfig, GenerationConfig
    try:
        eos = GenerationConfig.from_pretrained(model, revision=revision).eos_token_id
    except OSError:
        cfg = AutoConfig.from_pretrained(model, revision=revision)
        eos = getattr(cfg, "eos_token_id", None) or getattr(getattr(cfg, "text_config", None), "eos_token_id", None)
    ids = set([eos] if isinstance(eos, int) else eos or [])
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


def completion_ids(tok, text, target, kwargs, eos):
    """Token ids of the assistant turn: the target string followed by the end-of-turn token.
    Returns (prompt ids, completion ids)."""
    p = prompt_ids(tok, text, kwargs)
    full = _ids(tok.apply_chat_template(
        [{"role": "user", "content": text}, {"role": "assistant", "content": target}],
        tokenize=True, add_generation_prompt=False, return_dict=True, **kwargs))
    ends = [t for t in full if t in eos]
    if not ends:
        raise ValueError("chat template: no end-of-turn token in the conversation")
    if full[:len(p)] == p:
        c = full[len(p):]
        last = max(i for i, t in enumerate(c) if t in eos)
        PATHS["template"] += 1
        return p, c[:last + 1]
    # Thinking-toggle templates can render the generation prompt (e.g. with an empty think block)
    # differently from a finished assistant turn. Train on the exact inference-time prompt: append
    # the target and the end-of-turn token that closes the rendered assistant turn.
    PATHS["appended"] += 1
    return p, _ids(tok(target, add_special_tokens=False)) + [ends[-1]]


def answer_token_ids(tok, kwargs, eos):
    """Ids of the single tokens "0" and "1" as they begin an assistant answer."""
    out = {}
    for d in "01":
        _, c = completion_ids(tok, "x", d, kwargs, eos)
        if len(c) != 2 or tok.decode([c[0]]).strip() != d:
            raise ValueError(f'"{d}" is not a single answer token: {c} {tok.convert_ids_to_tokens(c)}')
        out[d] = c[0]
    return out


def registry(model, revision):
    """The model's entry in configs/models.json (HF commit hash and dates), checked against the revision used."""
    reg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "models.json").read_text())
    entry = reg.get(model)
    if entry and entry["revision"] != revision:
        raise ValueError(f"{model}: revision {revision} is not the registered {entry['revision']}")
    return entry


def split_thinking(text):
    """(reasoning, answer) for a thinking-mode completion; reasoning is None if no </think> closes it."""
    if "</think>" not in text:
        return None, text
    reasoning, answer = text.rsplit("</think>", 1)
    return reasoning.replace("<think>", "", 1).strip(), answer.strip()


def git_hash(path):
    try:
        h = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain"], capture_output=True,
                               text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def versions():
    import importlib.metadata as md
    out = {}
    for p in ("torch", "transformers", "vllm", "peft", "trl", "accelerate", "scikit-learn"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
