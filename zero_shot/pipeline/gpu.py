"""Run the recorded local checkpoints with native chat templates on CUDA."""

from .common import load, rows, save, sha, write_rows
from .predictions import identity, parse_finished
from .requests import body_hash


def load_model(part):
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    if not torch.cuda.is_available():
        raise ValueError("The local forecast settings require CUDA GPUs.")
    common = {"revision": part["revision"], "trust_remote_code": False}
    gemma = part["kind"] == "gemma"
    if gemma:
        from transformers import Gemma4ForConditionalGeneration

        adapter = AutoProcessor.from_pretrained(part["model"], **common)
        tokenizer = adapter.tokenizer
        model_class = Gemma4ForConditionalGeneration
    else:
        adapter = tokenizer = AutoTokenizer.from_pretrained(part["model"], **common)
        model_class = AutoModelForCausalLM
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_class.from_pretrained(
        part["model"],
        **common,
        dtype=torch.bfloat16,
        device_map="balanced",
        max_memory={
            i: int(torch.cuda.get_device_properties(i).total_memory * 0.87)
            for i in range(torch.cuda.device_count())
        },
        low_cpu_mem_usage=True,
        use_safetensors=True,
        attn_implementation="sdpa",
    ).eval()
    if any(
        str(device) in {"cpu", "disk", "meta"}
        for device in model.hf_device_map.values()
    ):
        raise ValueError("The checkpoint did not fit on the available GPUs.")
    return torch, adapter, tokenizer, model


def generate(runtime, part, request):
    torch, adapter, tokenizer, model = runtime
    if part.get("num_return_sequences", 1) != 1:
        raise ValueError("Local forecasts require exactly one sequence per request.")
    body = request["body"]
    gemma = part["kind"] == "gemma"
    options = {
        "tokenize": True,
        "add_generation_prompt": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    if gemma:
        options["enable_thinking"] = part["effort"] == "on"
    messages = (
        body["messages"] if gemma else [{"role": "user", "content": body["prompt"]}]
    )
    inputs = adapter.apply_chat_template(messages, **options)
    index = inputs["input_ids"].shape[-1]
    device = model.get_input_embeddings().weight.device
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    generation = {
        "max_new_tokens": part["cap"],
        "do_sample": part["do_sample"],
        "num_return_sequences": 1,
        "pad_token_id": tokenizer.pad_token_id,
        "return_dict_in_generate": True,
    }
    if part["do_sample"]:
        generation.update(temperature=part["temperature"], top_p=part["top_p"])
        torch.manual_seed(part["seed"])
        torch.cuda.manual_seed_all(part["seed"])
    with torch.inference_mode():
        output = model.generate(**inputs, **generation).sequences[0, index:]
    tokens = output.tolist()
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos or []
    raw_text = tokenizer.decode(tokens, skip_special_tokens=True)
    result = identity(part, request["custom_id"])
    result.update(
        body_sha256=request["body_sha256"],
        actual_model=part["model"],
        model_revision=part["revision"],
        raw_text=raw_text,
        raw_with_special_tokens=tokenizer.decode(tokens, skip_special_tokens=False),
        raw_generated_token_ids=tokens,
        input_tokens=index,
        output_tokens=len(tokens),
        finish_reason="stop" if tokens and tokens[-1] in eos else "length",
    )
    if gemma:
        try:
            result["native_response"] = adapter.parse_response(
                output, prefix=inputs["input_ids"][0]
            )
            content = result["native_response"].get("content")
            if not isinstance(content, (str, list)):
                raise ValueError("Gemma returned no native response text.")
            result["raw_text"] = (
                content
                if isinstance(content, str)
                else "".join(
                    block.get("text", "")
                    for block in content
                    if block.get("type") == "text"
                )
            )
        except Exception as error:
            return dict(result, failure="native_decode_error", detail=str(error))
    if result["finish_reason"] != "stop":
        return dict(result, failure="incomplete")
    return parse_finished(result, result["raw_text"])


def run(root, parts):
    runtime, loaded = None, None
    for part in sorted(parts, key=lambda item: item["model"]):
        path = root / part["file"]
        if (path.parent / "collected.json").exists():
            continue

        def predictions():
            nonlocal runtime, loaded
            for request in rows(path):
                if body_hash(request["body"]) != request["body_sha256"]:
                    raise ValueError("A local forecast request body changed.")
                saved = path.parent / "responses" / (request["custom_id"] + ".json")
                result = load(saved)
                if result:
                    if (
                        result["custom_id"] != request["custom_id"]
                        or result["body_sha256"] != request["body_sha256"]
                    ):
                        raise ValueError(
                            "A saved local response does not match its request."
                        )
                else:
                    if loaded != part["model"]:
                        runtime = None
                        runtime = load_model(part)
                        loaded = part["model"]
                    result = generate(runtime, part, request)
                    save(saved, result)
                yield result

        target = path.parent / "predictions.jsonl"
        write_rows(target, predictions())
        valid = sum(row["valid_output"] for row in rows(target))
        save(
            path.parent / "collected.json",
            {
                "received": part["requests"],
                "valid": valid,
                "requests_sha256": part["sha256"],
                "sha256": {target.name: sha(target)},
            },
        )
