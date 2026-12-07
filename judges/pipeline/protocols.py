"""Wire formats and validators for the judges used in the manuscript."""

import hashlib
import json
import re
from textwrap import dedent

RECALL = "conclusions-recall"
PROTOCOLS = (
    RECALL,
    "diagnosis",
    "conclusions",
    "diagnosis-text-only",
    "diagnosis-original",
)
SOL = "gpt-6.2-sol"
SHORTLIST_MODELS = ("gpt-5.4", SOL)
ENDPOINT = "/v1/responses"
PROMPTS = {
    RECALL: ("conclusion_recall_developer.txt", "conclusion_recall_user.txt"),
    "diagnosis": (
        "diagnosis_shortlist.yaml",
        "diagnosis_pair_discharge_ehr.yaml",
        "diagnosis_text_only.txt",
    ),
    "conclusions": (
        "conclusion_shortlist_system.txt",
        "conclusion_shortlist_user.txt",
        "conclusion_pair_v4.yaml",
    ),
    "diagnosis-text-only": ("diagnosis_text_only.txt",),
    "diagnosis-original": ("diagnosis_original.txt",),
}
INDICES = ("list_a_index", "list_b_index")
FLAGS = ("predicted_matches", "gold_matches")
MATCH_KEYS = ("prediction_index", "reference_index", "score", "reason")
SCORE_LINE = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?SCORE(?:\*\*)?[ \t]*:[ \t]*(?:\*\*)?([1-5])(?:\*\*)?[ \t]*[.]?[ \t]*$"
)


def encode(value, compact=False):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":") if compact else None,
    )


def identifier(prefix, value, compact=False):
    return (
        prefix + hashlib.sha256(encode(value, compact).encode("utf-8")).hexdigest()[:40]
    )


def object_schema(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def format_schema(name, schema):
    return {"type": "json_schema", "name": name, "strict": True, "schema": schema}


def pair_format(name, bounds=None):
    fields = {index: {"type": "integer"} for index in INDICES}
    if bounds:
        fields = {
            index: {"type": "integer", "enum": list(range(n))}
            for index, n in zip(INDICES, bounds, strict=True)
        }
    return {
        "format": format_schema(
            name,
            object_schema(
                {
                    "candidate_pairs": {
                        "type": "array",
                        "items": object_schema(fields),
                    },
                }
            ),
        )
    }


TEXT_FORMAT = format_schema(
    "diagnosis_matches",
    object_schema(
        {
            "matches": {
                "type": "array",
                "items": object_schema(
                    {
                        "prediction_index": {"type": "integer"},
                        "reference_index": {"type": "integer"},
                        "score": {"type": "integer", "enum": [4, 5]},
                        "reason": {"type": "string"},
                    }
                ),
            }
        }
    ),
)
FLAG_SCHEMA = object_schema(
    {
        key: {"type": "array", "items": {"type": "integer", "enum": [0, 1]}}
        for key in FLAGS
    }
)


def yaml_roles(text):
    system, user = text.split("  system: |\n", 1)[1].split("  user: |\n", 1)
    return dedent(system).strip(), dedent(user.split("\nmetadata:", 1)[0]).strip()


def render(template, values):
    return re.sub(r"\{\{([A-Za-z_]+)\}\}", lambda match: values[match[1]], template)


def messages_body(system, user, tokens):
    return {
        "model": SOL,
        "reasoning": {"effort": "medium"},
        "store": False,
        "max_output_tokens": tokens,
        "input": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }


class Judges:
    def __init__(self, root, config):
        self.name = config["protocol"]
        self.shortlist_model = config["shortlist_model"]
        self.assets = {
            name: (root / "prompts" / name).read_text(encoding="utf-8")
            for name in PROMPTS[self.name]
        }
        self.roles = {
            name: yaml_roles(text)
            for name, text in self.assets.items()
            if name.endswith(".yaml")
        }

    @property
    def two_stage(self):
        return self.name in {"diagnosis", "conclusions"}

    def text_body(self, predicted, reference):
        return {
            "model": SOL,
            "reasoning": {"effort": "medium"},
            "store": False,
            "max_output_tokens": 8192,
            "instructions": self.assets["diagnosis_text_only.txt"],
            "input": encode(
                {"predicted_diagnoses": predicted, "reference_diagnoses": reference},
                True,
            ),
            "text": {"format": TEXT_FORMAT},
        }

    def input_key(self, forecast, predicted, reference):
        if self.name in {"diagnosis", "diagnosis-text-only"}:
            return identifier("j_", self.text_body(predicted, reference), True)
        return forecast

    def pair_key(self, pmcid, predicted, reference):
        values = (
            [pmcid, reference, predicted]
            if self.name == "conclusions"
            else [pmcid, predicted, reference]
        )
        return identifier("pair_", values, self.name == "conclusions")

    def body(self, stage, entry, attempt, discharge_note=None):
        if self.name == RECALL:
            reference, predictions = entry
            user = render(
                self.assets["conclusion_recall_user.txt"],
                {
                    "gold_statement": reference,
                    "predicted_statements": encode(predictions),
                },
            )
            return {
                "model": SOL,
                "reasoning": {"effort": "medium"},
                "store": False,
                "max_output_tokens": 8192,
                "input": [
                    {
                        "role": "developer",
                        "content": self.assets["conclusion_recall_developer.txt"],
                    },
                    {"role": "user", "content": user},
                ],
            }
        if stage == 1:
            a, b = entry
            if self.name == "diagnosis":
                system, user = self.roles["diagnosis_shortlist.yaml"]
                model = self.shortlist_model
                return {
                    "model": model,
                    "reasoning": {"effort": "none" if model == "gpt-5.4" else "medium"},
                    "instructions": system,
                    "input": render(user, {"LIST_A": encode(a), "LIST_B": encode(b)}),
                    "text": pair_format("candidate_pairs"),
                    "store": False,
                    "max_output_tokens": 3072,
                }
            if self.name == "conclusions":
                system = self.assets["conclusion_shortlist_system.txt"].strip()
                user = self.assets["conclusion_shortlist_user.txt"].strip()
                bounds = (len(a), len(b)) if attempt >= 4 else None
                return {
                    **messages_body(
                        system,
                        render(
                            user, {"LIST_A": encode(a, True), "LIST_B": encode(b, True)}
                        ),
                        8192,
                    ),
                    "text": pair_format("conclusion_shortlist", bounds),
                }
            if self.name == "diagnosis-text-only":
                return self.text_body(a, b)
            prompt = render(
                self.assets["diagnosis_original.txt"],
                {
                    "predicted_diagnoses": encode(a),
                    "gold_diagnoses": encode(b),
                },
            )
            return {
                "model": SOL,
                "reasoning": {"effort": "medium"},
                "store": False,
                "max_output_tokens": 8192,
                "input": [{"role": "developer", "content": prompt}],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "diagnosis_matches",
                        "schema": FLAG_SCHEMA,
                        "strict": True,
                    }
                },
            }
        _, candidate, reference = entry
        if self.name == "diagnosis":
            system, user = self.roles["diagnosis_pair_discharge_ehr.yaml"]
            if discharge_note is None:
                raise ValueError(
                    "The diagnosis-pair judge requires its corrected discharge note."
                )
            return {
                "model": SOL,
                "reasoning": {"effort": "medium"},
                "instructions": render(system, {"CASE_CONTEXT": discharge_note}),
                "input": render(
                    user,
                    {
                        "CANDIDATE_DIAGNOSIS": candidate,
                        "REFERENCE_DIAGNOSIS": reference,
                    },
                ),
                "store": False,
                "max_output_tokens": 8192,
            }
        system, user = self.roles["conclusion_pair_v4.yaml"]
        return messages_body(
            system,
            render(user, {"STATEMENT_A": reference, "STATEMENT_B": candidate}),
            4096,
        )

    def parse(self, stage, entry, text, attempt):
        if self.name == RECALL:
            if text.strip() in ("0", "1"):
                return int(text.strip())
            raise ValueError("invalid_reference_flag")
        if stage == 2:
            if self.name == "conclusions":
                if re.fullmatch(r"[1-5]", text.strip()):
                    return int(text.strip())
            else:
                matches = list(SCORE_LINE.finditer(text))
                if len(matches) == 1 and not text[matches[0].end() :].strip():
                    return int(matches[0][1])
            raise ValueError("invalid_score")
        a, b = entry
        value = json.loads(text)
        if self.two_stage:
            return shortlist(
                value,
                len(a),
                len(b),
                deduplicate=self.name == "diagnosis" and attempt >= 3,
            )
        if self.name == "diagnosis-text-only":
            return rubric_pairs(value, len(a), len(b))
        if not isinstance(value, dict) or set(value) != set(FLAGS):
            raise ValueError("invalid_flag_schema")
        for field, size in zip(FLAGS, (len(a), len(b)), strict=True):
            flags = value[field]
            if (
                not isinstance(flags, list)
                or len(flags) != size
                or any(type(v) is not int or v not in (0, 1) for v in flags)
            ):
                raise ValueError("invalid_flag_count_or_value")
        if sum(value[FLAGS[0]]) != sum(value[FLAGS[1]]):
            raise ValueError("unequal_match_counts")
        return value


def indexes(row, fields, na, nb):
    if not isinstance(row, dict):
        raise ValueError("invalid_pair_schema")
    a, b = (row[key] for key in fields)
    if type(a) is not int or type(b) is not int or not (0 <= a < na and 0 <= b < nb):
        raise ValueError("invalid_pair_index")
    return a, b


def shortlist(value, na, nb, deduplicate=False):
    if (
        not isinstance(value, dict)
        or set(value) != {"candidate_pairs"}
        or not isinstance(value["candidate_pairs"], list)
    ):
        raise ValueError("invalid_shortlist_schema")
    pairs, seen = [], set()
    for row in value["candidate_pairs"]:
        if not isinstance(row, dict) or set(row) != set(INDICES):
            raise ValueError("invalid_pair_schema")
        pair = indexes(row, INDICES, na, nb)
        if pair in seen:
            if deduplicate:
                continue
            raise ValueError("duplicate_pair")
        seen.add(pair)
        pairs.append(pair)
    return pairs


def rubric_pairs(value, na, nb):
    if (
        not isinstance(value, dict)
        or set(value) != {"matches"}
        or not isinstance(value["matches"], list)
    ):
        raise ValueError("invalid_match_schema")
    output, seen_a, seen_b = [], set(), set()
    for row in value["matches"]:
        if not isinstance(row, dict) or set(row) != set(MATCH_KEYS):
            raise ValueError("invalid_match_fields")
        a, b = indexes(row, MATCH_KEYS[:2], na, nb)
        if (
            a in seen_a
            or b in seen_b
            or type(row["score"]) is not int
            or row["score"] not in (4, 5)
            or not isinstance(row["reason"], str)
            or not row["reason"].strip()
        ):
            raise ValueError("invalid_match")
        seen_a.add(a)
        seen_b.add(b)
        output.append(row)
    return output
