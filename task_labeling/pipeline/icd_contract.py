import re

CONF = {"low": 0, "medium": 1, "high": 2}

SCHEMA = {
    "type": "object",
    "properties": {
        "split_performed": {"type": "boolean"},
        "split_reason": {"type": "string"},
        "split_confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "components": {
            "type": "array",
            "minItems": 1,
            "maxItems": 2,
            "items": {
                "type": "object",
                "properties": {
                    "diagnosis_component": {"type": "string"},
                    "icd_code": {"type": "string"},
                    "icd_description": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "selection_reason": {"type": "string"},
                },
                "required": [
                    "diagnosis_component",
                    "icd_code",
                    "icd_description",
                    "confidence",
                    "selection_reason",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["split_performed", "split_reason", "split_confidence", "components"],
    "additionalProperties": False,
}

TOOL = {
    "type": "function",
    "function": {
        "name": "search_local_magic_index",
        "description": "Search the unified local SNOMED and ICD lexical index. Query is one concise formal ICD/SNOMED-style diagnosis candidate.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def norm(query):
    return " ".join(sorted(re.findall(r"[a-z0-9]+", query.casefold())))


def validate(selection, observed):
    if not isinstance(selection, dict) or set(selection) != set(SCHEMA["required"]):
        raise ValueError("Unexpected ICD selection fields")
    if (
        type(selection["split_performed"]) is not bool
        or not isinstance(selection["split_reason"], str)
        or selection["split_confidence"] not in CONF
    ):
        raise ValueError("Invalid ICD split fields")
    components = selection["components"]
    if not isinstance(components, list) or len(components) != (
        2 if selection["split_performed"] else 1
    ):
        raise ValueError("ICD component count disagrees with split decision")
    allowed = {(str(x["icd_code"]).upper(), x["icd_description"]) for x in observed}
    for comp in components:
        if not isinstance(comp, dict) or set(comp) != set(
            SCHEMA["properties"]["components"]["items"]["required"]
        ):
            raise ValueError("Unexpected ICD component fields")
        if (
            not all(isinstance(value, str) for value in comp.values())
            or comp["confidence"] not in CONF
        ):
            raise ValueError("Invalid ICD component fields")
        comp["icd_code"] = comp["icd_code"].upper()
        if (comp["icd_code"], comp["icd_description"]) not in allowed:
            raise ValueError(
                "Code-description pair not returned by same-run local tool"
            )
    if len(components) == 2 and components[0]["icd_code"] == components[1]["icd_code"]:
        first, second = components
        first["diagnosis_component"] += "; " + second["diagnosis_component"]
        first["confidence"] = min(
            [first["confidence"], second["confidence"]], key=CONF.get
        )
        first["selection_reason"] += (
            " Duplicate component collapsed: " + second["selection_reason"]
        )
        selection.update(
            split_performed=False,
            split_reason=selection["split_reason"]
            + " Wrapper collapsed duplicate ICD codes into one component.",
            split_confidence="low",
            components=[first],
        )
    selection["overall_confidence"] = min(
        [selection["split_confidence"]]
        + [c["confidence"] for c in selection["components"]],
        key=CONF.get,
    )
    return selection
