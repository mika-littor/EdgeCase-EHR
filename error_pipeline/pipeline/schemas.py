"""Structured correction and verification response contracts."""


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def array(item):
    return {"type": "array", "items": item}


def enum(*values):
    return {"type": "string", "enum": list(values)}


STR = {"type": "string"}


CORRECTION_SCHEMA = obj(
    {
        "finding_decisions": array(
            obj(
                {
                    "finding_id": STR,
                    "decision": enum(
                        "CORRECT", "REJECT", "SOURCE_INCONSISTENCY", "UNCERTAIN"
                    ),
                    "reason": STR,
                }
            )
        ),
        "correction_groups": array(
            obj(
                {
                    "group_id": STR,
                    "finding_ids": array(STR),
                    "edits": array(
                        obj(
                            {
                                "section": STR,
                                "action": enum("REPLACE", "INSERT_AFTER"),
                                "anchor": STR,
                                "text": STR,
                            }
                        )
                    ),
                    "source_quotes": array(STR),
                    "scope_evidence": STR,
                }
            )
        ),
    }
)


VERIFICATION_SCHEMA = obj(
    {
        "group_decisions": array(
            obj(
                {
                    "group_id": STR,
                    "verdict": enum("ACCEPT", "REJECT", "UNCERTAIN"),
                    "reason": STR,
                    "original_ehr_quote": STR,
                    "candidate_ehr_quote": STR,
                    "source_quotes": array(STR),
                    "unresolved_within_group": {"type": "boolean"},
                }
            )
        )
    }
)


def contract(value, schema):
    kind = schema["type"]
    if kind == "object":
        if not isinstance(value, dict) or set(value) != set(schema["properties"]):
            raise ValueError("Unexpected object fields")
        for k, child in schema["properties"].items():
            contract(value[k], child)
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError("Expected array")
        for item in value:
            contract(item, schema["items"])
    elif kind == "string":
        if not isinstance(value, str) or (
            "enum" in schema and value not in schema["enum"]
        ):
            raise ValueError("Invalid string/enum")
    elif kind == "boolean" and type(value) is not bool:
        raise ValueError("Expected boolean")
