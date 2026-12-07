"""Prepare the encounter-selection and source-evidence extraction requests."""

import json

from .batch import manifests, prepare_shards


def prepare_initial(root, cfg, cases):
    registered = set()
    for folder, m in manifests(root):
        if m["stage"] == 1 and m["kind"] == "original":
            assert not registered.intersection(
                m["pmcids"]
            ), "Duplicate original registration"
            registered.update(m["pmcids"])
    assert registered.issubset({r["pmcid"] for r in cases})
    remaining = [
        {"pmcid": r["pmcid"], "text": r["content"]}
        for r in cases
        if r["pmcid"] not in registered
    ]
    if remaining:
        prepare_shards(root, 1, remaining, cfg)
        print(
            json.dumps(
                {
                    "event": "prepared",
                    "source_cases": len(cases),
                    "new_inputs": len(remaining),
                    "stage_1_shards": sum(m["stage"] == 1 for f, m in manifests(root)),
                }
            ),
            flush=True,
        )
