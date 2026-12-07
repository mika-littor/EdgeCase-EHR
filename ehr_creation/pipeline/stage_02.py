"""Route successful stage-one drafts into the discharge-summary rewrite."""

from .batch import prepare_shards
from .common import text_sha


def prepare_rewrites(root, cfg, stage_one, registered):
    inputs = [
        {
            "pmcid": pmcid,
            "text": outcome["model_output"],
            "parent_draft_sha256": text_sha(outcome["model_output"]),
        }
        for pmcid, outcome in stage_one.items()
        if outcome["status"] == "success" and pmcid not in registered
    ]
    if inputs:
        prepare_shards(root, 2, inputs, cfg)
