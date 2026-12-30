"""Regenerate the local editor schema with python -m src.config.schema."""

import json

from .settings import PROJECT, ExperimentConfig


def editor_schema() -> dict:
    schema = ExperimentConfig.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["properties"]["$schema"] = {"type": "string"}
    schema["properties"]["extends"] = {
        "type": "string",
        "minLength": 1,
        "description": "相对于本文件的完整配置路径。只允许一层继承。",
    }
    # An overlay may omit any required field supplied by the base file.
    schema["if"] = {"not": {"required": ["extends"]}}
    schema["then"] = {
        "required": schema.pop("required"),
        "properties": {
            "experiment": {"required": schema["$defs"]["Experiment"].pop("required")}
        },
    }
    # A child can override just gamma or patience. Validate the full tagged
    # variant only in standalone files (and at runtime after inheritance).
    scheduler = schema["properties"]["scheduler"]
    variants = scheduler.pop("oneOf")
    scheduler["anyOf"] = variants
    complete = []
    for ref in variants:
        section = schema["$defs"][ref["$ref"].rsplit("/", 1)[1]]
        complete.append({**ref, "required": section.pop("required", ["name"])})
    schema["then"]["properties"]["scheduler"] = {"oneOf": complete}
    return schema


if __name__ == "__main__":
    target = PROJECT / "configs" / "experiment.schema.json"
    target.write_text(
        json.dumps(editor_schema(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
