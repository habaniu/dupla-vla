"""Validate serialized DUPLA v0.1 records."""
from functools import lru_cache
from importlib import resources
import json

from jsonschema import Draft202012Validator


def versions(component):
    return (f"dupla-{component}/0.1",)


@lru_cache(maxsize=4)
def _validator(name):
    path = resources.files("dupla").joinpath("schemas", f"{name}.schema.json")
    return Draft202012Validator(json.loads(path.read_text(encoding="utf-8")))


def validate(name, record):
    """Raise ValueError with the failing location in a v0.1 serialized record."""
    validator = _validator(name)
    # Dispatch the manifest union before validation to retain useful field errors.
    if name == "manifest":
        component = {"dupla-dataset/0.1": "demonstrations", "dupla-benchmark/0.1": "benchmark",
                     "dupla-shards/0.1": "shards"}.get(record.get("schema"))
        if component:
            validator = validator.evolve(schema={"$ref": f"#/$defs/{component}"})
    error = next(validator.iter_errors(record), None)
    if error is not None:
        raise ValueError(f"{name} {error.json_path}: {error.message}")
