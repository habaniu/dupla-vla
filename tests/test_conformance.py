import json

from jsonschema import Draft202012Validator

from dupla.cli import main
from dupla.conformance import GOLDEN, run_conformance

from .helpers import load


def test_conformance_and_frozen_schemas(capsys):
    assert len(run_conformance()["passed"]) == 5
    assert main(["conformance"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    schemas = GOLDEN.parents[1] / "schemas"
    assert {p.stem for p in schemas.glob("*.json")} == {
        "manifest.schema", "episode.schema", "benchmark_case.schema", "windows_index.schema"}
    for path in schemas.glob("*.json"):
        Draft202012Validator.check_schema(load(path))
