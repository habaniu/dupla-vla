import copy
from hashlib import sha256

import pytest

from dupla import Benchmark
from dupla._schema import validate

from .helpers import load, save


def test_generic_resource_export_evidence_and_frozen_enums(tmp_path, golden_copy):
    root = golden_copy
    asset = root/"benchmark/setup.txt"; asset.write_text("Cube at mark 1.")
    case_file = root/"benchmark/cases/move_then_stop.json"
    case = load(case_file)
    (root / "benchmark/alias.txt").symlink_to("setup.txt")
    case["assets"]["env_binding"]["resources"] = {
        "setup": {"path": "../alias.txt", "sha256": sha256(asset.read_bytes()).hexdigest()}}
    save(case_file,case)
    bench = Benchmark(root)
    out = bench.export_subset(bench.get_case_ids(), tmp_path/"subset", format_version="0.1")
    emitted = Benchmark(out)[0]
    assert emitted.resource_path("setup").read_bytes() == asset.read_bytes()
    assert emitted.milestone_result("finish", 0)["score"] is None
    assert emitted.milestone_result("finish", 0, available=["rubric_judgement"])["score"] == 0
    assert emitted.milestone_result("start", 0, available=["motion_trace"])["score"] is None
    for prop, allowed in [("check",["motion","stop","goal","clarification","cancel","return"]),
                          ("trigger",["ready","motion","paused"])]:
        for name in allowed:
            copy_case = copy.deepcopy(case)
            copy_case["rules"]["milestones"][0].update({prop:name,"goal":"A"})
            validate("benchmark_case",copy_case)
        copy_case["rules"]["milestones"][0][prop] = "robot_voiced"
        with pytest.raises(ValueError):
            validate("benchmark_case",copy_case)
    case["rules"]["concurrent_events"] = [{"event":"u0","after":"start","trigger":"robot_voiced"}]
    validate("benchmark_case",case)
    save(case_file,case)
    assert "robot_voicing" in Benchmark(root)[0].evidence()["concurrent_events"]["u0"]["missing"]
