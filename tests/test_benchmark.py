import copy
import json
import shutil

import numpy as np
import pytest

from dupla import Benchmark, verify_release


def test_verify_and_benchmark_export(release, tmp_path):
    report = verify_release(release)
    assert report["ok"], report
    assert report["checksums"] == 2
    assert report["training"]["pair_prefix_channels"] == 22
    benchmark = Benchmark(release)
    assert benchmark.summary()["by_axis"]["voice"] == {"seen": 1, "unseen": 1}
    assert report["benchmark"]["exposure_audit"] == {
        "voice_verified": 2, "voice_unverified": 0, "wording_verified": 2,
        "wording_unverified": 0, "script_verified": 2, "script_unverified": 0,
    }
    key, = benchmark.get_case_ids(voice="unseen", wording="seen", script="unseen")
    output = benchmark.export_subset([key], tmp_path / "subset")
    original, copy = benchmark.case(key), Benchmark(output).case(key)
    np.testing.assert_array_equal(original.initial_state(), copy.initial_state())
    np.testing.assert_array_equal(original.audio("u0")[0], copy.audio("u0")[0])
    assert original.rules == copy.rules and copy.audio_index()[0]["path"].is_file()
    assert verify_release(output)["ok"]
    with pytest.raises(FileExistsError):
        benchmark.export_subset([key], output)


def test_reject_private_fields_or_paths(release, tmp_path):
    root = tmp_path / "benchmark"
    shutil.copytree(release / "benchmark", root)
    (root / "oracle").mkdir()
    with pytest.raises(ValueError, match="Private"):
        Benchmark(root)
    (root / "oracle").rmdir()
    path = root / "cases/case-0.json"
    data = json.loads(path.read_text())
    data["assets"]["env_binding"]["spec"]["source"] = "/gemini/output/private.npy"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="non-public"):
        Benchmark(root).case("case-0")
    assert not verify_release(root)["ok"]
    data["assets"]["env_binding"]["spec"]["source"] = "libero_goal/bowl.pruned_init"
    data["assets"]["env_binding"]["spec"]["state_path"] = "../../outside.npy"
    path.write_text(json.dumps(data))
    np.save(tmp_path / "outside.npy", np.array([5, 6, 7], dtype=np.float64))
    with pytest.raises(ValueError, match="escapes"):
        Benchmark(root).case("case-0").initial_state()
