import json
import shutil

import h5py
import numpy as np
import pytest

from dupla import Benchmark, Dupla
from dupla.cli import main

from .helpers import load, save


def test_invalid_milestone_is_rejected(release, tmp_path):
    root = tmp_path / "benchmark"
    shutil.copytree(release / "benchmark", root)
    path = root / "cases/case-0.json"
    payload = load(path)
    payload["rules"]["milestones"][0]["check"] = "unsupported_check"
    save(path, payload)
    with pytest.raises(ValueError, match="benchmark_case"):
        Benchmark(root)["case-0"]


def test_alignment_audit_and_declared_state_validation(release, tmp_path, capsys):
    root = tmp_path / "demonstrations"
    shutil.copytree(release / "demonstrations", root)
    path = root / "episodes/solo/episode.json"
    data = load(path)
    data["events"][0]["text"] += " Missing."
    save(path, data)
    ep = Dupla(root)["solo"]
    assert ep.window(tick=1, horizon_s=0.05)["observations"]["user_text"] == ep.words("user", 1200)
    assert main(["verify", str(root)]) == 1
    assert any("solo/u0: word_alignment disagrees" in s for s in json.loads(capsys.readouterr().out)["errors"])
    with h5py.File(ep.root / "trajectory.h5", "r+") as h5:
        del h5["states/eef_pos"]
        h5["states/eef_pos"] = np.zeros(ep.steps + 1, dtype=bool)
    with pytest.raises(ValueError, match="eef_pos disagrees with state_spec"):
        ep.window(tick=1, horizon_s=0.05)
