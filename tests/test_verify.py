import json
import shutil

import h5py
import numpy as np
import pytest

from dupla import Dupla, verify_release
from dupla.cli import main
from dupla.conformance import GOLDEN

from .helpers import load, save


@pytest.mark.parametrize("field", ["actions", "executed_actions", "__first_float_state__"])
def test_verify_rejects_nonfinite_trajectory(tmp_path, field):
    root = tmp_path / "release"
    shutil.copytree(GOLDEN / "demonstrations", root)
    ds = Dupla(root)
    ep = ds[0]
    target_field = field
    if field == "__first_float_state__":
        with ep.open_trajectory() as h5:
            target_field = next(path for path in ep.state_paths.values() if h5[path].dtype.kind == "f")
    with h5py.File(ep.root / "trajectory.h5", "r+") as h5:
        arr = h5[target_field][:]
        arr[0] = np.nan
        h5[target_field][...] = arr

    with pytest.raises(ValueError, match="non-finite"):
        ep.verify_streams()
    report = verify_release(root)
    assert not report["ok"]
    assert any("non-finite" in msg for msg in report["errors"])


@pytest.mark.parametrize("role", ["user", "robot"])
def test_verifier_rejects_bad_gt_reader_always_uses_alignment(golden_copy, role):
    root = golden_copy
    path = root / "demonstrations/episodes/reference/episode.json"
    data = load(path)
    event = next(ev for ev in data["events"] if ev["role"] == role)
    event["text"] += " missing!"
    save(path, data)
    ep = Dupla(root)["reference"]
    words = ep.window(tick=6, horizon_s=0.1)["observations"][role+"_text"]
    assert "missing" not in [w["word"] for w in words]
    report = verify_release(root)
    assert not report["ok"]
    assert any(f"reference/{event['id']}: word_alignment disagrees" in x for x in report["errors"])


def test_partial_verify_and_partial_info(tmp_path, two_shards, capsys):
    sharded = two_shards
    full_report = verify_release(sharded)
    assert full_report["ok"]
    assert full_report["shards_checked"] == 2

    # Remove the second shard archive: strict verify fails, partial verify succeeds.
    missing_tar = sharded / "shards/part-1.tar"
    missing_tar.unlink()
    strict_report = verify_release(sharded)
    assert not strict_report["ok"]

    partial_report = verify_release(sharded, partial=True)
    assert partial_report["ok"]
    assert partial_report["partial"] is True
    assert partial_report["shards_checked"] == 1
    assert "shards/part-1.tar" in partial_report["skipped_missing"]

    # Corrupting an existing shard MUST still fail under partial=True.
    present_tar = sharded / "shards/part-0.tar"
    with present_tar.open("r+b") as f:
        f.seek(0)
        f.write(b"\x00" * 16)
    corrupt_partial = verify_release(sharded, partial=True)
    assert not corrupt_partial["ok"]

    # Test graceful `dupla info` when manifest declares windows_index but windows.jsonl is absent.
    partial_unpacked = tmp_path / "partial_unpacked"
    shutil.copytree(GOLDEN / "demonstrations", partial_unpacked)
    win_file = partial_unpacked / "windows.jsonl"
    if win_file.exists():
        win_file.unlink()
    manifest_p = partial_unpacked / "manifest.json"
    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
    mdata["windows_index"] = "windows.jsonl"
    manifest_p.write_text(json.dumps(mdata, indent=2) + "\n", encoding="utf-8")
    assert main(["info", str(partial_unpacked)]) == 0
    info_payload = json.loads(capsys.readouterr().out)
    assert info_payload["windows_index"] is False


def test_rolling_sharded_verify_with_tmp_dir(tmp_path, two_shards):
    sharded = two_shards
    custom_tmp = tmp_path / "custom_scratch"
    rc = main(["verify", str(sharded), "--tmp-dir", str(custom_tmp)])
    assert rc == 0
    assert custom_tmp.is_dir()
    assert list(custom_tmp.iterdir()) == []


def test_attribute_error_not_swallowed_in_verify(monkeypatch):
    def broken(*args, **kwargs):
        raise AttributeError("unexpected internal attribute bug")

    monkeypatch.setattr("dupla.verify._TrainingAudit.audit_episode", broken)
    with pytest.raises(AttributeError, match="unexpected internal attribute bug"):
        verify_release(GOLDEN)


def test_exposure_conflict_and_pair_prefix(release, tmp_path):
    broken = tmp_path / "release"
    shutil.copytree(release, broken)
    case_path = broken / "benchmark/cases/case-1.json"
    data = json.loads(case_path.read_text())
    data["assets"]["audio"]["u0"]["voice"] = "speaker-train"
    case_path.write_text(json.dumps(data))
    with h5py.File(broken / "demonstrations/episodes/alt2/trajectory.h5", "r+") as handle:
        handle["executed_actions"][0, 0] = 1234
    result = verify_release(broken)
    assert not result["ok"]
    assert any("voice is seen" in value for value in result["errors"])
    assert any("pair-alt2" in value and "executed_actions" in value for value in result["errors"])


def test_index_error_keeps_observed_training_signals(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(GOLDEN / "demonstrations", root)
    index = root / "windows.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    rows[-1]["decision_tick"] = 100
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    expected = len(Dupla(root).get_episode_ids(split="train"))
    report = verify_release(root)
    assert not report["ok"]
    assert any("indexed window exceeds episode" in e for e in report["errors"])
    assert report["training"]["training_coverage"]["training_episodes"] == expected
