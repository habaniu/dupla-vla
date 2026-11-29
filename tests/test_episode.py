from fractions import Fraction
import inspect
import json
import os
import shutil

import h5py
import numpy as np
import pytest

from dupla import Dupla, Episode, WindowDataset, collate_windows, verify_release
from dupla._compat import expected_action_dim
from dupla._io import ticks_for
from dupla.conformance import GOLDEN

from .helpers import HZ, SR


def test_tick_window_api():
    release = Dupla(GOLDEN)
    episode = release["reference"]
    assert isinstance(episode.control_rate, Fraction)
    assert episode.control_rate == Fraction(str(episode.control_hz))
    assert list(inspect.signature(Episode.window_at).parameters) == [
        "self", "tick", "history_ticks", "horizon_ticks",
    ]
    for history in (None, 0, 1, 20):
        by_tick = episode.window_at(np.int64(2), history_ticks=history, horizon_ticks=1)
        seconds = None if history is None else history / episode.control_rate
        np.testing.assert_equal(by_tick, episode.window(tick=2, history_s=seconds, horizon_s=1 / episode.control_rate))
    windows = WindowDataset(release, episode_ids=["reference"])
    np.testing.assert_equal(windows[2], episode.window_at(2, horizon_ticks=1))
    for tick, history, horizon in [(True, None, 1), (1.5, None, 1), (-1, None, 1), (2, -1, 1),
                                   (2, False, 1), (2, None, 0), (2, None, 1.5), (episode.steps, None, 1)]:
        with pytest.raises(ValueError, match="reference"):
            episode.window_at(tick, history_ticks=history, horizon_ticks=horizon)


def test_changed_future_changes_supervision_only(release):
    branches = Dupla(release).pair_episodes("pair-alt1")
    ref, alt = branches["reference"], branches["intervention"]
    left = ref.window(tick=20, horizon_s=.5)
    right = alt.window(tick=20, horizon_s=.5)

    assert ref.audio("user", SR, SR + 1)[0] != alt.audio("user", SR, SR + 1)[0]
    assert not np.array_equal(left["targets"]["expert_actions"], right["targets"]["expert_actions"])
    assert left["metadata"]["event_tags"] != right["metadata"]["event_tags"]
    assert set(right["observations"]) == {
        "user_audio", "rgb", "rgb_tick", "history_rgb", "history_rgb_tick", "executed_actions", "proprioception",
        "rgb_frames", "rgb_ticks", "proprioception_history", "robot_audio", "user_text", "robot_text",
    }
    np.testing.assert_equal(left["observations"], right["observations"])
    np.testing.assert_equal(right["observations"], alt.window(tick=20, horizon_s=.25)["observations"])
    np.testing.assert_array_equal(left["targets"]["robot_audio"], np.zeros(SR // 2, dtype=np.int16))
    np.testing.assert_array_equal(right["targets"]["robot_audio"], alt.audio("robot", SR, SR + SR // 2))
    assert right["targets"]["robot_audio"][0] != 0
    batch = collate_windows([left, right])
    np.testing.assert_array_equal(batch["observations"]["robot_audio"][0], ref.audio("robot", 0, SR))
    assert batch["targets"]["robot_audio_lengths"].tolist() == [SR // 2, SR // 2]
    np.testing.assert_array_equal(batch["targets"]["robot_audio"][0], left["targets"]["robot_audio"])
    np.testing.assert_array_equal(batch["targets"]["robot_audio"][1], right["targets"]["robot_audio"])


def test_observed_prefix_and_explicit_lookback(release):
    episode = Dupla(release).episode("solo")
    frames, capture_ticks = episode.rgb_frames()
    # The camera captured at 0, 6, 12, ...; there is no new frame at decision 19.
    for duration, start, frame_start in ((None, 0, 0), (.5, 9, 1), (0, 19, 2)):
        window = episode.window(tick=19, history_s=duration, horizon_s=.5)
        obs = window["observations"]
        assert window["history_start_tick"] == start
        np.testing.assert_array_equal(obs["rgb_ticks"], capture_ticks[frame_start:3])
        np.testing.assert_array_equal(obs["rgb_frames"], frames[frame_start:3])
        np.testing.assert_array_equal(obs["rgb"], frames[2])
        assert not np.shares_memory(obs["rgb_frames"], frames)
        assert not np.shares_memory(obs["rgb_ticks"], capture_ticks)
        assert len(obs["user_audio"]) == 19 * SR // HZ
        with episode.open_trajectory() as data:
            np.testing.assert_array_equal(obs["executed_actions"], data["executed_actions"][start:19])
            for name, values in obs["proprioception_history"].items():
                state = data[episode.state_paths[name]]
                np.testing.assert_array_equal(values, state[start:20])
                np.testing.assert_array_equal(obs["proprioception"][name], state[19])

    initial = episode.window(tick=0)["observations"]
    assert initial["rgb_ticks"].tolist() == [0] and initial["history_rgb"] is None
    assert initial["executed_actions"].shape == (0, 7)
    assert initial["proprioception_history"]["eef_pos"].shape == (1, 3)


def test_window_durations_allow_float_representation_error():
    release = Dupla(GOLDEN)
    episode = release["so100"]
    native_step = Fraction(1, 30)
    expected = episode.window(tick=1, history_s=native_step, horizon_s=native_step)
    for seconds in (1 / 30, np.float32(1 / 30)):
        result = episode.window(t=seconds, history_s=seconds, horizon_s=seconds)
        np.testing.assert_equal(result, expected)
    assert release["reference"].window(t=0.1 + 0.2, horizon_s=0.1)["decision_tick"] == 3
    for off_grid in (1 / 30 + 1e-6, native_step + Fraction(1, 10**20)):
        with pytest.raises(ValueError, match="horizon_s must align"):
            episode.window(tick=1, horizon_s=off_grid)


def test_ticks_for_edge_cases():
    rate = Fraction(30, 1)
    assert ticks_for(0.0, rate, "t") == 0
    assert ticks_for(0, rate, "t") == 0
    assert ticks_for(np.float32(1 / 30), rate, "t") == 1
    assert ticks_for(0.1 + 0.2, Fraction(10, 1), "t") == 3
    for bad in (float("nan"), float("inf"), float("-inf"), True, False, -0.1, 1 / 30 + 1e-6):
        with pytest.raises(ValueError):
            ticks_for(bad, rate, "t")


def test_trajectory_signature_identifies_open_file(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(GOLDEN / "demonstrations", root)
    ep = Dupla(root)["so100"]
    source = ep.root / "trajectory.h5"
    replacement = source.with_suffix(".next")
    shutil.copyfile(source, replacement)
    with h5py.File(replacement, "r+") as handle:
        del handle["action_mask"]
        handle.create_dataset("action_mask", data=np.ones(ep.steps, dtype=np.float32))
    with ep.open_trajectory() as original:
        os.replace(replacement, source)
        ep._check_trajectory(original)
    with pytest.raises(ValueError, match="boolean mask"):
        ep.action_mask()


def test_state_and_sparse_axes_stay_off_policy():
    release = Dupla(GOLDEN)
    ep = release["reference"]
    a, b = ep.ground_truth(1,3), ep.ground_truth(3,8)
    np.testing.assert_equal(a["object_pose"], [1,2,3])
    np.testing.assert_equal(a["contact"]["ticks"], [1])
    np.testing.assert_equal(b["contact"]["ticks"], [3,3,8])
    np.testing.assert_equal(b["contact"]["values"], [2,3,4])
    assert len(a["phase"]) == 2
    for e in (ep, release["so100"]):
        w = e.window(tick=1, horizon_s=1/e.control_rate)
        assert not {"ground_truth","events","phase","expert_actions"} & w["observations"].keys()
    assert release["so100"].ground_truth() == {}


@pytest.mark.parametrize("fault", ["undeclared", "interval", "event", "state"])
def test_rejects_wrong_gt_axis_or_length(golden_copy, fault):
    root = golden_copy
    ep = Dupla(root)["reference"]
    with h5py.File(ep.root/"trajectory.h5","r+") as h:
        gt = h["ground_truth"]
        if fault == "undeclared":
            gt["unlisted"] = np.zeros(ep.steps)
        elif fault == "event":
            gt["contact/ticks"][1] = 99
        else:
            name = "phase" if fault == "interval" else "object_pose"
            del gt[name]
            gt[name] = np.zeros(ep.steps-1)
    with pytest.raises(ValueError):
        ep.ground_truth()


def test_action_spec_dimension_mismatch(tmp_path):
    assert expected_action_dim({"dimensions": ["x", "y"]}) == 2
    assert expected_action_dim({"dim": 7}) == 7
    with pytest.raises(ValueError, match="disagrees"):
        expected_action_dim({"dimensions": ["x", "y"], "dim": 3})

    root = tmp_path / "bad_dim"
    shutil.copytree(GOLDEN / "demonstrations", root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for spec in manifest["action_specs"].values():
        if "dimensions" in spec:
            spec["dimensions"].append("extra_unused_dim")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    ds = Dupla(root)
    ep = ds[0]
    with pytest.raises(ValueError, match="disagrees with action_spec"):
        ep.verify_streams()
    report = verify_release(root)
    assert not report["ok"]
    assert any("disagrees with action_spec" in msg for msg in report["errors"])
