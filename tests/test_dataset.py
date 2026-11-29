import multiprocessing as mp
import shutil
import threading

import numpy as np
import pytest

from dupla import Dupla
from dupla.conformance import GOLDEN


def test_shared_pairs_and_causal_window(release):
    data = Dupla(release)
    assert data.get_family_ids(source_kind="demo") == ["single", "multi"]
    assert data.pairs_of("ref") == ("pair-alt1", "pair-alt2")
    assert data.load_family("single")["pair_ids"] == []
    assert data.get_episode_ids(family_id="multi", paradigm="direct_switch") == ["alt1", "alt2"]
    episode = data.pair_episodes("pair-alt1")["intervention"]
    assert episode.control_hz == 20 and episode.event_audio("u0").shape == (110,)
    assert episode.frame_at(19)[0].shape == (2, 256, 256, 3)
    assert episode.frame_at(19)[1] == 12
    window = episode.window(tick=20, history_s=.5, horizon_s=.5)
    obs, target = window["observations"], window["targets"]
    assert obs["rgb_tick"] == 20 and obs["history_rgb_tick"] == 6
    assert window["metadata"]["fine_category"] == "switch_destination"
    np.testing.assert_array_equal(obs["user_audio"], episode.audio("user")[:24000])
    with episode.open_trajectory() as handle:
        np.testing.assert_array_equal(obs["executed_actions"], handle["executed_actions"][10:20])
        np.testing.assert_array_equal(obs["proprioception"]["eef_pos"], handle["states/eef_pos"][20])
        np.testing.assert_array_equal(target["expert_actions"], handle["actions"][20:30])
    assert not {"expert_actions", "action_mask", "phase", "event_tags"}.intersection(obs)
    with pytest.raises(ValueError, match="align"):
        episode.window(t=.11, horizon_s=.5)


def test_asset_lookup_follows_current_release(tmp_path):
    root = tmp_path / "dataset"
    shutil.copytree(GOLDEN / "demonstrations", root)
    ep = Dupla(root)["reference"]
    resource = ep.asset("user.wav")
    resource.unlink()
    with pytest.raises(FileNotFoundError):
        ep.asset("user.wav")
    with pytest.raises(ValueError, match="Invalid asset path"):
        ep.asset([])


def _read_in_child(dataset):
    assert dataset["reference"].window(tick=2, horizon_s=0.1)["decision_tick"] == 2


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_fork_during_parent_cache_use():
    ds = Dupla(GOLDEN)
    ds["reference"].frame_at(0)
    ready, released = threading.Event(), threading.Event()
    def hold_cache():
        with ds._lock:
            ready.set()
            released.wait(15)
    thread = threading.Thread(target=hold_cache)
    thread.start()
    proc = mp.get_context("fork").Process(target=_read_in_child, args=(ds,))
    try:
        assert ready.wait(5)
        proc.start()
        proc.join(5)
        assert proc.exitcode == 0, "fork worker waited on an inherited cache lock"
    finally:
        released.set()
        thread.join()
        if proc.is_alive():
            proc.terminate()
            proc.join()
