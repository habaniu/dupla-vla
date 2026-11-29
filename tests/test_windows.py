import json
import multiprocessing as mp
import shutil
import subprocess
import sys
from typing import get_type_hints

import h5py
import numpy as np
import pytest

from dupla import Dupla, WindowDataset, collate_windows
from dupla.conformance import GOLDEN
from dupla.types import (
    Batch,
    BatchObservations,
    BatchTargets,
    Window,
    WindowIndexRow,
    WindowMetadata,
    WindowObservations,
    WindowTargets,
)

from .helpers import HZ, N, SR, dump, load, save, wav


def test_variable_prefix_batches(release):
    dataset = WindowDataset(Dupla(release))
    early, late = dataset[0], dataset[2]
    np.testing.assert_equal(early["observations"],
                            dataset.release.episode("ref").window(tick=20, horizon_s=.5)["observations"])
    batch = collate_windows([early, late])["observations"]
    assert batch["rgb_lengths"].tolist() == [4, 5]
    assert batch["rgb_ticks"].tolist() == [[-1, 0, 6, 12, 20], [0, 6, 12, 20, 30]]
    assert batch["executed_action_lengths"].tolist() == [20, 30]
    assert batch["proprioception_lengths"].tolist() == [21, 31]
    np.testing.assert_array_equal(batch["rgb_frames"][0, 1:], early["observations"]["rgb_frames"])
    assert not batch["rgb_frames"][0, 0].any()
    for name, values in early["observations"]["proprioception_history"].items():
        np.testing.assert_array_equal(batch["proprioception_history"][name][0, 10:], values)
        assert not batch["proprioception_history"][name][0, :10].any()


def test_robot_audio_clock_and_padding(release, tmp_path):
    component = tmp_path / "demonstrations"
    shutil.copytree(release / "demonstrations", component)
    folder = component / "episodes/solo"
    rate = 24001  # One tick spans either 1200 or 1201 whole PCM samples.
    count = N * rate // HZ
    robot_pcm = (1 + np.arange(count, dtype=np.int32) % 1000).astype(np.int16)
    wav(folder / "robot.wav", robot_pcm, rate)
    wav(folder / "user.wav", -robot_pcm, rate)
    meta = json.loads((folder / "episode.json").read_text())
    meta["clock"].update(audio_sample_rate=rate, audio_samples=count)
    dump(folder / "episode.json", meta)

    episode = Dupla(component).episode("solo")
    windows = [episode.window(tick=k, horizon_s=1 / HZ) for k in range(N)]
    for k, window in enumerate(windows):
        split = k * rate // HZ
        stop = (k + 1) * rate // HZ
        assert window["audio_end_sample"] == split
        np.testing.assert_array_equal(window["observations"]["user_audio"], -robot_pcm[:split])
        np.testing.assert_array_equal(window["targets"]["robot_audio"], robot_pcm[split:stop])
    np.testing.assert_array_equal(np.concatenate([w["targets"]["robot_audio"] for w in windows]), robot_pcm)
    assert not windows[0]["targets"]["action_mask"][0]

    batch = collate_windows([windows[0], windows[19]])
    pcm = batch["targets"]["robot_audio"]
    assert pcm.shape == (2, 1201) and pcm.dtype == np.int16
    assert batch["targets"]["robot_audio_lengths"].tolist() == [1200, 1201]
    assert pcm[0, -1] == 0 and pcm[1, -1] == robot_pcm[rate - 1]


def test_index_and_collate(release):
    data = Dupla(release)
    windows = WindowDataset(data, history_s=.5)
    assert len(windows) == 3 and len(WindowDataset(data, coarse_category="switch")) == 2
    assert windows.sampling_weights({"switch": 2, "switch_destination": 4}).tolist() == [1, 4, 2]
    batch = collate_windows([windows[0], windows[2]])
    assert batch["observations"]["rgb"].shape == (2, 2, 256, 256, 3)
    assert batch["observations"]["user_audio_lengths"].tolist() == [24000, 36000]
    assert not batch["observations"]["user_audio"][0, 24000:].any()
    assert batch["targets"]["action_mask"].dtype == np.bool_
    resized = WindowDataset(data, transform=lambda item: {
        **item, "observations": {**item["observations"], "rgb": item["observations"]["rgb"][:, :64, :64]}
    })[0]
    with pytest.raises(ValueError, match="image"):
        collate_windows([windows[0], resized])


def test_fallback_mask_sliding(release, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(release / "demonstrations", root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest.pop("windows_index")
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "windows.jsonl").unlink()
    generated = WindowDataset(root, ["solo"], history_s=.5, horizon_s=.5, stride_s=.1)
    assert [r["decision_tick"] for r in generated.index] == list(range(4, 31, 2))
    assert generated.categories(0) == (None, None)
    assert generated.sampling_weights({"switch": 99}).tolist() == [1] * len(generated)
    early = Dupla(root).episode("solo").window(tick=0, history_s=.5, horizon_s=.5)
    batch = collate_windows([early, generated[0]])
    assert batch["observations"]["executed_action_lengths"].tolist() == [0, 4]
    assert batch["observations"]["history_rgb_mask"].tolist() == [False, True]


def test_generic_state_collation_and_torch(golden_copy):
    pytest.importorskip("torch")
    from dupla.torch import collate_torch_windows
    root = golden_copy
    p = root/"demonstrations/manifest.json"
    manifest = load(p)
    manifest["state_specs"]["fixture_cartesian"]["fields"]["switch_closed"] = {
        "shape": [], "dtype": "bool", "unit": "boolean", "frame": "switch"}
    save(p, manifest)
    ep = Dupla(root)["reference"]
    with h5py.File(ep.root/"trajectory.h5", "r+") as h:
        h["states/switch_closed"] = np.arange(ep.steps+1) > 3
    a, b = (ep.window(tick=k, history_s=0.2, horizon_s=0.1) for k in (1,5))
    batch = collate_windows([a,b]); torch = collate_torch_windows([a,b])
    obs = batch["observations"]
    np.testing.assert_equal(obs["proprioception_lengths"], [2,3])
    np.testing.assert_equal(obs["robot_audio_lengths"], [100,500])
    np.testing.assert_equal(obs["proprioception_history"]["switch_closed"],
                            torch["observations"]["proprioception_history"]["switch_closed"].numpy())
    assert obs["robot_text"] == torch["observations"]["robot_text"]
    incompatible = {**a, "state_spec": {"fields":{}}}
    with pytest.raises(ValueError, match="state specs"):
        collate_windows([a,incompatible])


def test_torch_weighted_cpu_update(release):
    torch = pytest.importorskip("torch")
    from dupla.torch import TorchWindowDataset, build_category_sampler, collate_torch_windows

    dataset = TorchWindowDataset(Dupla(release))
    sampler = build_category_sampler(dataset, {"ordinary": 0, "switch": 2, "switch_destination": 3},
                                     num_samples=2, generator=torch.Generator().manual_seed(7))
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2, sampler=sampler,
                                                   collate_fn=collate_torch_windows)))
    assert all(row["coarse_category"] == "switch" for row in batch["metadata"])
    obs = batch["observations"]
    assert obs["rgb_frames"].dtype == torch.uint8
    assert torch.equal(obs["rgb_ticks"][:, -1], obs["rgb_tick"])
    assert torch.equal(obs["executed_action_lengths"], batch["decision_ticks"])
    assert torch.equal(obs["proprioception_lengths"], batch["decision_ticks"] + 1)
    for name, current in obs["proprioception"].items():
        assert torch.equal(obs["proprioception_history"][name][:, -1], current)
    assert batch["targets"]["expert_actions"].device.type == "cpu"
    speech = batch["targets"]["robot_audio"]
    assert speech.dtype == torch.int16 and speech.shape == (2, SR // 2)
    assert batch["targets"]["robot_audio_lengths"].tolist() == [SR // 2, SR // 2]
    assert obs["robot_audio"].dtype == torch.int16 and obs["robot_text"] == [[], []]
    inputs = batch["observations"]["executed_actions"][:, -1:].float()
    targets = batch["targets"]["expert_actions"].float()
    mask = batch["targets"]["action_mask"]
    model = torch.nn.Linear(7, 7)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-6)
    old = model.weight.detach().clone()
    predicted = model(inputs).expand_as(targets)
    loss = (predicted[mask] - targets[mask]).square().mean()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and not torch.equal(model.weight, old)


@pytest.mark.parametrize("method", [m for m in ("fork", "spawn") if m in mp.get_all_start_methods()])
def test_primed_torch_workers(method):
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader
    from dupla.torch import TorchWindowDataset, collate_torch_windows

    release = Dupla(GOLDEN)
    windows = TorchWindowDataset(release, episode_ids=["reference"])
    items = [windows[i] for i in range(len(windows))]
    loader = DataLoader(windows, batch_size=2, num_workers=2, multiprocessing_context=method,
                        collate_fn=collate_torch_windows, timeout=30)
    offset = 0
    for batch in loader:
        size = len(batch["episode_ids"])
        expected = collate_torch_windows(items[offset:offset + size])
        assert batch["episode_ids"] == expected["episode_ids"]
        for group, fields in [("observations", ("rgb_frames", "user_audio")), ("targets", ("expert_actions", "robot_audio"))]:
            for key in fields:
                np.testing.assert_array_equal(batch[group][key].numpy(), expected[group][key].numpy())
        offset += size
    assert offset == len(items)


def test_dataloader_workers_and_episode_lru_bounds():
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader
    from dupla.torch import TorchWindowDataset, collate_torch_windows

    ds = Dupla(GOLDEN)
    for ep_id in ds._episode_ids:
        _ = ds.episode(ep_id)
    assert len(ds._episode_cache) == len(ds._episode_ids)
    assert len(ds._episode_cache) <= 256

    torch_ds = TorchWindowDataset(ds, episode_ids=["reference", "intervention"])
    dl = DataLoader(torch_ds, batch_size=2, shuffle=True, num_workers=2, collate_fn=collate_torch_windows)
    batches = list(dl)
    total = sum(len(b["episode_ids"]) for b in batches)
    assert total == len(torch_ds)
    assert isinstance(batches[0]["targets"]["expert_actions"], torch.Tensor)


def test_window_and_batch_types(release):
    for root in (release, GOLDEN):
        windows = WindowDataset(root)
        window = windows[0]
        batch = collate_windows([window])
        for data, shape in [
            (window, Window), (window["observations"], WindowObservations),
            (window["targets"], WindowTargets), (window["metadata"], WindowMetadata),
            (batch, Batch), (batch["observations"], BatchObservations), (batch["targets"], BatchTargets),
        ]:
            assert type(data) is dict and data.keys() == get_type_hints(shape).keys()
        assert isinstance(window["state_spec"], dict)
        assert window["observations"]["user_audio"].dtype == np.int16
        assert batch["targets"]["robot_speaking"].dtype == np.bool_
        assert isinstance(batch["targets"]["robot_text"][0], list)
    assert WindowIndexRow.__optional_keys__ == {"event_tags"}
    assert "event_tags" not in WindowDataset(GOLDEN).index[0]


def test_torch_batch_types():
    torch = pytest.importorskip("torch")
    from dupla.torch import TorchBatch, TorchBatchObservations, TorchBatchTargets, collate_torch_windows

    window = WindowDataset(GOLDEN)[0]
    batch = collate_torch_windows([window])
    for data, shape in [(batch, TorchBatch), (batch["observations"], TorchBatchObservations),
                        (batch["targets"], TorchBatchTargets)]:
        assert data.keys() == get_type_hints(shape).keys()
    assert isinstance(batch["targets"]["robot_audio"], torch.Tensor)
    assert batch["metadata"][0] is window["metadata"]
    assert isinstance(batch["metadata"][0]["ground_truth"]["contact"]["ticks"], np.ndarray)


def test_types_import_without_torch():
    subprocess.run([sys.executable, "-c", """
import sys
class NoTorch:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] == 'torch':
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoTorch())
import dupla.types
"""], check=True)


def test_collate_requires_complete_windows():
    window = WindowDataset(GOLDEN)[0]
    fields = {
        None: ("state_spec_id", "state_spec"),
        "observations": ("rgb_frames", "rgb_ticks", "proprioception_history", "robot_audio", "user_text", "robot_text"),
        "targets": ("robot_audio", "robot_text", "robot_speaking"),
    }
    for group, keys in fields.items():
        for key in keys:
            item = window.copy()
            row = item if group is None else item[group].copy()
            if group is not None:
                item[group] = row
            del row[key]
            with pytest.raises(KeyError) as exc:
                collate_windows([item])
            assert exc.value.args == (key,)


def test_indexed_window_reuses_its_validated_row(monkeypatch):
    windows = WindowDataset(GOLDEN, episode_ids=["reference"])
    expected = windows.release["reference"].window_at(2, horizon_ticks=1)

    class UnreadableIndex(dict):
        def get(self, *args):
            raise AssertionError("indexed reads must use their own row")

    monkeypatch.setattr(windows.release, "window_index", UnreadableIndex())
    np.testing.assert_equal(windows[2], expected)
