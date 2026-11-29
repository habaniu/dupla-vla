"""Window indexing, category weights and homogeneous NumPy batches."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Generic, TypeVar, cast, overload

import numpy as np
from numpy.typing import NDArray

from ._io import require, ticks_for
from .dataset import Dupla
from .episode import Episode
from .types import Batch, PathInput, Seconds, Window, WindowIndexRow

_T = TypeVar("_T")


class WindowDataset(Generic[_T]):
    """Map-style access to listed windows or generated fully supervised intervals."""

    @overload
    def __init__(
        self: WindowDataset[Window], release: Dupla | PathInput, episode_ids: Iterable[str] | None = None, *,
        history_s: Seconds | None = None, horizon_s: Seconds | None = None, stride_s: Seconds = 1,
        coarse_category: str | None = None, fine_category: str | None = None,
        transform: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: WindowDataset[_T], release: Dupla | PathInput, episode_ids: Iterable[str] | None = None, *,
        history_s: Seconds | None = None, horizon_s: Seconds | None = None, stride_s: Seconds = 1,
        coarse_category: str | None = None, fine_category: str | None = None,
        transform: Callable[[Window], _T],
    ) -> None: ...

    def __init__(
        self, release: Dupla | PathInput, episode_ids: Iterable[str] | None = None, *,
        history_s: Seconds | None = None, horizon_s: Seconds | None = None, stride_s: Seconds = 1,
        coarse_category: str | None = None, fine_category: str | None = None,
        transform: Callable[[Window], _T] | None = None,
    ) -> None:
        self.release = release if isinstance(release, Dupla) else Dupla(release)
        self.transform = transform
        ids = self.release.get_episode_ids(split="train") if episode_ids is None else list(episode_ids)
        require(len(set(ids)) == len(ids), "Duplicate episode IDs in the window dataset")
        self.index: list[WindowIndexRow] = []
        self._histories: dict[str, int | None] = {}
        indexed: dict[str, list[WindowIndexRow]] = defaultdict(list)
        has_index = self.release.window_index_path is not None
        self._has_window_index = has_index
        if has_index:
            for (episode_id, _, _), row in self.release.window_index.items():
                indexed[episode_id].append(row)
        for episode_id in ids:
            episode = self.release.episode(episode_id)
            rate = episode.control_rate
            self._histories[episode_id] = None if history_s is None else ticks_for(history_s, rate, "history_s")
            requested = ticks_for(horizon_s, rate, "horizon_s") if horizon_s is not None else None
            require(requested is None or requested > 0, "horizon_s must be positive")
            if has_index and episode_id not in self.release.window_fallback_episode_ids:
                rows = indexed[episode_id]
            else:
                horizon = requested if requested is not None else ticks_for(1, rate, "horizon_s")
                stride = ticks_for(stride_s, rate, "stride_s")
                require(horizon > 0 and stride > 0, "Horizon and stride must be positive")
                rows = self._supervised(episode, horizon, stride)
            for row in rows:
                tick, horizon = row["decision_tick"], row["horizon_steps"]
                require(
                    episode.first_tick <= tick and tick + horizon <= episode.steps,
                    f"{episode_id}: indexed window falls outside the episode",
                )
                if (
                    (requested is None or horizon == requested)
                    and (coarse_category is None or row["coarse_category"] == coarse_category)
                    and (fine_category is None or row["fine_category"] == fine_category)
                ):
                    self.index.append(row)

    @staticmethod
    def _supervised(episode: Episode, horizon: int, stride: int) -> list[WindowIndexRow]:
        mask = episode.action_mask()
        invalid = np.concatenate(([0], np.cumsum(~mask)))
        return [
            {
                "episode_id": episode.id,
                "decision_tick": k,
                "horizon_steps": horizon,
                "coarse_category": None,
                "fine_category": None,
                "event_tags": [],
            }
            for k in range(0, episode.steps - horizon + 1, stride)
            if k >= episode.first_tick and invalid[k + horizon] == invalid[k]
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> _T:
        row = self.index[index]
        episode = self.release.episode(row["episode_id"])
        cached_row = (
            row
            if self._has_window_index and episode.id not in self.release.window_fallback_episode_ids
            else None
        )
        item = episode._window(
            row["decision_tick"], self._histories[episode.id], row["horizon_steps"], index_row=cached_row,
        )
        return self.transform(item) if self.transform is not None else cast(_T, item)

    def categories(self, index: int) -> tuple[str | None, str | None]:
        """Return `(coarse_category, fine_category)` for window `index`."""
        row = self.index[index]
        return row["coarse_category"], row["fine_category"]

    def sampling_weights(self, category_weights: Mapping[str, float] | None = None) -> NDArray[np.float64]:
        """Use a fine-category weight first, then coarse weight, then weight 1."""
        weights = {} if category_weights is None else category_weights
        require(isinstance(weights, Mapping), "category_weights must be a mapping")
        coefficients: dict[str | None, float] = {key: float(value) for key, value in weights.items()}
        require(
            all(np.isfinite(value) and value >= 0 for value in coefficients.values()),
            "Category weights must be finite and nonnegative",
        )
        return np.asarray(
            [coefficients.get(row["fine_category"], coefficients.get(row["coarse_category"], 1.0)) for row in self.index],
            dtype=np.float64,
        )


def _pad_rows(arrays, *, left=False, pad_value=0):
    lengths = np.asarray([len(array) for array in arrays], dtype=np.int64)
    width = int(lengths.max())
    batch = np.full((len(arrays), width, *arrays[0].shape[1:]), pad_value, dtype=np.result_type(*arrays))
    for destination, source in zip(batch, arrays):
        start = width - len(source) if left else 0
        destination[start:start + len(source)] = source
    return batch, lengths


def _collate_histories(observations):
    frames, ticks, state_lengths = [], [], []
    state_names = tuple(observations[0]["proprioception"])
    states = {name: [] for name in state_names}
    for row in observations:
        images = row["rgb_frames"]
        capture_ticks = np.asarray(row["rgb_ticks"], dtype=np.int64)
        require(
            images.shape[1:] == row["rgb"].shape and capture_ticks.shape == (len(images),),
            "Batch image history must match the camera shape and capture ticks",
        )
        frames.append(images)
        ticks.append(capture_ticks)

        current = row["proprioception"]
        require(set(current) == set(state_names), "Incompatible proprioception fields in the batch")
        prefix = row["proprioception_history"]
        count = len(prefix[state_names[0]])
        for name in state_names:
            require(
                prefix[name].shape == (count, *current[name].shape),
                f"Batch {name} history must match the other state lengths and current state shape",
            )
            states[name].append(prefix[name])
        state_lengths.append(count)

    images, image_lengths = _pad_rows(frames, left=True)
    return {
        "rgb_frames": images,
        "rgb_lengths": image_lengths,
        "rgb_ticks": _pad_rows(ticks, left=True, pad_value=-1)[0],
        "proprioception_history": {name: _pad_rows(rows, left=True)[0] for name, rows in states.items()},
        "proprioception_lengths": np.asarray(state_lengths, dtype=np.int64),
    }


def _check_batch_compatible(items):
    require(len(items) > 0, "Cannot collate an empty batch")
    signature = ("action_spec_id", "action_spec", "control_hz", "audio_sample_rate", "cameras", "horizon_steps")
    first = items[0]
    require(
        all(all(item[key] == first[key] for key in signature) for item in items),
        "Batch items must have compatible action specs, clocks, cameras and target lengths",
    )
    require(
        all(
            row["state_spec_id"] == first["state_spec_id"] and row["state_spec"] == first["state_spec"]
            for row in items
        ),
        "Incompatible state specs",
    )
    observations = [row["observations"] for row in items]
    targets = [row["targets"] for row in items]
    shape = observations[0]["rgb"].shape
    require(
        all(row["rgb"].shape == shape and (row["history_rgb"] is None or row["history_rgb"].shape == shape) for row in observations),
        "Batch images must have matching shapes",
    )
    action_shape = targets[0]["expert_actions"].shape
    require(
        all(row["expert_actions"].shape == action_shape and row["action_mask"].shape == action_shape[:1] for row in targets)
        and all(row["executed_actions"].shape[1:] == action_shape[1:] for row in observations),
        "Incompatible action or mask shapes in the batch",
    )
    return first, observations, targets


def _collate_observations(observations):
    audio, audio_lengths = _pad_rows([row["user_audio"] for row in observations])
    own_audio, own_lengths = _pad_rows([row["robot_audio"] for row in observations])
    history, history_lengths = _pad_rows([row["executed_actions"] for row in observations], left=True)
    return {
        **_collate_histories(observations),
        "rgb": np.stack([row["rgb"] for row in observations]),
        "rgb_tick": np.asarray([row["rgb_tick"] for row in observations], dtype=np.int64),
        "history_rgb": np.stack([
            row["history_rgb"] if row["history_rgb"] is not None else np.zeros_like(row["rgb"])
            for row in observations
        ]),
        "history_rgb_mask": np.asarray([row["history_rgb"] is not None for row in observations], dtype=bool),
        "history_rgb_tick": np.asarray(
            [row["history_rgb_tick"] if row["history_rgb_tick"] is not None else -1 for row in observations],
            dtype=np.int64,
        ),
        "user_audio": audio,
        "user_audio_lengths": audio_lengths,
        "robot_audio": own_audio,
        "robot_audio_lengths": own_lengths,
        "user_text": [row["user_text"] for row in observations],
        "robot_text": [row["robot_text"] for row in observations],
        "executed_actions": history,
        "executed_action_lengths": history_lengths,
        "proprioception": {
            name: np.stack([row["proprioception"][name] for row in observations])
            for name in observations[0]["proprioception"]
        },
    }


def _collate_targets(targets):
    robot_audio, robot_audio_lengths = _pad_rows([row["robot_audio"] for row in targets])
    speaking = [row["robot_speaking"] for row in targets]
    return {
        "expert_actions": np.stack([row["expert_actions"] for row in targets]),
        "action_mask": np.stack([row["action_mask"] for row in targets]),
        "robot_audio": robot_audio,
        "robot_audio_lengths": robot_audio_lengths,
        "robot_text": [row["robot_text"] for row in targets],
        "robot_speaking": np.asarray(speaking, dtype=bool),
    }


def collate_windows(items: Sequence[Window]) -> Batch:
    """Batch compatible windows while keeping observations and labels separate."""
    first, observations, targets = _check_batch_compatible(items)
    return {
        "episode_ids": [row["episode_id"] for row in items],
        "decision_ticks": np.asarray([row["decision_tick"] for row in items], dtype=np.int64),
        "action_spec_id": first["action_spec_id"],
        "action_spec": first["action_spec"],
        "control_hz": first["control_hz"],
        "audio_sample_rate": first["audio_sample_rate"],
        "cameras": first["cameras"],
        "horizon_steps": first["horizon_steps"],
        "state_spec_id": first["state_spec_id"],
        "state_spec": first["state_spec"],
        "observations": _collate_observations(observations),
        "targets": _collate_targets(targets),
        "metadata": [row["metadata"] for row in items],
    }
