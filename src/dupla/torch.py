"""Optional PyTorch interfaces for DUPLA training windows."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeVar, TypedDict, cast, overload

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from torch.utils.data import Dataset, WeightedRandomSampler

from ._io import integer, require
from .dataset import Dupla
from .types import PathInput, Seconds, Window, WordTiming, _BatchFields
from .windows import WindowDataset, collate_windows


__all__ = [
    "TorchWindowDataset", "TorchBatch", "TorchBatchObservations", "TorchBatchTargets",
    "build_category_sampler", "collate_torch_windows",
]

_T = TypeVar("_T")


class TorchBatchObservations(TypedDict):
    rgb_frames: Tensor
    rgb_lengths: Tensor
    rgb_ticks: Tensor
    proprioception_history: dict[str, Tensor]
    proprioception_lengths: Tensor
    rgb: Tensor
    rgb_tick: Tensor
    history_rgb: Tensor
    history_rgb_mask: Tensor
    history_rgb_tick: Tensor
    user_audio: Tensor
    user_audio_lengths: Tensor
    robot_audio: Tensor
    robot_audio_lengths: Tensor
    user_text: list[list[WordTiming]]
    robot_text: list[list[WordTiming]]
    executed_actions: Tensor
    executed_action_lengths: Tensor
    proprioception: dict[str, Tensor]


class TorchBatchTargets(TypedDict):
    expert_actions: Tensor
    action_mask: Tensor
    robot_audio: Tensor
    robot_audio_lengths: Tensor
    robot_text: list[list[WordTiming]]
    robot_speaking: Tensor


class TorchBatch(_BatchFields):
    """Tensor batch with word lists and the original per-window NumPy metadata."""

    decision_ticks: Tensor
    observations: TorchBatchObservations
    targets: TorchBatchTargets


class TorchWindowDataset(Dataset[_T]):
    """PyTorch map-style wrapper around `WindowDataset`."""

    @overload
    def __init__(self, release: WindowDataset[_T]) -> None: ...

    @overload
    def __init__(
        self: TorchWindowDataset[Window], release: Dupla | PathInput, episode_ids: Iterable[str] | None = None, *,
        history_s: Seconds | None = None, horizon_s: Seconds | None = None, stride_s: Seconds = 1,
        coarse_category: str | None = None, fine_category: str | None = None,
        transform: None = None,
    ) -> None: ...

    @overload
    def __init__(
        self: TorchWindowDataset[_T], release: Dupla | PathInput, episode_ids: Iterable[str] | None = None, *,
        history_s: Seconds | None = None, horizon_s: Seconds | None = None, stride_s: Seconds = 1,
        coarse_category: str | None = None, fine_category: str | None = None,
        transform: Callable[[Window], _T],
    ) -> None: ...

    def __init__(
        self, release: WindowDataset[_T] | Dupla | PathInput, *args: Any, **kwargs: Any,
    ) -> None:
        self.windows: WindowDataset[_T] = (
            release if isinstance(release, WindowDataset) else WindowDataset(release, *args, **kwargs)
        )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> _T:
        return self.windows[index]

    def categories(self, index: int) -> tuple[str | None, str | None]:
        """Return `(coarse_category, fine_category)` for window `index`."""
        return self.windows.categories(index)

    def sampling_weights(self, category_weights: Mapping[str, float] | None = None) -> NDArray[np.float64]:
        """Return a float64 array of per-window sampling weights."""
        return self.windows.sampling_weights(category_weights)


def build_category_sampler(
    dataset: TorchWindowDataset[Any] | WindowDataset[Any], category_weights: Mapping[str, float] | None = None,
    *, num_samples: int | None = None, replacement: bool = True,
    generator: torch.Generator | None = None,
) -> WeightedRandomSampler:
    """Build a `WeightedRandomSampler` over `dataset` using category weights."""
    weights = dataset.sampling_weights(category_weights)
    positive = int(np.count_nonzero(weights))
    require(positive > 0, "Sampling requires at least one positively weighted window")
    count = len(weights) if num_samples is None else integer(num_samples, "num_samples", minimum=1)
    require(replacement or count <= positive, "Too few positively weighted windows for sampling without replacement")
    return WeightedRandomSampler(cast(Sequence[float], weights), count, replacement=replacement, generator=generator)


def _tensors(value):
    if isinstance(value, dict):
        return {key: _tensors(item) for key, item in value.items()}
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return torch.from_numpy(value.astype(value.dtype.newbyteorder("="), copy=not value.flags.writeable))
    return value


def collate_torch_windows(items: Sequence[Window]) -> TorchBatch:
    """Make tensors from batch arrays and retain text/category metadata."""
    return _tensors(collate_windows(items))
