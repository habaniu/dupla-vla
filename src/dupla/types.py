"""Dictionary shapes returned by the DUPLA SDK and its NumPy collator."""
from decimal import Decimal
from fractions import Fraction
from os import PathLike
from typing import Any, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

PathInput: TypeAlias = str | PathLike[str]
Tick: TypeAlias = int | np.integer[Any]
Seconds: TypeAlias = int | float | str | Fraction | Decimal | np.integer[Any] | np.floating[Any]
Record: TypeAlias = dict[str, Any]
ActionArray: TypeAlias = NDArray[np.integer[Any] | np.floating[Any]]
StateScalar: TypeAlias = np.bool_ | np.integer[Any] | np.floating[Any]
StateArray: TypeAlias = NDArray[StateScalar]


class WordTiming(TypedDict):
    word: str
    start_sample: int
    end_sample: int


class _IndexFields(TypedDict):
    episode_id: str
    decision_tick: int
    horizon_steps: int
    coarse_category: str | None
    fine_category: str | None


class WindowIndexRow(_IndexFields, total=False):
    """Generated intervals have null categories. On-disk rows may omit event_tags."""

    event_tags: list[str]


class SparseEvents(TypedDict):
    ticks: NDArray[np.integer[Any]]
    values: NDArray[Any]


GroundTruthStream: TypeAlias = NDArray[Any] | SparseEvents


class WindowMetadata(TypedDict):
    coarse_category: str | None
    fine_category: str | None
    event_tags: tuple[str, ...]
    phase: GroundTruthStream | None
    ground_truth: dict[str, GroundTruthStream]


class WindowObservations(TypedDict):
    rgb_frames: NDArray[np.uint8]
    rgb_ticks: NDArray[np.int64]
    rgb: NDArray[np.uint8]
    rgb_tick: int
    history_rgb: NDArray[np.uint8] | None
    history_rgb_tick: int | None
    user_audio: NDArray[np.int16]
    robot_audio: NDArray[np.int16]
    user_text: list[WordTiming]
    robot_text: list[WordTiming]
    executed_actions: ActionArray
    proprioception_history: dict[str, StateArray]
    proprioception: dict[str, StateArray | StateScalar]


class WindowTargets(TypedDict):
    expert_actions: ActionArray
    action_mask: NDArray[np.bool_]
    robot_audio: NDArray[np.int16]
    robot_text: list[WordTiming]
    robot_speaking: bool


class _WindowSpec(TypedDict):
    horizon_steps: int
    control_hz: int | float | str
    audio_sample_rate: int
    action_spec_id: str
    action_spec: Record
    cameras: tuple[str, ...]
    state_spec_id: str | None
    state_spec: Record | None


class Window(_WindowSpec):
    episode_id: str
    decision_tick: int
    audio_end_sample: int
    history_start_tick: int
    observations: WindowObservations
    targets: WindowTargets
    metadata: WindowMetadata


class BatchObservations(TypedDict):
    rgb_frames: NDArray[np.uint8]
    rgb_lengths: NDArray[np.int64]
    rgb_ticks: NDArray[np.int64]
    proprioception_history: dict[str, StateArray]
    proprioception_lengths: NDArray[np.int64]
    rgb: NDArray[np.uint8]
    rgb_tick: NDArray[np.int64]
    history_rgb: NDArray[np.uint8]
    history_rgb_mask: NDArray[np.bool_]
    history_rgb_tick: NDArray[np.int64]
    user_audio: NDArray[np.int16]
    user_audio_lengths: NDArray[np.int64]
    robot_audio: NDArray[np.int16]
    robot_audio_lengths: NDArray[np.int64]
    user_text: list[list[WordTiming]]
    robot_text: list[list[WordTiming]]
    executed_actions: ActionArray
    executed_action_lengths: NDArray[np.int64]
    proprioception: dict[str, StateArray]


class BatchTargets(TypedDict):
    expert_actions: ActionArray
    action_mask: NDArray[np.bool_]
    robot_audio: NDArray[np.int16]
    robot_audio_lengths: NDArray[np.int64]
    robot_text: list[list[WordTiming]]
    robot_speaking: NDArray[np.bool_]


class _BatchFields(_WindowSpec):
    episode_ids: list[str]
    metadata: list[WindowMetadata]


class Batch(_BatchFields):
    decision_ticks: NDArray[np.int64]
    observations: BatchObservations
    targets: BatchTargets


class _PlaybackAudio(TypedDict):
    audio: NDArray[np.int16]


class Playback(_PlaybackAudio, total=False):
    text: list[WordTiming]
