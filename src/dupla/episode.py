"""Single-episode metadata validation, stream slicing and causal window construction."""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from functools import cached_property
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from . import dataset as _dataset
from ._compat import expected_action_dim, resolve_episode_specs
from ._io import asset, by_id, file_signature, integer, rational, read_json, read_pcm, require, ticks_for
from ._schema import validate
from .speech import absolute_words, completed_words, validate_words
from .trajectory import check_trajectory, read_ground_truth
from .types import GroundTruthStream, Seconds, Tick, Window, WindowIndexRow, WordTiming

CONTROL_OPS = {"set", "pause", "resume", "cancel", "push", "chat"}


class Episode:
    """Full episode with aligned media, state and action streams."""

    def __init__(self, release: _dataset.Dupla, episode_id: str) -> None:
        """Load and validate an episode manifest entry and its stream declarations."""
        self.release = release
        self.id = episode_id
        self._trajectory_sig: tuple[int, ...] | None = None
        index = release.episodes[episode_id]
        self.path = asset(release.root, index["path"])
        self.root = self.path.parent
        self.meta = read_json(self.path)
        expected = f"dupla-episode/{release.version}"
        require(
            self.meta.get("schema") == expected and self.meta.get("id") == self.id,
            f"{self.path}: expected {expected} and ID {self.id}",
        )
        validate("episode", self.meta)
        for key in ("split", "scene", "family_id", "source_kind", "paradigms", "display_id", "task_key"):
            if key in self.meta:
                require(
                    self.meta[key] == index.get(key, [] if key == "paradigms" else None),
                    f"{self.id}: metadata and manifest disagree on {key}",
                )
        self._read_clock()
        self._read_rgb_meta()
        self.action_spec_id = self.meta["action_spec_id"]
        self.action_spec = release.action_specs[self.action_spec_id]
        self._expected_action_dim = expected_action_dim(self.action_spec, label=f"{self.id}/action_spec")
        self.state_spec_id, self.state_spec, self.state_paths, self.gt_specs = resolve_episode_specs(self.meta, release)
        self.events = by_id(self.meta["events"], "event")
        self._validate_events()

    def _read_clock(self):
        clock = self.meta["clock"]
        self.control_hz = clock["control_hz"]
        self.steps = integer(clock["control_steps"], "control_steps", minimum=1)
        self.audio_rate = integer(clock["audio_sample_rate"], "audio_sample_rate", minimum=1)
        self.audio_samples = integer(clock["audio_samples"], "audio_samples", minimum=1)
        require(
            self.control_rate > 0 and self.audio_samples * self.control_rate == self.steps * self.audio_rate,
            f"{self.id}: audio and control clocks are inconsistent",
        )

    @cached_property
    def control_rate(self) -> Fraction:
        """Exact control ticks per second from the recorded clock."""
        return rational(self.control_hz, "control_hz")

    def _read_rgb_meta(self):
        self.streams = self.meta["streams"]
        rgb = self.streams["rgb"]
        self.cameras = tuple(rgb["cameras"])
        require(
            self.cameras and all(isinstance(name, str) and name for name in self.cameras)
            and len(set(self.cameras)) == len(self.cameras),
            f"{self.id}: invalid camera names",
        )
        require(rgb["layout"] == "MVHWC" and rgb["color"] == "RGB", f"{self.id}: expected MVHWC RGB")
        self.first_tick = integer(rgb["first_tick"], "first_tick")
        sampling_hz = rgb["sampling_hz"]
        require(sampling_hz is None or rational(sampling_hz, "sampling_hz") > 0, f"{self.id}: invalid RGB sampling rate")

    def _validate_events(self):
        for event_id, event in self.events.items():
            label = f"{self.id}/{event_id}"
            role = event.get("role")
            require(
                role in {"user", "robot"} and isinstance(event.get("text"), str) and isinstance(event.get("category"), str),
                f"{label}: invalid speech event",
            )
            clip_start, onset, offset, clip_end = (
                integer(event[key], f"{label}/{key}")
                for key in ("clip_start_sample", "voice_onset_sample", "voice_offset_sample", "clip_end_sample")
            )
            require(clip_start <= onset < offset <= clip_end <= self.audio_samples, f"{label}: invalid audio bounds")
            validate_words(event["word_alignment"], clip_end - clip_start, label)
            previous = onset
            for start, end in event["voiced_intervals"]:
                require(previous <= start < end <= offset, f"{label}: invalid actual voiced intervals")
                previous = end
            require(
                event["voiced_intervals"][0][0] == onset and previous == offset,
                f"{label}: voice envelope disagrees with voiced intervals",
            )
            if role == "user":
                op = event["control_op"]
                op = op.get("op") if isinstance(op, dict) else op
                require(op in CONTROL_OPS, f"{label}: invalid control_op")
                det = integer(event["determination_sample"], f"{label}/determination_sample")
                require(onset <= det <= offset, f"{label}: invalid determination_sample")
            else:
                ref = event["ref_event_id"]
                require(ref is None or (ref in self.events and self.events[ref]["role"] == "user"),
                        f"{label}: invalid ref_event_id")

    @cached_property
    def _words(self):
        tracks = {"user": [], "robot": []}
        for event in self.events.values():
            tracks[event["role"]].extend(absolute_words(event["word_alignment"], event["clip_start_sample"]))
        for track in tracks.values():
            track.sort(key=lambda word: (word["end_sample"], word["start_sample"]))
        return tracks

    def words(self, role: str, end_sample: Tick, *, after: Tick | None = None) -> list[WordTiming]:
        """Return completed words for `role` ending at or before `end_sample` (and optionally strictly after `after`)."""
        return completed_words(self._words[role], end_sample, after=after)

    @cached_property
    def _robot_voicing(self):
        return [
            interval
            for e in self.events.values()
            if e["role"] == "robot"
            for interval in e["voiced_intervals"]
        ]

    def _speaking(self, start, pcm):
        stop = start + len(pcm)
        return any(max(start, onset) < min(stop, offset) for onset, offset in self._robot_voicing)

    def asset(self, ref: str) -> Path:
        """Resolve a relative asset reference under this episode directory."""
        return asset(self.release.root, ref, declared_at=self.root)

    def get_event_ids(self, *, category: str | None = None, role: str | None = None) -> list[str]:
        """List speech event IDs, optionally filtered by `category` and/or speaker `role`."""
        return [
            key
            for key, row in self.events.items()
            if (category is None or row["category"] == category) and (role is None or row["role"] == role)
        ]

    def audio(self, role: str, start_sample: Tick = 0, end_sample: Tick | None = None) -> NDArray[np.int16]:
        """Read a mono PCM16 int16 array for `role` over `[start_sample, end_sample)`."""
        path = self.asset(self.streams["audio"][role]["path"])
        pcm, _ = read_pcm(path, start_sample, end_sample, sample_rate=self.audio_rate, sample_count=self.audio_samples)
        return pcm

    def event_audio(self, event_id: str) -> NDArray[np.int16]:
        """Read the recorded mono PCM16 clip belonging to `event_id`."""
        row = self.events[event_id]
        return self.audio(row["role"], row["clip_start_sample"], row["clip_end_sample"])

    def _rgb(self):
        rgb = self.streams["rgb"]
        archive = self.release._rgb_archive(
            self.asset(rgb["path"]), rgb.get("frames_key", "images"), rgb.get("ticks_key", "ticks")
        )
        ticks = archive.ticks
        require(
            tuple(rgb["shape"]) == archive.shape
            and self.first_tick == ticks[0]
            and archive.shape[1] == len(self.cameras)
            and ticks[-1] <= self.steps,
            f"{self.id}: RGB arrays disagree with metadata",
        )
        return archive

    def rgb_frames(self) -> tuple[NDArray[np.uint8], NDArray[np.integer[Any]]]:
        """Return the recorded frames and capture ticks as read-only arrays."""
        return self._rgb().all()

    def frame_at(self, tick: Tick) -> tuple[NDArray[np.uint8], int]:
        """Return `(frame, capture_tick)` for the latest causal RGB capture at or before `tick`."""
        tick = integer(tick, "tick")
        require(tick <= self.steps, f"{self.id}: tick beyond the episode")
        archive = self._rgb()
        ticks = archive.ticks
        index = int(np.searchsorted(ticks, tick, side="right")) - 1
        require(index >= 0, f"{self.id}: no causal RGB frame at tick {tick}")
        return archive.prefix(index + 1)[index].copy(), int(ticks[index])

    def open_trajectory(self) -> h5py.File:
        """Open trajectory.h5 read-only, for use in a with block."""
        return h5py.File(self.asset(self.streams["trajectory"]["path"]), "r")

    def _check_trajectory(self, data, *, check_finite=False):
        # The path can be replaced after HDF5 opens it. Cache only a signature of that actual handle.
        sig = file_signature(os.fstat(data.id.get_vfd_handle())) if data.driver == "sec2" else None
        if not check_finite and sig is not None and self._trajectory_sig == sig:
            return
        check_trajectory(
            data,
            episode_id=self.id,
            steps=self.steps,
            expected_dim=self._expected_action_dim,
            state_paths=self.state_paths,
            state_spec=self.state_spec,
            gt_specs=self.gt_specs,
            check_finite=check_finite,
        )
        self._trajectory_sig = sig

    def ground_truth(self, start: Tick = 0, stop: Tick | None = None) -> dict[str, GroundTruthStream]:
        """Return privileged recorded streams over the requested control interval."""
        start = integer(start, "start")
        stop = self.steps if stop is None else integer(stop, "stop")
        require(start <= stop <= self.steps, "Ground-truth interval outside episode")
        with self.open_trajectory() as data:
            self._check_trajectory(data)
            return read_ground_truth(data, self.gt_specs, start, stop, self.steps)

    def phases(self) -> GroundTruthStream | None:
        """Return the full episode `phase` ground-truth array, or None when absent."""
        return self.ground_truth().get("phase")

    def action_mask(self) -> NDArray[np.bool_]:
        """Return the boolean action supervision mask over all control steps."""
        with self.open_trajectory() as data:
            self._check_trajectory(data)
            return data["action_mask"][:]

    def _rgb_window(self, tick, start, history):
        archive = self._rgb()
        capture_ticks = archive.ticks
        frame_end = int(capture_ticks.searchsorted(tick, side="right"))
        require(frame_end > 0, f"{self.id}: no causal RGB frame at tick {tick}")
        # Include the frame in effect at the left boundary, even between captures.
        frame_start = max(0, int(capture_ticks.searchsorted(start, side="right")) - 1)
        rgb_frames = archive.prefix(frame_end)[frame_start:frame_end].copy()
        rgb_ticks = capture_ticks[frame_start:frame_end].astype(np.int64, copy=True)
        # Preserve the one-second shortcut for callers that read a single past frame.
        lookback = max(0, int(tick - self.control_rate)) if history is None else start
        past_index = int(rgb_ticks.searchsorted(lookback, side="right")) - 1
        has_past = past_index >= 0 and lookback < tick
        return {
            "rgb_frames": rgb_frames,
            "rgb_ticks": rgb_ticks,
            "rgb": rgb_frames[-1].copy(),
            "rgb_tick": int(rgb_ticks[-1]),
            "history_rgb": rgb_frames[past_index].copy() if has_past else None,
            "history_rgb_tick": int(rgb_ticks[past_index]) if has_past else None,
        }

    def _audio_window(self, audio_boundary, audio_stop):
        user_pcm = self.audio("user", end_sample=audio_boundary)
        robot_all = self.audio("robot", start_sample=0, end_sample=audio_stop)
        return user_pcm, robot_all[:audio_boundary].copy(), robot_all[audio_boundary:].copy()

    def _trajectory_window(
        self, data, start, tick, stop, audio_boundary, audio_stop, rgb_obs, user_pcm, robot_obs_pcm, robot_tgt_pcm
    ):
        states = {name: data[path][start:tick + 1] for name, path in self.state_paths.items()}
        observations = {
            **rgb_obs,
            "user_audio": user_pcm,
            "robot_audio": robot_obs_pcm,
            "user_text": self.words("user", audio_boundary),
            "robot_text": self.words("robot", audio_boundary),
            "executed_actions": data["executed_actions"][start:tick],
            "proprioception_history": states,
            "proprioception": {name: values[-1].copy() for name, values in states.items()},
        }
        targets = {
            "expert_actions": data["actions"][tick:stop],
            "action_mask": data["action_mask"][tick:stop],
            "robot_audio": robot_tgt_pcm,
            "robot_text": self.words("robot", audio_stop, after=audio_boundary),
            "robot_speaking": self._speaking(audio_boundary, robot_tgt_pcm),
        }
        truth = read_ground_truth(data, self.gt_specs, tick, stop, self.steps)
        return observations, targets, truth

    def window_at(self, tick: Tick, *, history_ticks: Tick | None = None, horizon_ticks: Tick) -> Window:
        """Read a causal window with an integer decision tick, history and target length."""
        decision = integer(tick, f"{self.id}/decision_tick")
        horizon = integer(horizon_ticks, f"{self.id}/horizon_ticks", minimum=1)
        history = None if history_ticks is None else integer(history_ticks, f"{self.id}/history_ticks")
        require(decision + horizon <= self.steps, f"{self.id}: targets fall outside the episode")
        return self._window(decision, history, horizon)

    def _window(self, tick: int, history: int | None, horizon: int, *, index_row: WindowIndexRow | None = None) -> Window:
        """Build a window from tick bounds checked by window_at or WindowDataset."""
        stop = tick + horizon
        start = 0 if history is None else max(0, tick - history)
        audio_boundary = int(tick * self.audio_rate // self.control_rate)
        audio_stop = int(stop * self.audio_rate // self.control_rate)
        rgb_obs = self._rgb_window(tick, start, history)
        user_pcm, robot_obs_pcm, robot_tgt_pcm = self._audio_window(audio_boundary, audio_stop)
        with self.open_trajectory() as data:
            self._check_trajectory(data)
            observations, targets, truth = self._trajectory_window(
                data, start, tick, stop, audio_boundary, audio_stop, rgb_obs, user_pcm, robot_obs_pcm, robot_tgt_pcm
            )
        row: Mapping[str, Any] = (
            index_row if index_row is not None else self.release.window_index.get((self.id, tick, horizon)) or {}
        )
        return {
            "episode_id": self.id,
            "decision_tick": tick,
            "horizon_steps": horizon,
            "control_hz": self.control_hz,
            "audio_sample_rate": self.audio_rate,
            "audio_end_sample": audio_boundary,
            "history_start_tick": start,
            "action_spec_id": self.action_spec_id,
            "action_spec": self.action_spec,
            "cameras": self.cameras,
            "state_spec_id": self.state_spec_id,
            "state_spec": self.state_spec,
            "observations": observations,
            "targets": targets,
            "metadata": {
                "coarse_category": row.get("coarse_category"),
                "fine_category": row.get("fine_category"),
                "event_tags": tuple(row.get("event_tags", ())),
                "phase": truth.get("phase"),
                "ground_truth": truth,
            },
        }

    def window(
        self, t: Seconds | None = None, *, tick: Tick | None = None,
        history_s: Seconds | None = None, horizon_s: Seconds = 1,
    ) -> Window:
        """Return a causal training window split into `observations`, `targets`, and `metadata`.

        The decision boundary is `tick` (or `t` seconds at `control_hz`). Causality guarantees:
        - `observations`: RGB captures at `<= tick`, proprioception over `[start, tick]`, executed
          actions over `[start, tick)`, and full user/robot PCM and completed words up to `audio_end_sample`.
          Set `history_s` to bound RGB, proprioceptive, and executed-action history; audio and text
          histories always start at sample zero.
        - `targets`: future expert actions and `action_mask` over `[tick, tick + horizon)`, plus
          robot PCM, completed words, and `robot_speaking` over `[audio_end_sample, stop_sample)`.
        - `metadata`: window categories, tags, and privileged `ground_truth` over the target interval.
        """
        if tick is None:
            require(t is not None, "Provide exactly one of t or tick")
            decision = ticks_for(t, self.control_rate, "t")
        else:
            require(t is None, "Provide exactly one of t or tick")
            decision = tick
        history = None if history_s is None else ticks_for(history_s, self.control_rate, "history_s")
        horizon = ticks_for(horizon_s, self.control_rate, "horizon_s")
        return self.window_at(decision, history_ticks=history, horizon_ticks=horizon)

    def verify_streams(self) -> None:
        """Validate trajectory finiteness/shapes, RGB metadata, and both WAV streams."""
        with self.open_trajectory() as data:
            self._check_trajectory(data, check_finite=True)
        self.rgb_frames()
        for role in ("user", "robot"):
            self.audio(role)
