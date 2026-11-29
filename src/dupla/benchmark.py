"""Read and export public end-to-end benchmark assets and rules."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import copy
import os
from pathlib import Path
import shutil

import numpy as np
from numpy.typing import NDArray
import yaml

from ._io import (
    array_sha256, asset, by_id, component_manifest, file_sha256, integer, read_json, read_pcm, require,
    staged_directory, valid_sha256, write_json,
)
from ._public import HOST_PATH, ORACLE, PRIVATE_FIELDS, check_benchmark_paths, check_public
from ._schema import validate, versions
from .episode import CONTROL_OPS
from .evidence import evidence_report, evidence_result
from .speech import SpeechPlayback, check_transcript, validate_words
from .types import ActionArray, PathInput, Record, Tick

BENCHMARK_SCHEMAS = versions("benchmark")
BENCHMARK_SCHEMA = BENCHMARK_SCHEMAS[-1]
AXES = ("voice", "wording", "script")
EXPOSURES = {"seen", "unseen"}


def _profile(path):
    with path.open(encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    require(isinstance(result, dict), f"Invalid profile: {path}")
    check_public(result, "profile")
    return result


def _collect_case_media(case, assets):
    media = [(case.audio_path(event), assets["audio"][event], "wav") for event in case.events]
    binding = assets["env_binding"]
    media.extend((case.resource_path(name), record, "path") for name, record in binding.get("resources", {}).items())
    if binding["backend"] == "libero_mujoco":
        media.append((case.initial_path, binding["spec"], "state_path"))
    return media


class Benchmark:
    """Indexed public benchmark data. Its records are available to evaluators."""

    def __init__(self, root: PathInput) -> None:
        self.manifest_path, self.manifest = component_manifest(root, "benchmark", BENCHMARK_SCHEMAS)
        self.version = self.manifest["schema"].split("/")[1]
        validate("manifest", self.manifest)
        self.root = self.manifest_path.parent
        check_public(self.manifest, "manifest")
        require(self.manifest["eval_mode"] == "end_to_end", "This reader supports public end-to-end benchmark assets")
        for key in ("formal", "reference_branch_enabled"):
            require(isinstance(self.manifest[key], bool), f"{key} must be a boolean")
        require(
            isinstance(self.manifest["latency_anchor"], str) and isinstance(self.manifest["speech_provenance"], dict),
            "Invalid benchmark metadata",
        )
        self.profile_path = asset(self.root, self.manifest["profile"])
        self.profile = _profile(self.profile_path)
        sample_rate = self.profile.get("clock", {}).get("audio_sample_rate")
        self.audio_sample_rate = None if sample_rate is None else integer(sample_rate, "profile sample rate", minimum=1)
        self.scenarios = by_id(self.manifest["scenarios"], "scenario")
        check_benchmark_paths(self.root)
        self._ids = tuple(self.scenarios)
        for case_id, row in self.scenarios.items():
            for key in ("base_id", "scenario", "paradigm", "source_program"):
                require(isinstance(row.get(key), str) and row[key], f"{case_id}: missing {key}")
            if "task_id" in row:
                integer(row["task_id"], f"{case_id}/task_id")
            group = row["group"]
            require(
                isinstance(group, dict)
                and set(group) == set(AXES)
                and all(value in EXPOSURES for value in group.values()),
                f"{case_id}: invalid three-axis group",
            )

    def __len__(self) -> int:
        return len(self._ids)

    def __getitem__(self, key: int | str) -> BenchmarkCase:
        return self.case(key if isinstance(key, str) else self._ids[key])

    def get_case_ids(
        self, *, paradigm: str | None = None, suite: str | None = None, task_id: int | None = None,
        group: Mapping[str, str] | None = None, voice: str | None = None, wording: str | None = None,
        script: str | None = None,
    ) -> list[str]:
        """Return a list of scenario IDs matching the requested metadata and exposure filters."""
        filters = dict(group or {})
        for axis, condition in (("voice", voice), ("wording", wording), ("script", script)):
            if condition is not None:
                require(axis not in filters or filters[axis] == condition, f"Conflicting {axis} filters")
                filters[axis] = condition
        require(
            set(filters).issubset(AXES) and all(value in EXPOSURES for value in filters.values()),
            "Group filters use voice, wording and script with seen/unseen",
        )
        return [
            key
            for key, row in self.scenarios.items()
            if (paradigm is None or row["paradigm"] == paradigm)
            and (suite is None or row.get("suite") == suite)
            and (task_id is None or row.get("task_id") == task_id)
            and all(row["group"][axis] == value for axis, value in filters.items())
        ]

    def case(self, case_id: str) -> BenchmarkCase:
        """Load and validate a `BenchmarkCase` by ID."""
        return BenchmarkCase(self, case_id)

    def summary(self) -> Record:
        """Return aggregate counts by suite, paradigm, axis and group for this benchmark."""
        rows = self.scenarios.values()
        return {
            "schema": self.manifest["schema"],
            "total": len(rows),
            "formal": self.manifest["formal"],
            "base_cases": len({row["base_id"] for row in rows}),
            "by_suite": dict(Counter(row["suite"] for row in rows if "suite" in row)),
            "by_paradigm": dict(Counter(row["paradigm"] for row in rows)),
            "by_axis": {
                axis: {value: sum(row["group"][axis] == value for row in rows) for value in ("seen", "unseen")}
                for axis in AXES
            },
            "by_group": dict(Counter("/".join(row["group"][axis] for axis in AXES) for row in rows)),
            "group_order": list(AXES),
        }

    def export_subset(self, case_ids: Iterable[str], out_dir: PathInput, *, format_version: str | None = None) -> Path:
        """Write a self-contained subset with the original audio and initial-state bytes."""
        version = self.version if format_version is None else format_version
        require(version == self.version, "Unsupported benchmark export version")
        ids = list(case_ids)
        require(ids and len(set(ids)) == len(ids), "Choose distinct benchmark cases")
        with staged_directory(out_dir) as destination:
            manifest = copy.deepcopy(self.manifest)
            manifest["schema"] = f"dupla-benchmark/{version}"
            manifest["scenarios"] = []
            manifest["subset_of"] = file_sha256(self.manifest_path)
            profile = self.profile_path.relative_to(self.root)
            (destination / profile).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.profile_path, destination / profile)
            manifest["profile"] = profile.as_posix()
            for key in ids:
                case = self.case(key)
                case.validate_assets()
                relative = case.path.relative_to(self.root)
                payload = copy.deepcopy(case.data)
                for path, record, field in _collect_case_media(case, payload["assets"]):
                    record[field] = Path(os.path.relpath(path, case.path.parent)).as_posix()
                    target = destination / path.relative_to(self.root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(path, target)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                write_json(target, payload)
                manifest["scenarios"].append({**self.scenarios[key], "scenario": relative.as_posix()})
            write_json(destination / "manifest.json", manifest)
            check = Benchmark(destination)
            for key in ids:
                check.case(key).validate_assets()
        return Path(out_dir).resolve()


class BenchmarkCase:
    """A scenario with separate media assets and evaluator-only rules."""

    def __init__(self, benchmark: Benchmark, case_id: str) -> None:
        self.benchmark = benchmark
        self.id = case_id
        self.index = benchmark.scenarios[case_id]
        self.group = self.index["group"]
        self.path = asset(benchmark.root, self.index["scenario"])
        self.data = read_json(self.path)
        check_public(self.data, case_id)
        require(self.data["id"] == case_id, f"{case_id}: scenario ID mismatch")
        validate("benchmark_case", self.data)
        for key in ("display_id", "task_key", "workflow_number"):
            if key in self.data:
                require(self.data[key] == self.index.get(key), f"{case_id}: mismatched {key}")
        self.assets = self.data["assets"]
        self.rules = self.data["rules"]
        self.env_binding = self.assets["env_binding"]
        self.goals = self.rules["goals"]
        self.initial = self.env_binding["spec"]
        self.events = self.rules["events"]
        self.milestones = self.rules["milestones"]
        self._validate_case_structure()

    def _validate_case_structure(self):
        case_id = self.id
        if self.env_binding["backend"] == "libero_mujoco":
            for field in ("suite", "task_id"):
                require(
                    field in self.initial and self.index.get(field, self.initial[field]) == self.initial[field],
                    f"{case_id}: inconsistent initial scene",
                )
            require(
                isinstance(self.initial.get("source"), str)
                and self.initial["source"]
                and valid_sha256(self.initial.get("state_sha256")),
                f"{case_id}: invalid initial reference",
            )
            integer(self.initial["seed"], f"{case_id}/seed")
            idle = np.asarray(self.initial["idle_action"])
            require(
                idle.ndim == 1 and idle.size > 0 and idle.dtype.kind in "iuf" and np.isfinite(idle).all(),
                f"{case_id}: invalid idle_action",
            )
        require(
            isinstance(self.rules["goals"], dict)
            and isinstance(self.milestones, list)
            and isinstance(self.rules["concurrent_events"], list)
            and isinstance(self.assets["audio"], dict)
            and isinstance(self.events, dict)
            and set(self.assets["audio"]) == set(self.events),
            f"{case_id}: rules and media do not match",
        )
        for event_id, timing in self.events.items():
            media = self.assets["audio"][event_id]
            op = timing["control_op"]
            require(op in CONTROL_OPS and isinstance(timing["text"], str), f"{case_id}/{event_id}: invalid event")
            require(op not in {"set", "push"} or timing.get("goal") in self.rules["goals"], f"{case_id}/{event_id}: unknown goal")
            require(
                valid_sha256(media["wav_sha256"]) and isinstance(media["voice"], str) and media["voice"]
                and media["voice_split"] == "eval",
                f"{case_id}/{event_id}: invalid media declaration",
            )
        milestone_ids = by_id(self.milestones, "milestone")
        for node in self.milestones:
            require(
                isinstance(node["check"], str)
                and isinstance(node["trigger"], str)
                and ("event" not in node or node["event"] in self.events)
                and ("goal" not in node or node["goal"] in self.rules["goals"]),
                f"{case_id}: invalid milestone",
            )
        for event in self.rules["concurrent_events"]:
            require(event["event"] in self.events and event["after"] in milestone_ids, f"{case_id}: invalid concurrent event")
        reference = self.rules.get("reference_branch")
        require(reference is None or reference["fork_at"] in milestone_ids, f"{case_id}: invalid reference rule")

    def to_record(self) -> Record:
        """Return a deep copy of the serialized case record."""
        return copy.deepcopy(self.data)

    def evidence(self, available: Iterable[str] | None = None) -> Record:
        """Return per-milestone, concurrent-event and reference-branch evaluability against `available` evidence."""
        return evidence_report(self, available)

    def milestone_result(self, milestone_id: str, score: float | None = None, *, available: Iterable[str] = ()) -> Record:
        """Score against evidence supplied by this run. Declared capability alone earns no score."""
        return evidence_result(self.evidence(available or ())["milestones"][milestone_id], score)

    def resource_path(self, name: str) -> Path:
        """Resolve a declared backend resource path inside the benchmark directory."""
        record = self.env_binding["resources"][name]
        return asset(self.benchmark.root, record["path"], declared_at=self.path.parent)

    def playback(self, event_id: str, *, start_sample: Tick = 0) -> SpeechPlayback:
        """Create a `SpeechPlayback` cursor for `event_id` starting at `start_sample`."""
        pcm, _ = self.audio(event_id)
        return SpeechPlayback(pcm, self.events[event_id].get("word_alignment"), start_sample=start_sample)

    @property
    def initial_path(self) -> Path:
        """Resolve the `.npy` initial simulator state path for `libero_mujoco` cases."""
        require(self.env_binding["backend"] == "libero_mujoco", "Use the backend spec and resource_path()")
        return asset(self.benchmark.root, self.initial["state_path"], declared_at=self.path.parent)

    def initial_state(self) -> ActionArray | Record:
        """Return the checksum-verified initial state array (or a backend spec copy for non-MuJoCo cases)."""
        if self.env_binding["backend"] != "libero_mujoco":
            return copy.deepcopy(self.initial)
        require(self.initial_path.suffix == ".npy", f"{self.id}: expected an NPY initial state")
        array = np.load(self.initial_path, allow_pickle=False)
        require(
            isinstance(array, np.ndarray) and array.ndim == 1 and array.size > 0
            and array.dtype.kind in "iuf" and np.isfinite(array).all(),
            f"{self.id}: invalid initial state",
        )
        require(array_sha256(array) == self.initial["state_sha256"], f"{self.id}: initial-state checksum mismatch")
        return array

    def audio_path(self, event_id: str) -> Path:
        """Resolve the WAV file path for `event_id`."""
        return asset(self.benchmark.root, self.assets["audio"][event_id]["wav"], declared_at=self.path.parent)

    def audio(self, event_id: str) -> tuple[NDArray[np.int16], int]:
        """Return the complete test clip and its sample rate."""
        pcm, rate = read_pcm(self.audio_path(event_id), sample_rate=self.benchmark.audio_sample_rate)
        event = self.events[event_id]
        onset, offset, det = (
            integer(event[k], f"{self.id}/{event_id}/{k}")
            for k in ("voice_onset_sample", "voice_offset_sample", "t_det_sample")
        )
        require(onset < offset <= len(pcm) and onset <= det <= offset, f"{self.id}/{event_id}: invalid speech timing")
        if "word_alignment" in event:
            validate_words(event["word_alignment"], len(pcm), f"{self.id}/{event_id}")
        return pcm, rate

    def audio_index(self) -> list[Record]:
        """List event IDs and local playback paths for a human preview."""
        return [
            {"event_id": event_id, "text": event["text"], "path": self.audio_path(event_id),
             "voice": self.assets["audio"][event_id]["voice"]}
            for event_id, event in self.events.items()
        ]

    def validate_assets(self) -> tuple[ActionArray | Record, dict[str, tuple[NDArray[np.int16], int]]]:
        """Verify initial state, resource digests, WAV checksums and transcript alignments; return `(state, clips)`."""
        state = self.initial_state()
        for name, resource in self.env_binding.get("resources", {}).items():
            require(
                file_sha256(self.resource_path(name)) == resource["sha256"],
                f"{self.id}/{name}: resource digest mismatch",
            )
        clips = {}
        for event_id, event in self.assets["audio"].items():
            require(
                file_sha256(self.audio_path(event_id)) == event["wav_sha256"],
                f"{self.id}/{event_id}: WAV checksum mismatch",
            )
            pcm, rate = self.audio(event_id)
            timing = self.events[event_id]
            if "word_alignment" in timing:
                require(
                    check_transcript(timing["text"], timing["word_alignment"]),
                    f"{self.id}/{event_id}: word_alignment disagrees with event.text",
                )
            clips[event_id] = (pcm, rate)
        return state, clips
