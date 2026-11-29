"""Verify the released bytes, clocks, prefix equality and evaluation boundary."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import tempfile

import h5py
import numpy as np

from ._io import (
    DATA_ERRORS, array_sha256, asset, file_sha256, read_json, relative_asset_path, require, valid_sha256,
)
from . import _prefix
from .types import PathInput, Record
from ._public import check_text_file, scan_tree
from ._schema import versions
from .benchmark import AXES, BENCHMARK_SCHEMAS, Benchmark
from .dataset import DATA_SCHEMAS, Dupla
from .shards import RELATIONS, merge_shard_manifest, shard_records, unpack_shard_to, verify_shard_file
from .speech import check_transcript



def _verify_checksums(root, *, partial=False, skipped_missing=None):
    path = root / "SHA256SUMS"
    if not path.is_file():
        return 0
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            checksum, reference = line.rstrip("\n").split(maxsplit=1)
            reference = reference.removeprefix("*")
            try:
                file = asset(root, reference)
            except FileNotFoundError:
                if partial:
                    if skipped_missing is not None:
                        skipped_missing.append(reference)
                    continue
                raise
            require(file not in seen and valid_sha256(checksum), f"Invalid checksum row for {reference}")
            require(file_sha256(file) == checksum, f"Checksum mismatch: {reference}")
            seen.add(file)
    return len(seen)


@dataclass
class _TrainingAudit:
    """Mutable accumulator for episode, pair and cross-split exposure checks."""

    errors: list
    signals: dict = field(
        default_factory=lambda: {"voices": set(), "wording": set(), "scripts": set(), "initials": set(), "audio": set()}
    )
    seen: Counter = field(default_factory=Counter)
    missing: dict = field(
        default_factory=lambda: {"missing_voice": 0, "missing_wording": 0, "missing_script": 0, "missing_initial": 0}
    )

    def _check_episode_streams(self, dataset, episode_id):
        episode = dataset.episode(episode_id)
        alignment_errors = 0
        for event in episode.events.values():
            if not check_transcript(event["text"], event["word_alignment"]):
                self.errors.append(f"episode {episode_id}/{event['id']}: word_alignment disagrees with event.text")
                alignment_errors += 1
        self.seen["text_alignment_errors"] += alignment_errors
        with episode.open_trajectory() as data:
            episode._check_trajectory(data, check_finite=True)
        episode.rgb_frames()
        tracks = {role: episode.audio(role) for role in ("user", "robot")}
        scene = episode.meta.get("extensions", {}).get("mujoco.replay", {})
        if scene.get("scene_ref") is not None:
            episode.asset(scene["scene_ref"])
        states = _prefix.state_stream(episode)
        if states is not None:
            with h5py.File(episode.asset(states["path"]), "r") as handle:
                require(handle[states["key"]].shape[0] == episode.steps + 1, f"{episode_id}: sim_states must have N+1 entries")
        initial = scene.get("initial_state_ref")
        if initial is not None:
            state = np.load(episode.asset(initial), allow_pickle=False)
            require(
                isinstance(state, np.ndarray) and state.ndim == 1 and state.size > 0 and np.isfinite(state).all(),
                f"{episode_id}: invalid initial state",
            )
            initial = array_sha256(state)
        return episode, tracks, initial, alignment_errors

    def _collect_exposure_signals(self, episode, row, tracks, initial):
        self.seen["training_episodes"] += 1
        if initial is None:
            self.missing["missing_initial"] += 1
        else:
            self.signals["initials"].add(initial)
        script = row.get("source_program", episode.meta.get("source_program"))
        if isinstance(script, str) and script:
            self.signals["scripts"].add(script)
        else:
            self.missing["missing_script"] += 1
        for pcm in tracks.values():
            self.signals["audio"].add((episode.audio_rate, array_sha256(pcm)))
        for event in episode.events.values():
            pcm = tracks[event["role"]]
            for begin, end in (("clip_start_sample", "clip_end_sample"), ("voice_onset_sample", "voice_offset_sample")):
                self.signals["audio"].add((episode.audio_rate, array_sha256(pcm[event[begin]:event[end]])))
            if event["role"] == "user":
                self.seen["training_user_events"] += 1
                for field_name, label in (("voice", "voices"), ("wording_id", "wording")):
                    value = event.get(field_name)
                    if isinstance(value, str) and value:
                        self.signals[label].add(value)
                    else:
                        self.missing[f"missing_{'voice' if field_name == 'voice' else 'wording'}"] += 1

    def audit_episode(self, dataset, episode_id, row):
        """Verify all streams of one episode and gather training exposure signals."""
        try:
            episode, tracks, initial, alignment_errors = self._check_episode_streams(dataset, episode_id)
            if row["split"] == "train":
                self._collect_exposure_signals(episode, row, tracks, initial)
            for _, tick, horizon in dataset.window_index_by_episode.get(episode_id, ()):
                require(episode.first_tick <= tick and tick + horizon <= episode.steps,
                        f"{episode_id}: indexed window exceeds episode")
            self.seen["episodes_ok"] += int(alignment_errors == 0)
        except DATA_ERRORS as error:
            self.errors.append(f"episode {episode_id}: {error}")

    def audit_pairs(self, dataset):
        """Verify counterfactual fork prefix checksums for every pair in `dataset`."""
        for key, pair in dataset.pairs.items():
            try:
                self.seen["pair_prefix_channels"] += _prefix.verify_pair(dataset, pair)
                self.seen["pairs_ok"] += 1
            except DATA_ERRORS as error:
                self.errors.append(f"pair {key}: {error}")

    def coverage(self):
        """Return combined training counts and missing-metadata counters."""
        return {**self.seen, **self.missing}

    def fill(self, report, *, episodes, families, pairs, windows_indexed):
        """Populate standard training audit metrics into `report`."""
        report.update(
            episodes=episodes,
            families=families,
            pairs=pairs,
            episodes_ok=self.seen["episodes_ok"],
            pairs_ok=self.seen["pairs_ok"],
            pair_prefix_channels=self.seen["pair_prefix_channels"],
            windows_indexed=windows_indexed,
            training_coverage=self.coverage(),
        )


def _audit_training(dataset, report, errors):
    audit = _TrainingAudit(errors)
    for episode_id, row in dataset.episodes.items():
        audit.audit_episode(dataset, episode_id, row)
    audit.audit_pairs(dataset)
    audit.fill(
        report,
        episodes=len(dataset),
        families=len(dataset.families),
        pairs=len(dataset.pairs),
        windows_indexed=len(dataset.window_index),
    )
    return audit.signals, audit.coverage()


def _audit_sharded_training(component, shards_path, report, errors, *, partial=False, tmp_dir=None, skipped_missing=None):
    rows = shard_records(shards_path)
    expected_schema = f"dupla-dataset/{read_json(shards_path)['schema'].split('/')[1]}"
    target = {"schema": expected_schema, "event_audio": None, "action_specs": {}, "state_specs": {}}
    seen_ids = {kind: set() for kind in RELATIONS}

    audit = _TrainingAudit(errors)
    total_episodes = total_families = total_pairs = windows_indexed = shards_checked = 0
    for row in rows:
        candidate = relative_asset_path(component, row["path"])
        if partial and not candidate.exists():
            if skipped_missing is not None:
                skipped_missing.append(row["path"])
            continue
        with tempfile.TemporaryDirectory(prefix="dupla-shard-", dir=tmp_dir) as shard_tmp:
            part = unpack_shard_to(component, row, shard_tmp)
            merge_shard_manifest(target, part, row, seen_ids=seen_ids)
            total_episodes += len(part)
            total_families += len(part.families)
            total_pairs += len(part.pairs)
            windows_indexed += len(part.window_index)
            shards_checked += 1
            for episode_id, ep_row in part.episodes.items():
                audit.audit_episode(part, episode_id, ep_row)
            audit.audit_pairs(part)

    audit.fill(
        report,
        episodes=total_episodes,
        families=total_families,
        pairs=total_pairs,
        windows_indexed=windows_indexed,
    )
    return shards_checked, shards_checked == len(rows), (audit.signals, audit.coverage())


def _check_exposure(value, pool, *, complete, declared, label, case_id, counts, errors):
    if not isinstance(value, str) or not value:
        counts[f"{label}_unverified"] += 1
    elif value in pool or complete:
        counts[f"{label}_verified"] += 1
        actual = "seen" if value in pool else "unseen"
        if actual != declared[label]:
            errors.append(f"{case_id}: {label} is {actual}, declared {declared[label]}")
    else:
        counts[f"{label}_unverified"] += 1


def _audit_case(case, training, counts, errors, *, training_complete):
    _, media = case.validate_assets()
    counts["cases_ok"] += 1
    counts["clips_ok"] += len(media)
    if training is None:
        counts["voice_unverified"] += len(media)
        counts["wording_unverified"] += 1
        counts["script_unverified"] += 1
        return
    signals, coverage = training
    if case.env_binding["backend"] == "libero_mujoco" and case.initial["state_sha256"] in signals["initials"]:
        errors.append(f"{case.id}: exact initial state also occurs in training")
    has_training = training_complete and coverage.get("training_episodes", 0) > 0
    has_user_events = training_complete and bool(coverage.get("training_user_events"))
    for event_id, (pcm, rate) in media.items():
        start = case.events[event_id]["voice_onset_sample"]
        end = case.events[event_id]["voice_offset_sample"]
        if any((rate, array_sha256(part)) in signals["audio"] for part in (pcm, pcm[start:end])):
            errors.append(f"{case.id}/{event_id}: exact audio also occurs in training")
        _check_exposure(
            case.assets["audio"][event_id]["voice"],
            signals["voices"],
            complete=has_user_events and not coverage["missing_voice"],
            declared=case.group,
            label="voice",
            case_id=f"{case.id}/{event_id}",
            counts=counts,
            errors=errors,
        )
    _check_exposure(
        case.index["source_program"],
        signals["scripts"],
        complete=has_training and not coverage["missing_script"],
        declared=case.group,
        label="script",
        case_id=case.id,
        counts=counts,
        errors=errors,
    )
    _check_exposure(
        case.index.get("wording_id"),
        signals["wording"],
        complete=has_user_events and not coverage["missing_wording"],
        declared=case.group,
        label="wording",
        case_id=case.id,
        counts=counts,
        errors=errors,
    )


def _audit_benchmark(benchmark, report, errors, training=None, *, training_complete=True):
    report.update(benchmark.summary())
    axes = report["by_axis"]
    if benchmark.manifest["formal"] and not benchmark.manifest.get("subset_of"):
        if axes["voice"]["seen"] != axes["voice"]["unseen"]:
            errors.append("Formal benchmark must balance seen and unseen voice cases")
    counts = Counter()
    for case_id in benchmark.scenarios:
        try:
            _audit_case(benchmark.case(case_id), training, counts, errors, training_complete=training_complete)
        except DATA_ERRORS as error:
            errors.append(f"scenario {case_id}: {error}")
    report.update(
        cases_ok=counts["cases_ok"],
        clips_ok=counts["clips_ok"],
        exposure_audit={f"{axis}_{key}": counts[f"{axis}_{key}"] for axis in AXES for key in ("verified", "unverified")},
        cross_release="checked_available_metadata" if training is not None else "training_not_present",
    )


def _locate_components(root: Path) -> tuple[Path, Path | None, Path | None]:
    shard_schemas = versions("shards")
    train_path = bench_path = None
    if root.is_file() or (root / "manifest.json").is_file():
        manifest_path = root if root.is_file() else root / "manifest.json"
        schema = read_json(manifest_path).get("schema")
        require(schema in DATA_SCHEMAS + BENCHMARK_SCHEMAS, "Unknown DUPLA component schema")
        train_path, bench_path = (manifest_path, None) if schema in DATA_SCHEMAS else (None, manifest_path)
        root = manifest_path.parent
    elif (root / "shards.json").is_file() and read_json(root / "shards.json").get("schema") in shard_schemas:
        train_path = root
    else:
        train = root / "demonstrations"
        bench = root / "benchmark"
        if (train / "manifest.json").is_file() or (train / "shards.json").is_file():
            train_path = train
        if (bench / "manifest.json").is_file():
            bench_path = bench
    require(train_path is not None or bench_path is not None, f"No DUPLA component under {root}")
    return root, train_path, bench_path


def _verify_shards_present(component, shards_path, *, partial, skipped_missing):
    checked = 0
    for row in shard_records(shards_path):
        candidate = relative_asset_path(component, row["path"])
        if partial and not candidate.exists():
            skipped_missing.append(row["path"])
            continue
        verify_shard_file(component, row)
        checked += 1
    return checked


def _verify_training_component(train_path, report, errors, *, partial, tmp_dir, skipped_missing):
    component = train_path.parent if train_path.is_file() else train_path
    scan_tree(component, public=False)
    shards_path = component / "shards.json"
    manifest = component / "manifest.json"
    report["training"] = {}
    if shards_path.is_file() and (not manifest.is_file() or not (component / "episodes").is_dir()):
        shards_checked, training_complete, audit = _audit_sharded_training(
            component,
            shards_path,
            report["training"],
            errors,
            partial=partial,
            tmp_dir=tmp_dir,
            skipped_missing=skipped_missing,
        )
        report["shards_checked"] = shards_checked
        return training_complete, audit
    if shards_path.is_file():
        report["shards_checked"] = _verify_shards_present(
            component, shards_path, partial=partial, skipped_missing=skipped_missing
        )
    return True, _audit_training(Dupla(train_path), report["training"], errors)


def _verify_benchmark_component(root, bench_path, report, errors, audit, *, training_complete):
    benchmark = Benchmark(bench_path)
    scan_tree(benchmark.root, public=True)
    if root != benchmark.root:
        for name in ("README.md", "RELEASE.json", "SHA256SUMS"):
            if (root / name).is_file():
                check_text_file(root / name, public=True)
    report["benchmark"] = {}
    _audit_benchmark(benchmark, report["benchmark"], errors, audit, training_complete=training_complete)


def verify_release(root: PathInput, *, partial: bool = False, tmp_dir: PathInput | None = None) -> Record:
    """Verify release checksums, training/benchmark integrity and cross-split exposure, returning a report dict."""
    release_root = Path(root).resolve()
    resolved_tmp = None if tmp_dir is None else str(Path(tmp_dir).resolve())
    if resolved_tmp is not None:
        Path(resolved_tmp).mkdir(parents=True, exist_ok=True)
    report: Record = {"ok": False, "errors": [], "checksums": 0}
    errors = report["errors"]
    skipped_missing: list[str] = []

    train_path = bench_path = None
    try:
        release_root, train_path, bench_path = _locate_components(release_root)
        checksum_roots = {release_root}
        checksum_roots.update(path.parent if path.is_file() else path for path in (train_path, bench_path) if path)
        report["checksums"] = sum(
            _verify_checksums(path, partial=partial, skipped_missing=skipped_missing) for path in sorted(checksum_roots)
        )
    except DATA_ERRORS as error:
        errors.append(str(error))

    audit = None
    training_complete = True
    if train_path is not None:
        try:
            training_complete, audit = _verify_training_component(
                train_path, report, errors, partial=partial, tmp_dir=resolved_tmp, skipped_missing=skipped_missing
            )
        except DATA_ERRORS as error:
            errors.append(f"demonstrations: {error}")

    if bench_path is not None:
        try:
            _verify_benchmark_component(
                release_root, bench_path, report, errors, audit, training_complete=training_complete
            )
        except DATA_ERRORS as error:
            errors.append(f"benchmark: {error}")

    if partial:
        report["partial"] = True
        report["skipped_missing"] = skipped_missing
    report["ok"] = not errors
    return report
