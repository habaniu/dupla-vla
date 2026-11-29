import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import h5py
import numpy as np
import pytest

from dupla import Dupla
from dupla.conformance import GOLDEN
from dupla.speech import absolute_words

from .helpers import CAMERAS, HZ, N, S, SCENE, SR, digest, dump, file_hash, wav


def make_episode(component, key, family, variant=0):
    path = component / "episodes" / key
    path.mkdir(parents=True)
    actions = np.arange(7 * N, dtype=np.float32).reshape(N, 7)
    actions[20:] += variant
    executed = actions + 0.5
    coords = np.arange(3 * (N + 1), dtype=np.float32).reshape(N + 1, 3)
    coords[21:] += variant
    quaternion = np.zeros((N + 1, 4), dtype=np.float32)
    gripper = np.zeros((N + 1, 2), dtype=np.float32)
    mask = np.ones(N, dtype=bool)
    if key == "solo":
        mask[:4] = False
    with h5py.File(path / "trajectory.h5", "w") as handle:
        for name, array in (("actions", actions), ("executed_actions", executed), ("states/eef_pos", coords),
                            ("states/eef_quat_xyzw", quaternion), ("states/gripper_qpos", gripper), ("action_mask", mask)):
            handle.create_dataset(name, data=array)
        handle.create_dataset("ground_truth/phase", data=np.array([b"transport"] * N, dtype="S12"))
    ticks = np.array([0, 6, 12, 20, 30, 40], dtype=np.int64)
    frames = np.zeros((len(ticks), 2, 256, 256, 3), dtype=np.uint8)
    for index in range(len(ticks)):
        frames[index].fill(10 + index + (variant if ticks[index] > 20 else 0))
    np.savez_compressed(path / "rgb.npz", images=frames, ticks=ticks)
    user = np.arange(S, dtype=np.int16) // 3
    user[24000:] += variant
    robot = np.zeros(S, dtype="<i2")
    robot[SR:] = variant * (1 + np.arange(S - SR, dtype=np.int16) % 97)
    wav(path / "user.wav", user)
    wav(path / "robot.wav", robot)
    np.save(path / "init.npy", np.array([1, 2, 3], dtype=np.float64))
    event = {
        "id": "u0", "role": "user", "category": "instruction", "text": "Put the item on the table.",
        "voice": "speaker-train", "wording_id": "known-wording", "control_op": {"op": "set", "goal_id": "A"},
        "voice_onset_sample": 20, "voice_offset_sample": 110, "clip_start_sample": 10, "clip_end_sample": 120,
        "determination_sample": 110, "word_alignment": [
            {"word": word, "start_sample": 10 + i * 12, "end_sample": 21 + i * 12}
            for i, word in enumerate("Put the item on the table.".split())],
    }
    speech = {**event, "id": "u1", "text": "Switch to the other one.", "voice_onset_sample": 24020,
              "voice_offset_sample": 24110, "clip_start_sample": 24010, "clip_end_sample": 24120,
              "determination_sample": 24110, "control_op": "set", "word_alignment": [
                  {"word": word, "start_sample": 10 + i * 12, "end_sample": 21 + i * 12}
                  for i, word in enumerate("Switch to the other one.".split())]}
    events = [event] if not variant else [event, speech]
    for item in events:
        item["voiced_intervals"] = [[item["voice_onset_sample"], item["voice_offset_sample"]]]
    dump(path / "episode.json", {
        "schema": "dupla-episode/0.1", "id": key, "action_spec_id": "osc", "state_spec_id": "fixture_state", "events": events,
        "clock": {"control_steps": N, "control_hz": HZ, "audio_samples": S, "audio_sample_rate": SR},
        "streams": {
            "rgb": {"path": "rgb.npz", "shape": list(frames.shape), "cameras": CAMERAS, "first_tick": 0,
                    "layout": "MVHWC", "color": "RGB", "sampling_hz": None},
            "trajectory": {"path": "trajectory.h5", "ground_truth": {"phase": {"axis": "interval"}}},
            "audio": {"user": {"path": "user.wav"}, "robot": {"path": "robot.wav"}},
        },
        "extensions": {"mujoco.replay": {"initial_state_ref": "init.npy"}},
    })
    row = {"id": key, "split": "train", "scene": SCENE, "source_kind": "demo", "family_id": family,
           "path": f"episodes/{key}/episode.json", "paradigms": ["direct_switch"] if variant else [],
           "source_program": "known-script"}
    prefix = {
        "actions": actions[:20], "executed_actions": executed[:20], "states/eef_pos": coords[:21],
        "states/eef_quat_xyzw": quaternion[:21], "states/gripper_qpos": gripper[:21],
        "rgb_ticks": ticks[:4], "rgb_frames": frames[:4], "user_pcm": user[:24000], "robot_pcm": robot[:24000],
    }
    words = absolute_words(event["word_alignment"], event["clip_start_sample"])
    for role, values in (("user", words), ("robot", [])):
        content = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        prefix[role + "_text"] = np.frombuffer(content.encode(), dtype=np.uint8)
    return row, {name: digest(array) for name, array in prefix.items()}


def make_benchmark(root):
    root.mkdir()
    (root / "eval_profile_v1.yaml").write_text("profile_id: public_v1\nclock:\n  audio_sample_rate: 24000\n")
    (root / "initial_states").mkdir()
    cases = []
    for index, voice in enumerate(("speaker-train", "speaker-new")):
        case_id = f"case-{index}"
        state = np.array([5, 6, 7 + index], dtype=np.float64)
        np.save(root / "initial_states" / f"{case_id}.npy", state)
        samples = np.arange(500, dtype=np.int16) + 1500 + index
        recorded = root / "audio" / f"{case_id}.wav"
        wav(recorded, samples)
        group = ({"voice": "seen", "wording": "unseen", "script": "seen"} if index == 0 else
                 {"voice": "unseen", "wording": "seen", "script": "unseen"})
        cases.append({"id": case_id, "scenario": f"cases/{case_id}.json", "base_id": f"base-{index}",
                      "group": group, "paradigm": "ordinary", **SCENE,
                      "source_program": "known-script" if index == 0 else "new-script",
                      "wording_id": "new-wording" if index == 0 else "known-wording"})
        dump(root / "cases" / f"{case_id}.json", {
            "schema": "dupla-case/0.1",
            "id": case_id,
            "assets": {
                "env_binding": {
                    "backend": "libero_mujoco", "capabilities": ["motion_trace"],
                    "spec": {**SCENE, "source": "libero_goal/bowl.pruned_init",
                             "state_path": f"../initial_states/{case_id}.npy", "state_sha256": digest(state),
                             "seed": 0, "idle_action": [0, 0, 0, 0, 0, 0, -1]},
                },
                "audio": {"u0": {"wav": f"../audio/{case_id}.wav", "wav_sha256": file_hash(recorded),
                                  "voice": voice, "voice_split": "eval"}},
            },
            "rules": {
                "events": {"u0": {"control_op": "set", "goal": "A", "text": "A: Put the bowl on the plate.",
                                   "voice_onset_sample": 10, "voice_offset_sample": 400, "t_det_sample": 400}},
                "goals": {"A": {"description": "Put the bowl on the plate.",
                                "verifier": {"kind": "bddl_predicate", "spec": {"predicate": ["on", "bowl", "plate"]}}}},
                "milestones": [{"id": "start_A", "check": "motion", "trigger": "ready", "event": "u0"}],
                "concurrent_events": [], "reference_branch": None,
            },
        })
    dump(root / "manifest.json", {
        "schema": "dupla-benchmark/0.1", "eval_mode": "end_to_end", "formal": True,
        "profile": "eval_profile_v1.yaml", "latency_anchor": "voice_offset_sample",
        "speech_provenance": {"conditions": ["seen", "unseen"]}, "reference_branch_enabled": False,
        "scenarios": cases,
    })


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("dupla-v01")
    demonstrations = root / "demonstrations"
    episodes = []
    prefixes = {}
    for key, family, variant in (("solo", "single", 0), ("ref", "multi", 0),
                                 ("alt1", "multi", 1), ("alt2", "multi", 2)):
        row, prefix = make_episode(demonstrations, key, family, variant)
        episodes.append(row)
        prefixes[key] = prefix
    pairs = [
        {"id": f"pair-{key}", "family_id": "multi", "paradigm": "direct_switch",
         "branches": {"reference": "ref", "intervention": key}, "intervention_event_id": "u1",
         "fork": {"physics_fork_tick": 20, "audio_fork_sample": 24000, "prefix_sha256": prefixes["ref"]}}
        for key in ("alt1", "alt2")
    ]
    assert prefixes["ref"] == prefixes["alt1"] == prefixes["alt2"]
    dump(demonstrations / "manifest.json", {
        "schema": "dupla-dataset/0.1", "info": {"name": "fixture", "version": "0.1", "episode_granularity": True},
        "action_specs": {"osc": {"controller": "OSC", "dim": 7}}, "event_audio": {"margin_ms": 20},
        "state_specs": {"fixture_state": {"fields": {
            name: {"shape": [dim], "dtype": "float32", "unit": unit, "frame": "world"}
            for name, dim, unit in (("eef_pos", 3, "m"), ("eef_quat_xyzw", 4, "unitless"), ("gripper_qpos", 2, "m"))
        }}},
        "episodes": episodes, "pairs": pairs,
        "families": [
            {"id": "single", "member_episode_ids": ["solo"], "pair_ids": []},
            {"id": "multi", "member_episode_ids": ["ref", "alt1", "alt2"],
             "pair_ids": ["pair-alt1", "pair-alt2"]},
        ],
        "windows_index": "windows.jsonl",
    })
    rows = [
        {"episode_id": "ref", "decision_tick": 20, "horizon_steps": 10,
         "coarse_category": "ordinary", "fine_category": "ordinary_open"},
        {"episode_id": "alt1", "decision_tick": 20, "horizon_steps": 10,
         "coarse_category": "switch", "fine_category": "switch_destination", "event_tags": ["u1"]},
        {"episode_id": "alt2", "decision_tick": 30, "horizon_steps": 10,
         "coarse_category": "switch", "fine_category": "switch_object"},
    ]
    (demonstrations / "windows.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    make_benchmark(root / "benchmark")
    dump(root / "RELEASE.json", {"version": "0.1-fixture", "schemas": ["dupla-dataset/0.1", "dupla-benchmark/0.1"]})
    paths = ["benchmark/manifest.json", "demonstrations/manifest.json"]
    (root / "SHA256SUMS").write_text("".join(f"{file_hash(root / name)}  {name}\n" for name in paths))
    return root


@pytest.fixture
def prepare_shards(release, tmp_path):
    root = tmp_path / "packed"
    root.mkdir()
    source = release / "demonstrations"
    manifest = json.loads((source / "manifest.json").read_text())
    rows = []
    for family in manifest["families"]:
        ids = family["member_episode_ids"]
        part = root.parent / f"part-{family['id']}"
        for key in ids:
            shutil.copytree(source / "episodes" / key, part / "episodes" / key)
        data = {**manifest, "episodes": [r for r in manifest["episodes"] if r["id"] in ids],
                "families": [family], "pairs": [r for r in manifest["pairs"] if r["id"] in family["pair_ids"]]}
        if family["id"] == "single":
            data.pop("windows_index")
        else:
            shutil.copy2(source / "windows.jsonl", part / "windows.jsonl")
        dump(part / "manifest.json", data)
        archive = root / f"{family['id']}.tar"
        with tarfile.open(archive, "w") as stored:
            for child in part.iterdir():
                stored.add(child, arcname=child.name)
        rows.append({"path": archive.name, "bytes": archive.stat().st_size, "sha256": file_hash(archive),
                     "manifest": "manifest.json", "episode_ids": ids,
                     "family_ids": [family["id"]], "pair_ids": family["pair_ids"]})
    dump(root / "shards.json", {"schema": "dupla-shards/0.1", "shards": rows})
    return root


@pytest.fixture
def golden_copy(tmp_path):
    dest = tmp_path / "golden"
    shutil.copytree(GOLDEN, dest)
    return dest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture
def two_shards(tmp_path: Path) -> Path:
    """Create a synthetic two-shard release derived from GOLDEN demonstrations."""
    shard_src_root = tmp_path / "shard_staging"
    shutil.copytree(GOLDEN / "demonstrations", shard_src_root)

    full = Dupla(shard_src_root)
    shards_root = tmp_path / "sharded_release"
    (shards_root / "shards").mkdir(parents=True)

    fam_items = list(full.families.items())
    assert len(fam_items) >= 2
    shard_specs = []
    for idx, (fam_id, fam) in enumerate(fam_items):
        ep_ids = set(fam["member_episode_ids"])
        pair_ids = set(fam["pair_ids"])
        stage = tmp_path / f"stage_{idx}"
        stage.mkdir()
        manifest = json.loads(json.dumps(full.manifest))
        manifest.pop("windows_index", None)
        manifest.pop("window_fallback_episode_ids", None)
        manifest["episodes"] = [e for e in manifest["episodes"] if e["id"] in ep_ids]
        manifest["families"] = [f for f in manifest["families"] if f["id"] == fam_id]
        manifest["pairs"] = [p for p in manifest["pairs"] if p["id"] in pair_ids]
        for ep_row in manifest["episodes"]:
            ep_dir = (full.root / ep_row["path"]).parent
            rel_ep_dir = ep_dir.relative_to(full.root)
            shutil.copytree(ep_dir, stage / rel_ep_dir)
        manifest_file = stage / "manifest.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        tar_rel = f"shards/part-{idx}.tar"
        tar_path = shards_root / tar_rel
        with tarfile.open(tar_path, "w:") as tar:
            for item in sorted(stage.rglob("*")):
                tar.add(item, arcname=item.relative_to(stage).as_posix(), recursive=False)
        shard_specs.append({
            "id": f"part-{idx}",
            "path": tar_rel,
            "manifest": "manifest.json",
            "bytes": tar_path.stat().st_size,
            "sha256": _sha256_file(tar_path),
            "episode_ids": sorted(ep_ids),
            "family_ids": [fam_id],
            "pair_ids": sorted(pair_ids),
        })

    index = {"schema": "dupla-shards/0.1", "shards": shard_specs}
    (shards_root / "shards.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    sums = [f"{_sha256_file(shards_root / s['path'])}  {s['path']}" for s in shard_specs]
    sums.append(f"{_sha256_file(shards_root / 'shards.json')}  shards.json")
    (shards_root / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return shards_root
