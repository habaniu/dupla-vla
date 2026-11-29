"""Counterfactual fork prefix extraction and digest verification."""
import json

import h5py
import numpy as np

from ._io import array_sha256, integer, require


def state_stream(episode):
    """Return optional MuJoCo replay state stream metadata for an episode."""
    return episode.meta.get("extensions", {}).get("mujoco.replay", {}).get("states")


def prefix_arrays(episode, tick, sample):
    """Slice causal prefix arrays up to (tick, sample) for digest comparison."""
    require(tick <= episode.steps and sample <= episode.audio_samples, f"{episode.id}: fork exceeds episode")
    with episode.open_trajectory() as data:
        episode._check_trajectory(data)
        arrays = {key: data[key][:tick] for key in ("actions", "executed_actions")}
        arrays.update({path: data[path][:tick + 1] for path in episode.state_paths.values()})
    states = state_stream(episode)
    if states is not None:
        with h5py.File(episode.asset(states["path"]), "r") as stream:
            values = stream[states["key"]]
            require(values.shape[0] == episode.steps + 1, f"{episode.id}: sim_states must have N+1 entries")
            arrays["sim_states"] = values[:tick + 1]
    frames, ticks = episode.rgb_frames()
    stop = int(np.searchsorted(ticks, tick, side="right"))
    arrays.update(
        rgb_frames=frames[:stop],
        rgb_ticks=ticks[:stop],
        user_pcm=episode.audio("user", end_sample=sample),
        robot_pcm=episode.audio("robot", end_sample=sample),
    )
    for role in ("user", "robot"):
        words = episode.words(role, sample)
        encoded = json.dumps(words, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        arrays[f"{role}_text"] = np.frombuffer(encoded, dtype=np.uint8)
    return arrays


def verify_pair(release, pair):
    """Verify both branches against their published prefix digests."""
    pair_id = pair["id"]
    branches = release.pair_episodes(pair_id)
    ref, alt = branches["reference"], branches["intervention"]
    require(
        (ref.control_rate, ref.audio_rate, ref.cameras, ref.action_spec_id, ref.state_spec_id)
        == (alt.control_rate, alt.audio_rate, alt.cameras, alt.action_spec_id, alt.state_spec_id),
        f"{pair_id}: incompatible prefix stream specifications",
    )
    require(pair["intervention_event_id"] in alt.events, f"{pair_id}: unknown intervention event")
    fork = pair["fork"]
    tick = integer(fork["physics_fork_tick"], "physics_fork_tick")
    sample = integer(fork["audio_fork_sample"], "audio_fork_sample")
    for role in ("user", "robot"):
        require(ref.words(role, sample) == alt.words(role, sample), f"{pair_id}: {role} text prefix differs")
    first = prefix_arrays(ref, tick, sample)
    second = prefix_arrays(alt, tick, sample)
    expected = fork["prefix_sha256"]
    require(set(first) == set(second) == set(expected), f"{pair_id}: incorrect prefix checksum keys")
    for key, a in first.items():
        b = second[key]
        require(
            a.shape == b.shape
            and a.dtype.newbyteorder("<") == b.dtype.newbyteorder("<")
            and array_sha256(a) == array_sha256(b) == expected[key],
            f"{pair_id}: prefix checksum or array signature differs for {key}",
        )
    return len(expected)
