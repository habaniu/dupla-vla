"""Run the public cross-reader examples shipped with the SDK."""
from pathlib import Path

import numpy as np

from .._io import read_json, require
from ..benchmark import Benchmark
from ..dataset import Dupla
from ..speech import SUBTITLES, SpeechPlayback
from ..verify import verify_release

GOLDEN = Path(__file__).parent / "golden"


def run_conformance():
    """Run all golden conformance checks and return a summary dict (`ok: True` on success)."""
    expected = read_json(GOLDEN / "expected.json")
    release = Dupla(GOLDEN)
    report = verify_release(GOLDEN)
    require(report["ok"], f"Golden release failed verification: {report['errors']}")
    cross = expected["cross_word"]
    ref = release.episode(cross["episode"])
    def window(episode, tick):
        return episode.window(tick=tick, horizon_s=0.1)

    sliced = window(ref, cross["tick"])["targets"]
    require(sliced["robot_speaking"] == cross["robot_speaking"] and
            sliced["robot_text"] == cross["robot_text"] and np.any(sliced["robot_audio"]), "Cross-word window")
    end = expected["word_end"]
    require(ref.words("robot", end["sample"], after=end["sample"] - 1)[0]["word"] == end["word"]
            and not ref.words("robot", end["sample"] + 1, after=end["sample"]), "Word-end ownership")

    fork = expected["fork"]
    alt = release.pair_episodes(fork["pair"])["intervention"]
    for tick in range(fork["physics_tick"] + 1):
        np.testing.assert_equal(window(ref, tick)["observations"], window(alt, tick)["observations"])
    for role in ("user", "robot"):
        require(ref.words(role, fork["audio_sample"]) == fork[role + "_text"], f"Incorrect {role} fork history")
    replay = SpeechPlayback(ref.audio("robot"), ref.words("robot", ref.audio_samples))
    interrupted = expected["interruption"]
    replay.advance_to(interrupted["at_sample"])
    replay.interrupt()
    own = replay.read(SUBTITLES)
    np.testing.assert_array_equal(own["audio"], alt.audio("robot", end_sample=interrupted["at_sample"]))
    require(own["text"] == interrupted["played_words"] and
            alt.words("robot", interrupted["at_sample"]) == own["text"], "Interrupted self-history")
    require(set(replay.read()) == {"audio"}, "Native playback exposed reference text")
    try:
        replay.advance_to(end["sample"])
    except ValueError:
        pass
    else:
        raise ValueError("Interrupted clip advanced into its discarded tail")

    hardware = expected["hardware"]
    real = release.episode(hardware["episode"])
    require(real.ground_truth() == hardware["ground_truth"] and real.steps == hardware["action_count"],
            "Hardware trajectory without simulator truth")
    with real.open_trajectory() as trajectory:
        require(len(trajectory[real.state_paths[hardware["state_field"]]]) == hardware["state_count"],
                "Hardware state count")

    case = Benchmark(GOLDEN)[0]
    for node, status in expected["evidence"].items():
        result = case.milestone_result(node, 0, available={"rubric_judgement"})
        require(result["status"] == status and result["score"] == (None if status == "not_evaluable" else 0),
                "Missing evidence must have null score")
    clip = case.playback("u0")
    clip.advance_to(89)
    require(set(clip.read()) == {"audio"} and not clip.read(SUBTITLES)["text"], "Early diagnostic subtitle")
    clip.advance_to(90)
    require(clip.read(SUBTITLES)["text"] == [{"word": "Go.", "start_sample": 20, "end_sample": 90}],
            "Completed diagnostic subtitle")
    return {"ok": True, "fixture": str(GOLDEN), "passed": ["cross_word", "interrupted_tail",
            "counterfactual_prefix", "hardware_without_gt", "evidence_and_speech_tracks"]}
