import wave

import numpy as np
import pytest

from dupla import Dupla, SpeechPlayback
from dupla._prefix import verify_pair
from dupla.speech import check_transcript

from .helpers import load, save


def test_playback_interrupt_with_nonzero_clip_origin():
    pcm = np.arange(600, dtype=np.int16)
    words = [{"word":"one","start_sample":20,"end_sample":60},
             {"word":"two","start_sample":61,"end_sample":130}]
    clip = SpeechPlayback(pcm, words, start_sample=250)
    clip.advance_to(90)
    clip.interrupt()
    clip.interrupt()
    history = clip.read("reference_subtitles")
    np.testing.assert_equal(history["audio"], pcm[:90])
    assert history["text"] == [{"word":"one","start_sample":270,"end_sample":310}]
    history["audio"][2] = -88
    assert clip.read()["audio"][2] == 2
    with pytest.raises(ValueError, match="sealed"):
        clip.advance_to(130)
    absent = SpeechPlayback(pcm)
    assert absent.status("reference_subtitles") == "not_evaluable"
    with pytest.raises(ValueError, match="alignment unavailable"):
        absent.read("reference_subtitles")


def test_text_normalization_preserves_order_and_word_boundaries():
    def words(s):
        return [{"word":x} for x in s.split()]
    assert check_transcript("“Uh-huh.” Don't stop!", words("UH HUH DONT stop"))
    assert check_transcript("Ｆｏｒｗａｒｄ！", words("forward"))
    assert check_transcript("Wi-Fi", words("wifi"))
    assert check_transcript("I’ll stop.", words("I ’ll STOP"))
    assert check_transcript("请把碗放好。", words("请 把 碗 放好"))
    assert not check_transcript("Turn left.", words("left turn"))
    assert not check_transcript("Go now here.", words("go nowhere"))
    assert not check_transcript("Move the red bowl.", words("move the bowl"))


def test_exact_word_edge_and_future_does_not_change_history(golden_copy):
    root = golden_copy
    source = Dupla(root)["reference"]
    before = source.window(tick=3, horizon_s=0.1)
    file = source.path
    record = load(file)
    event = next(ev for ev in record["events"] if ev["id"] == "r0")
    event["text"] = "Okay changing sides."
    event["word_alignment"][1]["word"] = "changing"
    event["word_alignment"][2]["word"] = "sides."
    save(file, record)
    wavfile = file.parent / "robot.wav"
    with wave.open(str(wavfile), "rb") as wav:
        params = wav.getparams()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").copy()
    pcm[300:400] = 1234
    with wave.open(str(wavfile), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(pcm.tobytes())
    changed = Dupla(root)["reference"].window(tick=3, horizon_s=0.1)
    np.testing.assert_equal(before["observations"], changed["observations"])
    assert changed["targets"]["robot_text"][0]["word"] == "changing"
    assert not np.array_equal(changed["targets"]["robot_audio"], before["targets"]["robot_audio"])
    event["word_alignment"][1]["end_sample"] = 220  # Absolute sample 300.
    save(file, record)
    ep = Dupla(root)["reference"]
    left, right = [ep.window(tick=t, horizon_s=0.1) for t in (2, 3)]
    assert [w["word"] for w in left["targets"]["robot_text"]] == ["changing"]
    assert right["observations"]["robot_text"][-1] == {"word":"changing","start_sample":160,"end_sample":300}
    assert right["targets"]["robot_text"] == []
    with pytest.raises(ValueError, match="text prefix differs"):
        verify_pair(ep.release, ep.release.load_pair("cut"))


def test_empty_sample_interval_has_no_voicing(golden_copy):
    root = golden_copy
    f = root / "demonstrations/episodes/reference/episode.json"
    episode = load(f)
    episode["clock"].update(audio_sample_rate=5, audio_samples=4)
    robot = episode["events"][1]
    robot.update(text="Go", clip_start_sample=0, clip_end_sample=4, voice_onset_sample=0, voice_offset_sample=4,
                 ref_event_id=None, voiced_intervals=[[0,4]], word_alignment=[{"word":"Go","start_sample":0,"end_sample":4}])
    episode["events"] = [robot]
    save(f, episode)
    for name in ("user.wav", "robot.wav"):
        with wave.open(str(f.parent/name), "wb") as stream:
            stream.setparams((1,2,5,0,"NONE",""))
            stream.writeframes(np.ones(4,dtype="<i2").tobytes())
    e = Dupla(root)["reference"]
    targets = e.window(tick=2, horizon_s=0.1)["targets"]
    assert targets["robot_audio"].size == 0 and not targets["robot_speaking"]
    assert e.window(tick=3, horizon_s=0.1)["targets"]["robot_speaking"]
