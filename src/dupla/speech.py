"""Sample-clock word views for recorded demonstrations and actual clip playback."""
from __future__ import annotations

import unicodedata
from typing import Literal

import numpy as np
from numpy.typing import NDArray
import regex

from ._io import integer, require
from .types import Playback, Tick, WordTiming

NATIVE = "native_pcm"
SUBTITLES = "reference_subtitles"


_WORD_BOUNDARY = regex.compile(r"\b", regex.WORD)


def _transcript_form(text):
    """Collect text and boundary positions under Unicode word segmentation."""
    value = unicodedata.normalize("NFKC", text).casefold()
    letters, spaces, boundaries = [], set(), set()
    for segment in _WORD_BOUNDARY.split(value):
        boundaries.add(len(letters))
        for char in segment:
            if char.isspace():
                spaces.add(len(letters))
            elif unicodedata.category(char).startswith("P"):
                boundaries.add(len(letters))
            else:
                letters.append(char)
    return "".join(letters), spaces, boundaries | spaces


def check_transcript(text, alignment):
    """Return True iff `alignment` words match `text` under Unicode word-boundary normalization."""
    source, source_spaces, source_breaks = _transcript_form(text)
    aligned, aligned_spaces, aligned_breaks = _transcript_form(" ".join(w["word"] for w in alignment))
    # Each written word break must be possible in the other rendering. This also
    # accepts aligned words from scripts that do not place spaces between words.
    return source == aligned and source_spaces <= aligned_breaks and aligned_spaces <= source_breaks


def absolute_words(alignment, origin=0):
    """Shift clip-relative `word_alignment` samples by `origin`, returning new word dicts."""
    return [{"word": w["word"], "start_sample": origin + w["start_sample"],
             "end_sample": origin + w["end_sample"]} for w in alignment]


def completed_words(words, boundary, *, after=None):
    """Keep whole words ending by boundary and, for targets, strictly after after."""
    return [w.copy() for w in words
            if w["end_sample"] <= boundary and (after is None or w["end_sample"] > after)]


def validate_words(alignment, duration, label, *, allow_zero_duration=False):
    """Validate monotonic non-overlapping word alignments within `[0, duration]`."""
    require(isinstance(alignment, list), f"{label}: expected word_alignment")
    last = 0
    for w in alignment:
        start = integer(w["start_sample"], "word.start_sample")
        end = integer(w["end_sample"], "word.end_sample")
        require(isinstance(w["word"], str) and w["word"].strip() and
                start <= end <= duration and (allow_zero_duration or start < end) and last <= end,
                f"{label}: invalid aligned word or time")
        last = end


class SpeechPlayback:
    """A clip cursor advanced by the number of samples actually played by the renderer."""

    def __init__(self, pcm: NDArray[np.int16], word_alignment: list[WordTiming] | None = None, *, start_sample: Tick = 0) -> None:
        self._pcm = np.asarray(pcm)
        require(self._pcm.ndim == 1 and self._pcm.dtype.kind == "i" and self._pcm.dtype.itemsize == 2,
                "Playback expects mono PCM16")
        self.start_sample = integer(start_sample, "start_sample")
        self._words = None
        if word_alignment is not None:
            validate_words(word_alignment, len(self._pcm), "playback")
            self._words = absolute_words(word_alignment, self.start_sample)
        self._played = 0
        self._stopped = False

    @property
    def played_samples(self) -> int:
        """Return the number of PCM samples rendered so far."""
        return self._played

    def advance_to(self, played_samples: Tick) -> None:
        """Advance the rendered cursor monotonically to `played_samples`."""
        count = integer(played_samples, "played_samples")
        require(not self._stopped or count == self._played, "Interrupted playback is sealed")
        require(self._played <= count <= len(self._pcm), "Playback cursor outside clip or moving backwards")
        self._played = count

    def interrupt(self) -> None:
        """Seal playback at the current cursor and discard any unplayed tail."""
        if not self._stopped:
            self._pcm = self._pcm[:self._played].copy()
            if self._words is not None:
                self._words = completed_words(self._words, self.start_sample + self._played)
            self._stopped = True

    def status(self, track: str = NATIVE) -> Literal["evaluable", "not_evaluable"]:
        """Return `'evaluable'` or `'not_evaluable'` for `track` (`native_pcm` or `reference_subtitles`)."""
        require(track in {NATIVE, SUBTITLES}, f"Unknown speech track {track}")
        return "not_evaluable" if track == SUBTITLES and self._words is None else "evaluable"

    def read(self, track: str = NATIVE) -> Playback:
        """Return the played PCM. The diagnostic track also returns committed reference words."""
        require(self.status(track) == "evaluable", "not_evaluable: reference word alignment unavailable")
        result: Playback = {"audio": self._pcm[:self._played].copy()}
        if track == SUBTITLES:
            result["text"] = completed_words(self._words, self.start_sample + self._played)
        return result
