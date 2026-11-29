"""Incrementally read causal RGB prefixes from NumPy ZIP archives."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import threading
import zipfile
import zlib

import numpy as np

from ._io import file_signature, require

_CHUNK = 1024 * 1024


class _ArchiveSource:
    """Seekable input for ZipFile. Keep the cursor, but open the file only during a read."""

    # ZipExtFile retains a seekable input and its decompressor between prefix reads.
    # Reopen at the saved offset so cached archives hold no idle file descriptors.
    # Verify the reopened handle before appending bytes to a partially decoded image.
    def __init__(self, path):
        self.path = path
        self.file = None
        self.position = 0
        self.signature = None

    @contextmanager
    def opened(self):
        with self.path.open("rb") as stream:
            signature = file_signature(os.fstat(stream.fileno()))
            require(self.signature is None or self.signature == signature,
                    f"RGB archive changed during decoding: {self.path}")
            self.signature = signature
            stream.seek(self.position)
            self.file = stream
            try:
                yield self
            finally:
                self.position = stream.tell()
                self.file = None

    def read(self, size=-1):
        return self.file.read(size)

    def seek(self, offset, whence=os.SEEK_SET):
        return self.file.seek(offset, whence)

    def tell(self):
        return self.file.tell()

    def seekable(self):
        return True


def _member_name(archive, key):
    # NumPy accepts either the exact archive entry or its key without the .npy suffix.
    names = archive.namelist()
    if key in names:
        return key
    name = f"{key}.npy"
    if name not in names:
        raise KeyError(f"{key} is not a file in the archive")
    return name


def _finish(stream):
    # Read any trailing bytes so zipfile always reaches its CRC check.
    while stream.read(_CHUNK):
        pass


def _read_array(archive, name):
    with archive.open(name) as stream:
        array = np.lib.format.read_array(stream, allow_pickle=False)
        _finish(stream)
    return array


def _validate_rgb_meta(shape, dtype, ticks, path):
    require(dtype == np.dtype(np.uint8) and len(shape) == 5 and shape[-1] == 3,
            f"Expected RGB uint8 arrays in {path}")
    require(ticks.ndim == 1 and ticks.dtype.kind in "ui" and len(ticks) > 0
            and len(ticks) == shape[0] and ticks[0] >= 0 and np.all(ticks[1:] > ticks[:-1]),
            f"Invalid capture ticks in {path}")


class RgbArchive:
    """Decode only the requested prefix. Complete reads verify the image member's CRC."""

    def __init__(self, path, frames_key, ticks_key):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._source = _ArchiveSource(self.path)
        # An open member starts with zero decoded image bytes and grows with each prefix.
        # EOF plus a successful CRC closes it and freezes the complete frame array.
        # The eager fallback starts complete. A decode failure closes the member too,
        # but records its exception so a later prefix read raises the same error.
        self._member = None
        self._failure = None
        self._decoded_bytes = 0
        with self._source.opened() as source, zipfile.ZipFile(source) as archive:
            images = archive.getinfo(_member_name(archive, frames_key))
            self._ticks = _read_array(archive, _member_name(archive, ticks_key))
            if not self._start_prefix(archive, images):
                self._frames = _read_array(archive, images)
                _validate_rgb_meta(self._frames.shape, self._frames.dtype, self._ticks, self.path)
                self._frames.flags.writeable = False
        self._ticks.flags.writeable = False
        self._frame_nbytes = math.prod(self._frames.shape[1:])

    def _start_prefix(self, archive, info):
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            return False
        member = archive.open(info)
        try:
            version = np.lib.format.read_magic(member)
            if version == (1, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
            elif version == (2, 0):
                shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
            else:
                return False
            if fortran:
                return False
            _validate_rgb_meta(shape, dtype, self._ticks, self.path)
            require(math.prod(shape) <= info.file_size - member.tell(), f"Truncated RGB archive {self.path}")
            self._frames = np.empty(shape, dtype=np.uint8)
            self._member = member
            return True
        finally:
            if self._member is None:
                member.close()

    @property
    def shape(self):
        """Recorded image shape in capture, camera, height, width, channel order."""
        return self._frames.shape

    @property
    def ticks(self):
        """Read-only, verified capture ticks."""
        return self._ticks

    def _decode(self, stop):
        if self._failure is not None:
            kind, args = self._failure
            raise kind(*args)
        if self._member is None:
            return
        need = stop * self._frame_nbytes
        if need <= self._decoded_bytes and stop < len(self._frames):
            return
        try:
            with self._source.opened():
                target = self._frames.reshape(-1)
                while self._decoded_bytes < need:
                    chunk = self._member.read(min(_CHUNK, need - self._decoded_bytes))
                    require(chunk, f"Truncated RGB archive {self.path}")
                    end = self._decoded_bytes + len(chunk)
                    target[self._decoded_bytes:end] = np.frombuffer(chunk, dtype=np.uint8)
                    self._decoded_bytes = end
                if stop == len(self._frames):
                    _finish(self._member)
                    self._member.close()
                    self._member = None
                    self._frames.flags.writeable = False
        except (OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            self._failure = type(exc), exc.args
            if self._member is not None:
                self._member.close()
                self._member = None
            raise

    def prefix(self, stop):
        """Return a read-only view of the first requested captures."""
        with self._lock:
            stop = slice(None, stop).indices(len(self._frames))[1]
            self._decode(stop)
            view = self._frames[:stop]
            view.flags.writeable = False
            return view

    def all(self):
        """Return all frames and capture ticks after the ZIP integrity checks complete."""
        with self._lock:
            self._decode(len(self._frames))
            return self._frames, self._ticks
