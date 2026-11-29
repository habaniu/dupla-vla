"""Shared local file and media primitives."""
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import tarfile
import tempfile
import wave
import zipfile
import zlib

import numpy as np
import yaml

DATA_ERRORS = (
    ValueError, KeyError, TypeError, OSError, OverflowError, tarfile.TarError, zipfile.BadZipFile,
    zlib.error, yaml.YAMLError, wave.Error, EOFError
)


def file_signature(stat):
    """Identify a local file and changes to its contents or metadata."""
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def require(condition, message):
    """Raise ValueError with message when a validation invariant fails."""
    if not condition:
        raise ValueError(message)


def read_json(path):
    """Read UTF-8 JSON from disk."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, data):
    """Write canonical UTF-8 JSON exclusively to a new file."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def by_id(rows, name):
    """Index a list of uniquely identified dict rows by their non-empty id field."""
    require(isinstance(rows, list), f"{name} must be a list")
    index = {}
    for row in rows:
        require(isinstance(row, dict), f"Invalid {name} row")
        key = row.get("id")
        require(isinstance(key, str) and key, f"Missing {name} ID")
        require(key not in index, f"Duplicate {name} ID {key!r}")
        index[key] = row
    return index


def relative_asset_path(root, name, *, declared_at=None):
    """Resolve a portable relative path inside a release without escaping root."""
    require(isinstance(name, str) and name and "\x00" not in name, "Invalid asset path")
    ref = Path(name)
    require(
        not ref.is_absolute() and not PureWindowsPath(name).drive and "\\" not in name,
        f"Expected a portable relative asset path, got {name!r}",
    )
    candidate = ((declared_at or root) / ref).resolve()
    require(candidate.is_relative_to(root), f"Asset escapes the release: {name!r}")
    return candidate


def asset(root, name, *, declared_at=None):
    """Resolve a path declared inside a release component without escaping root."""
    candidate = relative_asset_path(root, name, declared_at=declared_at)
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def component_manifest(path, component, schema):
    """Resolve manifest.json for a DUPLA component and validate its schema string."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path / "manifest.json" if (path / "manifest.json").is_file() else path / component / "manifest.json"
    data = read_json(path)
    allowed = (schema,) if isinstance(schema, str) else schema
    require(isinstance(data, dict) and data.get("schema") in allowed, f"Expected {schema} in {path}")
    return path, data


def file_sha256(path):
    """Compute SHA-256 hex digest of a local file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_sha256(value):
    """Return True iff value is a lowercase 64-char SHA-256 hex string."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def array_sha256(array):
    """Compute canonical little-endian C-order SHA-256 digest for a numeric array."""
    array = np.asarray(array)
    require(array.dtype.kind in "biuf", f"Expected a numeric array, got {array.dtype}")
    canonical = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def integer(value, name, *, minimum=0):
    """Validate and return a Python int >= minimum (rejecting booleans)."""
    require(
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) and value >= minimum,
        f"{name} must be an integer >= {minimum}",
    )
    return int(value)


def rational(value, name):
    """Parse value as a finite exact Fraction (rejecting booleans and non-finite floats)."""
    require(not isinstance(value, (bool, np.bool_)), f"{name} must be numeric")
    if isinstance(value, (float, np.floating)):
        require(math.isfinite(float(value)), f"{name} must be a finite number")
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{name} must be a finite number") from error


def _float_ulp_tick(seconds, rate):
    """Match nearest tick only within one float ULP of the represented float precision."""
    represented_ticks = Fraction(*seconds.as_integer_ratio()) * rate
    nearest_tick = round(represented_ticks)
    with np.errstate(under="ignore"):
        spacing = seconds - np.nextafter(seconds, type(seconds)(0))
    tolerance = Fraction(*abs(spacing).as_integer_ratio()) * rate
    if tolerance < Fraction(1, 2) and abs(represented_ticks - nearest_tick) <= tolerance:
        return nearest_tick
    return None


def ticks_for(seconds, rate, name):
    """Convert non-negative seconds into integer ticks at the exact control rate."""
    ticks = rational(seconds, name) * rate
    if ticks == 0:
        return 0
    if ticks > 0 and ticks.denominator != 1 and isinstance(seconds, (float, np.floating)):
        snapped = _float_ulp_tick(seconds, rate)
        if snapped is not None:
            return snapped
    require(ticks >= 0 and ticks.denominator == 1, f"{name} must align to a native control tick")
    return ticks.numerator


def read_pcm(path, start=0, stop=None, *, sample_rate=None, sample_count=None):
    """Read a mono PCM16 slice from path while verifying header rate and sample count."""
    with wave.open(str(path), "rb") as wav:
        rate, total = wav.getframerate(), wav.getnframes()
        require(
            wav.getnchannels() == 1 and wav.getsampwidth() == 2 and wav.getcomptype() == "NONE",
            f"Expected mono PCM16 WAV: {path}",
        )
        require(sample_rate is None or rate == sample_rate, f"Unexpected sample rate: {path}")
        require(sample_count is None or total == sample_count, f"Unexpected WAV length: {path}")
        begin = integer(start, "Audio start")
        end = total if stop is None else integer(stop, "Audio end")
        require(begin <= end <= total, f"Invalid audio slice [{begin}, {end}) for {path}")
        wav.setpos(begin)
        raw = wav.readframes(end - begin)
    require(len(raw) == 2 * (end - begin), f"Truncated WAV: {path}")
    return np.frombuffer(raw, dtype="<i2").copy(), rate


@contextmanager
def staged_directory(output):
    """Publish a complete new directory atomically and leave any existing destination intact."""
    output = Path(output).expanduser()
    output = output.parent.resolve() / output.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "release"
        staging.mkdir()
        yield staging
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        os.rename(staging, output)
