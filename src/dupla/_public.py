"""Public benchmark leakage guardrails and release tree scanning."""
import os
from pathlib import Path, PureWindowsPath
import re

import yaml

from ._io import read_json, require

ORACLE = re.compile(r"\boracle\b|(?:^|[_/-])oracle(?:[_/.-]|$)", re.IGNORECASE)
HOST_PATH = re.compile(
    r"""(?:^|[\s"'=(])(?:/(?:home|users|data(?:-nvme)?|gemini|mnt|tmp|root|var|opt|workspace|private|volumes|scratch|usr|srv|etc)(?:/|$)|[a-z]:[\\/]|file://)""",
    re.IGNORECASE,
)
PRIVATE_FIELDS = {
    "reference_actions", "reference_trajectory", "reference_action_path",
    "reference_actions_path", "reference_trajectory_path", "expert_actions", "anchor_snapshot_path",
}
TEXT_NAMES = {"SHA256SUMS"}
BINARY_SUFFIXES = {".wav", ".flac", ".npz", ".npy", ".h5", ".hdf5", ".tar", ".zip", ".gz", ".png", ".jpg", ".mp4"}
_STRICT_TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".md", ".txt"}


def check_public(value, location="benchmark"):
    """Check serialized release metadata for private asset references."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(isinstance(key, str) and key.casefold() not in PRIVATE_FIELDS and not ORACLE.search(key),
                    f"{location}: private field {key!r}")
            check_public(item, f"{location}.{key}")
    elif isinstance(value, list):
        for item in value:
            check_public(item, location)
    elif isinstance(value, str):
        require(not value.startswith(("/", "\\")) and not PureWindowsPath(value).is_absolute()
                and not HOST_PATH.search(value) and not ORACLE.search(value),
                f"{location}: non-public value")


def _ensure_entry_within_root(entry, resolved_root):
    if entry.is_symlink():
        candidate = Path(entry.path)
        require(candidate.resolve().is_relative_to(resolved_root),
                f"Asset escapes release: {candidate.relative_to(resolved_root)}")


def check_benchmark_paths(root):
    """Fast os.scandir path and name check for public benchmark directories."""
    resolved_root = Path(root).resolve()
    stack = [str(resolved_root)]
    while stack:
        with os.scandir(stack.pop()) as it:
            for entry in it:
                _ensure_entry_within_root(entry, resolved_root)
                if ORACLE.search(entry.name):
                    raise ValueError(f"Private benchmark path: {Path(entry.path).relative_to(resolved_root)}")
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)


def check_text_file(path, *, public):
    """Scan text, including line-oriented metadata, without decoding binary streams."""
    path = Path(path)
    if public:
        require(not ORACLE.search(path.name), f"Private benchmark file: {path.name}")
    suffix = path.suffix.lower()
    if suffix in BINARY_SUFFIXES:
        return
    if public and suffix == ".json":
        check_public(read_json(path), path.name)
    elif public and suffix in {".yaml", ".yml"}:
        with path.open(encoding="utf-8") as stream:
            check_public(yaml.safe_load(stream), path.name)
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                require(not HOST_PATH.search(line), f"Host path in {path.name}")
                require(not public or not ORACLE.search(line), f"Private benchmark content in {path.name}")
    except UnicodeDecodeError:
        require(path.name not in TEXT_NAMES and suffix not in _STRICT_TEXT_SUFFIXES,
                f"Invalid UTF-8 in {path.name}")


def scan_tree(root, *, public):
    """Walk a release subtree via os.scandir, guarding against escapes and private text leaks."""
    resolved_root = Path(root).resolve()
    stack = [str(resolved_root)]
    while stack:
        with os.scandir(stack.pop()) as it:
            for entry in it:
                _ensure_entry_within_root(entry, resolved_root)
                if entry.is_dir(follow_symlinks=False):
                    require(not public or not ORACLE.search(entry.name), f"Private benchmark directory: {entry.name}")
                    stack.append(entry.path)
                elif entry.is_file():
                    check_text_file(entry.path, public=public)
