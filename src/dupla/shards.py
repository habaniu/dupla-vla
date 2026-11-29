"""Validate and assemble local archives of indivisible demonstration families."""
from __future__ import annotations

from collections.abc import Iterable
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from ._io import asset, file_sha256, integer, read_json, require, staged_directory, valid_sha256, write_json
from ._prefix import verify_pair
from ._schema import validate, versions
from .dataset import Dupla
from .windows import WindowDataset
from .types import PathInput, Record

SHARDS_SCHEMAS = versions("shards")
RELATIONS = {"episodes": "episode_ids", "families": "family_ids", "pairs": "pair_ids"}


def _index_path(path):
    path = Path(path).resolve()
    if path.is_file():
        return path
    for candidate in (path / "shards.json", path / "demonstrations/shards.json", path.parent / "shards.json"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No shards.json for {path}")


def shard_records(path):
    """Parse and validate `shards.json`, returning its ordered list of shard descriptor dicts."""
    data = read_json(path)
    require(data.get("schema") in SHARDS_SCHEMAS, f"Expected a DUPLA shard index in {path}")
    if data["schema"] == SHARDS_SCHEMAS[-1]:
        validate("manifest", data)
    rows = data["shards"]
    require(isinstance(rows, list) and rows, "Expected a nonempty shard list")
    all_ids = {kind: set() for kind in RELATIONS}
    names = set()
    for row in rows:
        name = row.get("id", row["path"])
        require(isinstance(name, str) and name and name not in names, f"Duplicate or invalid shard ID {name!r}")
        names.add(name)
        integer(row["bytes"], f"{name}/bytes", minimum=1)
        require(valid_sha256(row["sha256"]), f"{name}: invalid SHA-256")
        for kind in RELATIONS:
            ids = row[RELATIONS[kind]]
            require(
                isinstance(ids, list) and all(isinstance(key, str) and key for key in ids) and len(set(ids)) == len(ids),
                f"{name}: invalid {kind} list",
            )
            require(not all_ids[kind].intersection(ids), f"{name}: {kind} occur in multiple shards")
            all_ids[kind].update(ids)
    return rows


def select_shards(rows, shards=None):
    """Select either all shard rows or the exact requested subset by id, path, or filename."""
    if shards is None:
        return list(rows)
    requested = set(shards)
    require(requested, "Select at least one shard")
    selected = []
    for row in rows:
        names = {row.get("id", row["path"]), row["path"], Path(row["path"]).name}
        if names.intersection(requested):
            selected.append(row)
            requested.difference_update(names)
    require(not requested, f"Unknown shards: {sorted(requested)}")
    return selected


def verify_shard_file(root, row):
    """Verify one `.tar` shard file's path safety, byte length and SHA-256 digest, returning its Path."""
    location = asset(root, row["path"])
    require(
        location.suffix == ".tar"
        and location.stat().st_size == row["bytes"]
        and file_sha256(location) == row["sha256"],
        f"Invalid shard size or checksum: {row['path']}",
    )
    return location


def _unpack(archive, destination):
    with tarfile.open(archive, "r:") as tar:
        for entry in tar:
            name = PurePosixPath(entry.name)
            require(
                not name.is_absolute()
                and ".." not in name.parts
                and "\\" not in entry.name
                and ":" not in entry.name,
                f"Unsafe shard member: {entry.name!r}",
            )
            target = destination.joinpath(*name.parts)
            if entry.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                require(entry.isfile() and bool(name.parts) and not entry.sparse, f"Unsupported shard member: {entry.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(entry)
                require(source is not None, f"Unreadable shard member {entry.name}")
                with source, target.open("xb") as stream:
                    shutil.copyfileobj(source, stream)
                require(target.stat().st_size == entry.size, f"Truncated shard member {entry.name}")


def unpack_shard_to(shards_root, row, dest_dir):
    """Verify and unpack one shard archive into dest_dir, returning its loaded Dupla component."""
    archive = verify_shard_file(shards_root, row)
    unpacked = Path(dest_dir).resolve()
    _unpack(archive, unpacked)
    return Dupla(asset(unpacked, row["manifest"]))


def _move_component(part, destination):
    """Move unpacked payload files into the staged release directory without extra byte copies."""
    skip = {part.manifest_path, part.root / "SHA256SUMS", part.root / "RELEASE.json", part.root / "shards.json"}
    win_ref = part.manifest.get("windows_index")
    if win_ref is not None:
        skip.add((part.root / win_ref).resolve())
    elif (part.root / "windows.jsonl").is_file():
        skip.add((part.root / "windows.jsonl").resolve())

    for dirpath, _, filenames in os.walk(part.root):
        base = Path(dirpath)
        for filename in sorted(filenames):
            file = (base / filename).resolve()
            if file in skip:
                continue
            rel = file.relative_to(part.root)
            output = destination / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                require(file_sha256(file) == file_sha256(output), f"Conflicting shared file: {rel}")
            else:
                os.replace(file, output)


def merge_shard_manifest(target, part, row, *, seen_ids=None):
    """Validate shard manifest consistency and merge specs/relations into `target`."""
    prefix = f"{row['path']}: "
    require(part.manifest["schema"] == target["schema"], prefix + "shard and index versions disagree")
    audio = part.manifest["event_audio"]
    if target["event_audio"] is None:
        target["event_audio"] = audio
    require(target["event_audio"] == audio, prefix + "incompatible event clip policies")
    for kind, relation_key in RELATIONS.items():
        value = part.manifest[kind]
        entry_ids = {entry["id"] for entry in value}
        require(entry_ids == set(row[relation_key]), f"{row['path']}: shard manifest advertises different {kind}")
        if seen_ids is not None:
            require(not seen_ids[kind].intersection(entry_ids), f"{row['path']}: duplicate {kind} across shards")
            seen_ids[kind].update(entry_ids)
        if kind in target:
            target[kind].extend(value)
    for table in ("action_specs", "state_specs"):
        for key, value in part.manifest.get(table, {}).items():
            dest = target[table]
            require(key not in dest or dest[key] == value, f"{prefix}incompatible {table} entry {key}")
            dest[key] = value


def assemble_shards(shards_dir: PathInput, out_dir: PathInput, *, shards: Iterable[str] | None = None) -> Path:
    """Verify archives, extract supported local files and combine whole families."""
    index = _index_path(shards_dir)
    rows = select_shards(shard_records(index), shards=shards)

    with staged_directory(out_dir) as output:
        version = read_json(index)["schema"].split("/")[1]
        manifest: Record = {
            "schema": f"dupla-dataset/{version}", "action_specs": {}, "state_specs": {},
            "episodes": [], "families": [], "pairs": [],
        }
        window_rows, fallback_episode_ids = [], []
        has_window_index = False
        for row in rows:
            with tempfile.TemporaryDirectory(prefix=".shard-", dir=output.parent) as temporary:
                part = unpack_shard_to(index.parent, row, temporary)
                if "info" not in manifest:
                    manifest["info"] = dict(part.manifest["info"])
                    manifest["event_audio"] = None
                merge_shard_manifest(manifest, part, row)
                if part.window_index_path is None:
                    fallback_episode_ids.extend(part.episodes)
                else:
                    has_window_index = True
                    window_rows.extend(part.window_index.values())
                    fallback_episode_ids.extend(sorted(part.window_fallback_episode_ids))
                _move_component(part, output)
        manifest["info"]["assembled_shards"] = [row.get("id", row["path"]) for row in rows]
        if has_window_index:
            manifest["windows_index"] = "windows.jsonl"
            if fallback_episode_ids:
                manifest["window_fallback_episode_ids"] = fallback_episode_ids
            with (output / "windows.jsonl").open("x", encoding="utf-8") as stream:
                for row in window_rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(output / "manifest.json", manifest)
        joined = Dupla(output)
        WindowDataset(joined, list(joined.episodes))
        for pair in joined.pairs.values():
            verify_pair(joined, pair)
    return Path(out_dir).resolve()
