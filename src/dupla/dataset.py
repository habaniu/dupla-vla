"""Read full demonstration releases and index episodes, families, pairs and windows."""
from __future__ import annotations

from collections import OrderedDict
from functools import cached_property
import json
import os
import threading
from pathlib import Path
from typing import Any

from ._io import asset, by_id, component_manifest, file_signature, integer, require
from ._media import RgbArchive
from ._schema import validate, versions
from . import episode as _episode
from .types import PathInput, Record, WindowIndexRow

DATA_SCHEMAS = versions("dataset")
DATA_SCHEMA = DATA_SCHEMAS[-1]
_EPISODE_CACHE_MAX = 256
_RGB_CACHE_MAX = 16

__all__ = ["DATA_SCHEMA", "DATA_SCHEMAS", "Dupla"]


class Dupla:
    """Indexed DUPLA demonstration data rooted at a local release or shard folder."""

    def __init__(self, root: PathInput) -> None:
        """Load and validate a demonstration manifest, family/pair graph, and caches."""
        self.manifest_path, self.manifest = component_manifest(root, "demonstrations", DATA_SCHEMAS)
        self.version = self.manifest["schema"].split("/")[1]
        validate("manifest", self.manifest)
        self.state_specs = self.manifest["state_specs"]
        self.root = self.manifest_path.parent
        self.action_specs = self.manifest["action_specs"]
        self.episodes = by_id(self.manifest["episodes"], "episode")
        self.families = by_id(self.manifest["families"], "family")
        self.pairs = by_id(self.manifest["pairs"], "pair")
        require(
            isinstance(self.manifest["info"], dict)
            and self.manifest["info"].get("episode_granularity") is True
            and isinstance(self.manifest["event_audio"], dict)
            and isinstance(self.action_specs, dict),
            "Invalid demonstration manifest metadata",
        )
        self._episode_ids = tuple(self.episodes)
        self._pair_ids_by_episode: dict[str, list[str]] = {episode_id: [] for episode_id in self.episodes}
        self._validate_relationships()
        fallback = self.manifest.get("window_fallback_episode_ids", [])
        require(
            isinstance(fallback, list) and set(fallback).issubset(self.episodes),
            "Unknown episode in window_fallback_episode_ids",
        )
        self.window_fallback_episode_ids = set(fallback)
        self._reset_caches()

    def _reset_caches(self):
        self._lock = threading.RLock()
        self._episode_cache = OrderedDict()
        self._rgb_cache = OrderedDict()
        self._pid = os.getpid()

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_lock", None)
        state["_episode_cache"] = OrderedDict()
        state["_rgb_cache"] = OrderedDict()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._reset_caches()

    def _validate_relationships(self):
        for episode_id, row in self.episodes.items():
            for name in ("split", "source_kind", "family_id", "path"):
                require(isinstance(row.get(name), str) and row[name], f"{episode_id}: invalid {name}")
            require(
                isinstance(row.get("scene"), dict), f"{episode_id}: scene must be a mapping",
            )
            require(isinstance(row.get("paradigms", []), list), f"{episode_id}: paradigms must be a list")
        members, pair_members = set(), set()
        for family_id, family in self.families.items():
            episode_ids, pair_ids = family["member_episode_ids"], family["pair_ids"]
            require(
                isinstance(episode_ids, list) and episode_ids and len(set(episode_ids)) == len(episode_ids),
                f"{family_id}: expected distinct member episodes",
            )
            require(
                isinstance(pair_ids, list) and len(set(pair_ids)) == len(pair_ids),
                f"{family_id}: expected distinct pair IDs",
            )
            require(
                not members.intersection(episode_ids) and not pair_members.intersection(pair_ids),
                f"{family_id}: an episode or pair belongs to more than one family",
            )
            rows = [self.episodes[key] for key in episode_ids]
            require(
                all(row["family_id"] == family_id for row in rows) and len({row["split"] for row in rows}) == 1,
                f"{family_id}: inconsistent family or split",
            )
            for pair_id in pair_ids:
                pair = self.pairs[pair_id]
                branches = pair["branches"]
                require(
                    pair["family_id"] == family_id
                    and set(branches) == {"reference", "intervention"}
                    and len(set(branches.values())) == 2
                    and set(branches.values()).issubset(episode_ids),
                    f"{pair_id}: pair branches must be distinct members of family {family_id}",
                )
                for episode_id in branches.values():
                    self._pair_ids_by_episode[episode_id].append(pair_id)
            members.update(episode_ids)
            pair_members.update(pair_ids)
        require(
            members == set(self.episodes) and pair_members == set(self.pairs),
            "Every episode and pair must belong to a family",
        )

    def _lru_get_or_load(self, cache_name, key, cap, loader):
        # fork does not call __setstate__; discard inherited decoders and locks before using either.
        if self._pid != os.getpid():
            self._reset_caches()
        cache = getattr(self, cache_name)
        with self._lock:
            cached = cache.get(key)
            if cached is not None:
                cache.move_to_end(key)
                return cached
        loaded = loader()
        with self._lock:
            cache[key] = loaded
            cache.move_to_end(key)
            if len(cache) > cap:
                cache.popitem(last=False)
        return loaded

    def _rgb_archive(self, path, frames_key, ticks_key):
        cache_key = (path, frames_key, ticks_key, file_signature(path.stat()))
        return self._lru_get_or_load(
            "_rgb_cache", cache_key, _RGB_CACHE_MAX, lambda: RgbArchive(path, frames_key, ticks_key)
        )

    def __len__(self) -> int:
        return len(self._episode_ids)

    def __getitem__(self, key: int | str) -> _episode.Episode:
        return self.episode(key if isinstance(key, str) else self._episode_ids[key])

    def get_episode_ids(
        self,
        *,
        split: str | None = None,
        suite: str | None = None,
        task_id: int | None = None,
        source_kind: str | None = None,
        family_id: str | None = None,
        paradigm: str | None = None,
    ) -> list[str]:
        """List episode IDs matching optional split, scene, source, family, and paradigm filters."""
        return [
            key
            for key, row in self.episodes.items()
            if (split is None or row["split"] == split)
            and (suite is None or row["scene"].get("suite") == suite)
            and (task_id is None or row["scene"].get("task_id") == task_id)
            and (source_kind is None or row["source_kind"] == source_kind)
            and (family_id is None or row["family_id"] == family_id)
            and (paradigm is None or paradigm in row.get("paradigms", []))
        ]

    def get_family_ids(self, **episode_filters: Any) -> list[str]:
        """List family IDs whose episodes match `episode_filters`."""
        families = {self.episodes[key]["family_id"] for key in self.get_episode_ids(**episode_filters)}
        return [key for key in self.families if key in families]

    def get_pair_ids(self, *, paradigm: str | None = None, **episode_filters: Any) -> list[str]:
        """List counterfactual pair IDs matching `paradigm` and `episode_filters`."""
        eligible = set(self.get_episode_ids(**episode_filters))
        return [
            key
            for key, row in self.pairs.items()
            if (paradigm is None or row["paradigm"] == paradigm)
            and eligible.intersection(row["branches"].values())
        ]

    def episode(self, episode_id: str) -> _episode.Episode:
        """Load and cache an `Episode` by ID."""
        return self._lru_get_or_load(
            "_episode_cache", episode_id, _EPISODE_CACHE_MAX, lambda: _episode.Episode(self, episode_id)
        )

    def load_family(self, family_id: str) -> Record:
        """Return the manifest metadata record for `family_id`."""
        return self.families[family_id]

    def load_pair(self, pair_id: str) -> Record:
        """Return the manifest metadata record for `pair_id`."""
        return self.pairs[pair_id]

    def pairs_of(self, episode_id: str) -> tuple[str, ...]:
        """Return a tuple of counterfactual pair IDs referencing `episode_id`."""
        return tuple(self._pair_ids_by_episode[episode_id])

    def pair_episodes(self, pair_id: str) -> dict[str, _episode.Episode]:
        """Return `{'reference': Episode, 'intervention': Episode}` for `pair_id`."""
        return {name: self.episode(episode_id) for name, episode_id in self.pairs[pair_id]["branches"].items()}

    @property
    def has_window_index(self) -> bool:
        """Return True iff the window index path exists without failing on partial missing files."""
        try:
            return self.window_index_path is not None
        except FileNotFoundError:
            return False

    @cached_property
    def window_index_path(self) -> Path | None:
        """Resolve the optional `windows.jsonl` path, or return None if undeclared."""
        ref = self.manifest.get("windows_index")
        if ref is None and (self.root / "windows.jsonl").is_file():
            ref = "windows.jsonl"
        return asset(self.root, ref) if ref is not None else None

    def _parse_window_row(self, line, entries):
        row = json.loads(line)
        validate("windows_index", row)
        episode_id = row["episode_id"]
        tick = integer(row["decision_tick"], "decision_tick")
        horizon = integer(row["horizon_steps"], "horizon_steps", minimum=1)
        key = (episode_id, tick, horizon)
        require(episode_id in self.episodes and key not in entries, "Unknown episode or duplicate window")
        require(
            isinstance(row["fine_category"], str) and row["fine_category"],
            "Invalid window category",
        )
        tags = row.get("event_tags", [])
        require(isinstance(tags, list) and all(isinstance(tag, str) for tag in tags),
                "event_tags must contain string IDs")
        return key, row

    @cached_property
    def window_index(self) -> dict[tuple[str, int, int], WindowIndexRow]:
        """Parse and cache `windows.jsonl` keyed by `(episode_id, decision_tick, horizon_steps)`."""
        entries: dict[tuple[str, int, int], WindowIndexRow] = {}
        if self.window_index_path is None:
            return entries
        with self.window_index_path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    key, row = self._parse_window_row(line, entries)
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{self.window_index_path}:{line_no}: {error}") from error
                entries[key] = row
        return entries

    @cached_property
    def window_index_by_episode(self) -> dict[str, list[tuple[str, int, int]]]:
        """Return cached mapping from `episode_id` to its indexed window keys."""
        grouped: dict[str, list[tuple[str, int, int]]] = {}
        for key in self.window_index:
            grouped.setdefault(key[0], []).append(key)
        return grouped
