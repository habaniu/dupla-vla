# DUPLA SDK Architecture

A concise guide for contributors reading or extending `dupla`.

## Module Map

- `__init__.py` / `__main__.py`: public package exports, `__version__`, and `python -m dupla` entry point.
- `_io.py`: low-level file/JSON/WAV I/O, exact rational tick math (`ticks_for`), SHA-256 helpers, atomic directory staging (`staged_directory`), `relative_asset_path`/`asset` traversal guards, and shared `DATA_ERRORS`.
- `_schema.py`: cached Draft 2020-12 JSON Schema validators for manifests, episodes, benchmark cases, and `windows.jsonl`.
- `_compat.py`: action dimension resolution and named state / ground-truth specification helpers.
- `_media.py`: `RgbArchive`, a fork-safe lazy prefix-decoding reader for `.npz` RGB archives.
- `_public.py`: public benchmark leakage guardrails (`ORACLE`, `HOST_PATH`, `PRIVATE_FIELDS`) and `os.scandir()` release tree scanning.
- `_prefix.py`: counterfactual fork prefix array extraction and SHA-256 verification (`verify_pair`).
- `dataset.py`: `Dupla` release reader, family/pair graph validation, `windows.jsonl` index parsing, and per-instance LRU caches.
- `episode.py`: `Episode` stream validation, audio/RGB/trajectory slicing, and causal window assembly (`control_rate`, `window_at`, `window`).
- `trajectory.py`: HDF5 action, proprioception, and ground-truth stream validation and slicing.
- `speech.py`: Unicode word-boundary transcript checking, sample-clock word filtering, and `SpeechPlayback` cursors.
- `windows.py`: `WindowDataset` indexing/generation and NumPy batch collation (`collate_windows`).
- `types.py`: `TypedDict` definitions for word timings, index rows, windows, and NumPy batches.
- `torch.py`: optional PyTorch `TorchWindowDataset`, `TorchBatch` types, `build_category_sampler`, and `collate_torch_windows`.
- `benchmark.py`: public `Benchmark`, `BenchmarkCase`, and `export_subset`.
- `evidence.py`: milestone, concurrent dialogue, and reference-branch evaluability checks.
- `shards.py`: tar shard validation, shared `merge_shard_manifest`, and zero-double-copy `assemble_shards`.
- `verify.py`: `verify_release` orchestrator, `_TrainingAudit`, rolling per-shard verification (`--partial`, `--tmp-dir`), and cross-split exposure audit.
- `cli.py`: `dupla` CLI (`conformance`, `info`, `verify`, `assemble`, `export-eval`).
- `conformance/`: bundled golden fixtures and `run_conformance()`.

## Data Flow

```
Release directory (manifest.json / shards.json)
  └─▶ Dupla (validates manifest, families, pairs; caches Episodes & RgbArchives)
        └─▶ Episode (validates clock, RGB metadata and speech events, caches the checked trajectory signature)
              └─▶ Episode.window_at(...) / Episode.window(...)
                    ├─ observations: causal RGB prefix, full-prefix audio & completed words, proprioception, executed_actions
                    ├─ targets: future expert_actions, action_mask, robot_audio, completed words, robot_speaking
                    └─ metadata: categories, event_tags, privileged ground_truth
                          └─▶ WindowDataset / collate_windows (NumPy batches)
                                └─▶ dupla.torch (TorchWindowDataset, WeightedRandomSampler, torch.Tensor batches)
```

## Verification Pipeline

`verify_release(root, *, partial=False, tmp_dir=None)` runs four stages:
1. Locate component(s) (`demonstrations`, `benchmark`, or release root) and verify `SHA256SUMS` (skipping missing entries only when `partial=True`).
2. Scan demonstration tree for host-path leaks (`scan_tree(..., public=False)`). For sharded releases without unpacked `episodes/`, unpack and audit one shard at a time in `tmp_dir` (~1 shard peak disk usage) and validate cross-shard ID uniqueness and spec consistency via `merge_shard_manifest`.
3. Audit every episode (`_TrainingAudit`: transcript alignment, finite trajectory arrays, full CRC-verified RGB, WAVs, replay states, window bounds) and every counterfactual pair (`verify_pair`).
4. Scan benchmark tree for private/oracle leakage (`scan_tree(..., public=True)`), verify case assets, and cross-check training exposure (initial states, audio digests, voices, scripts, wordings).

## Caching & Fork-Safety

- `Dupla` maintains instance-scoped, `RLock`-guarded LRU caches (`_episode_cache` max 256, `_rgb_cache` max 16).
- Spawned workers rebuild both caches and the lock during unpickling. Forked workers reset them on their first cache access, before acquiring a lock inherited from the parent.
- The HDF5 structure check uses the identity, size, and timestamps of the open file descriptor when the driver exposes one. Full verification always checks trajectory values. Episode and RGB readers close their OS file handles after each read.

## Lazy RGB Decoding

Training RGB arrays have shape `(T, V, H, W, 3)` and dtype `uint8`. The reader accepts both NumPy keys and exact ZIP member names.

- For C-order arrays with NPY v1 or v2 headers in stored or DEFLATE members, `RgbArchive` keeps the standard library ZIP decoder and its CRC state between requests. Window and frame reads decode the requested prefix with some ZIP read-ahead, reopening the file at the saved cursor under the archive lock.
- Reading the last capture or calling `Episode.rgb_frames()` consumes the image member through EOF and verifies its CRC. Capture ticks are read and checked in full on opening. Both `Episode.verify_streams()` and `dupla verify` request all frames.
- Fortran-order arrays, other NPY header versions, and other supported compression methods fall back to the full NumPy array reader.
