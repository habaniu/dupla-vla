# DUPLA

DUPLA is a data protocol and Python SDK for full-duplex vision-language-action (VLA). It aligns camera images, robot states and actions, and separate user and robot audio tracks on a shared timeline.

The Python SDK is packaged as `dupla-vla` and imported as `dupla`.

## What it does

- **Prepare training windows.** Load the observations available at each decision and the expert action and robot speech targets for the next window.
- **Read benchmark cases.** Load scene setup, audio instructions, goals, and scoring rules.
- **Validate data.** Check timing and file integrity, and verify that paired trajectories share the same history before an intervention.

LIBERO-OmniDuplex uses DUPLA for its training data and evaluation benchmark. [Dataset](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex) · [Format specification](FORMAT.md)

## Install

```sh
pip install dupla-vla
dupla --version
dupla conformance
```

For PyTorch integration, use `pip install 'dupla-vla[torch]'`. From a source checkout, run `pip install .`. The base package requires NumPy, h5py, PyYAML, jsonschema, and regex. Four JSON schemas and a compact golden recording set are bundled inside the package, so `dupla conformance` runs offline with no external downloads.

## Read demonstrations

```python
from dupla import Dupla, WindowDataset, collate_windows
from dupla.conformance import GOLDEN

release = Dupla(GOLDEN)  # Or an unpacked (assembled) demonstrations directory.
windows = WindowDataset(release, episode_ids=["reference"])
episode = release["reference"]
print(episode.control_rate)  # Exact control ticks per second (Fraction).
w = episode.window_at(2, horizon_ticks=1)
print(w["observations"]["robot_text"])  # Completed words, with absolute start/end samples.
print(w["targets"]["robot_speaking"], w["targets"]["robot_text"])  # True, []
batch = collate_windows([windows[0], windows[1]])
policy_inputs = batch["observations"]
supervision = batch["targets"]
valid_pcm = supervision["robot_audio"][0, :supervision["robot_audio_lengths"][0]]
```

### Reading one window

- `episode.window_at(tick, horizon_ticks=..., history_ticks=None)` takes integer control ticks.
- `episode.window(tick=...)` takes an integer control tick. `episode.window(t=...)` takes the decision time in seconds.
  `horizon_s` and `history_s` are also in seconds. The SDK converts second-valued inputs using `episode.control_rate` and the time-to-tick rules in the format specification.

Both return the same dictionary structure:
- `observations`: everything recorded up to the decision tick.
- `targets`: future expert actions, action mask, robot PCM, completed robot words, and `robot_speaking` over the prediction horizon.
- `metadata`: window categories, `event_tags`, and optional privileged ground truth.

Audio and word histories of both speakers always start at sample zero. By default, visual, state, and executed-action histories also start at the beginning of the episode; set `history_s` or `history_ticks` to bound only image and trajectory history. To inspect raw recorded streams directly, use `episode.event_audio(id)`, `episode.open_trajectory()`, or `episode.ground_truth()`. Use `release.pair_episodes(id)` to open a counterfactual pair.

### Training windows: indexed vs generated

`WindowDataset(release, episode_ids=None, ...)` defaults to the `train` split when `episode_ids` is omitted. How windows are constructed depends on whether the release provides a `windows.jsonl` index:

| Parameter | Release has `windows.jsonl` (published releases) | No index, or episode in `window_fallback_episode_ids` |
| --- | --- | --- |
| Window positions | Exactly the published rows | Generate candidates on a stride grid anchored at control tick 0. Convert `stride_s` to control ticks to determine the spacing. Keep candidates at or after the first RGB capture whose full horizon lies within the episode and has `action_mask=True` at every step. |
| `horizon_s` | **Filter**: keeps rows whose `horizon_steps` matches; a horizon absent from the index yields 0 windows | Length of each generated window (default `1` s) |
| `stride_s` | **Ignored** | Step spacing between generated windows (default `1` s) |
| `coarse_category` / `fine_category` | Filters on published categories | Generated windows have `None` categories, so any category filter yields 0 windows |
| `history_s` | Bounds image and trajectory history | Same |

To read a custom horizon or decision tick outside the published index, call `episode.window_at()` or `episode.window()` directly.

`sampling_weights(category_weights)` resolves each window's weight from its fine category, then its coarse category, then `1.0`. An optional `transform` callable is applied to each assembled window.

### Batching and PyTorch

`collate_windows` batches windows sharing camera, clock, action, state, and horizon specs. Audio PCM is right-padded with explicit lengths; image, state, and executed-action histories are left-padded with explicit lengths; word lists remain variable-length Python lists. For PyTorch, import `TorchWindowDataset`, `build_category_sampler`, and `collate_torch_windows` from `dupla.torch`.

Static type definitions live in `dupla.types` (`Window`, `Batch`) and `dupla.torch` (`TorchBatch`), and the package ships `py.typed`.

### Performance tips

- **Bound history (`history_s`)**: leaving `history_s=None` includes every frame since the start of the episode. Setting `history_s` (for example `history_s=1`) reduces worker IPC copy volume and memory usage.
- **Use worker processes (`num_workers > 0`)**: each `Dupla` instance maintains fork-safe caches of recently opened episodes and lazily decoded RGB prefixes, so `DataLoader(..., num_workers=4)` scales cleanly under both `fork` and `spawn`.
- **Verify before training**: causal window reads only decode the RGB prefix needed up to the decision tick, so corruption near the end of an archive may not surface until later frames are read. Run `dupla verify` once before training.

## Read benchmark assets

```python
from dupla import Benchmark
from dupla.conformance import GOLDEN

case = Benchmark(GOLDEN)[0]
cursor = case.playback("u0", start_sample=1000)
cursor.advance_to(90)  # The renderer confirms 90 samples played from this clip.
policy_speech = cursor.read()  # Only played PCM on the primary audio track.
if cursor.status("reference_subtitles") == "evaluable":
    diagnostic = cursor.read("reference_subtitles")
cursor.interrupt()
score = case.milestone_result("start", 0, available=[])
assert score["status"] == "not_evaluable" and score["score"] is None
```

Use `Benchmark.get_case_ids()` to filter by suite, task, paradigm, or seen/unseen exposure axes. `case.env_binding`, `case.goals`, `case.events`, `case.audio_index()`, and `case.rules` are intended for the evaluator. Policies consume rendered observations and played PCM; the optional `reference_subtitles` diagnostic track is available only when word timings are present.

## Work with a release (CLI)

Run these commands from the root of a downloaded release directory:

```sh
dupla info ./benchmark
dupla verify ./benchmark
dupla verify ./demonstrations --partial --tmp-dir ./verify-tmp
dupla verify ./sample
dupla assemble ./demonstrations --shards train-00000.tar --out ./assembled
dupla info ./assembled
dupla verify ./assembled
dupla export-eval ./benchmark --voice unseen --limit 16 --out ./eval-preview
```

### Sharded downloads

A published `demonstrations/` directory packages whole families into tar shards indexed by `shards.json`. `dupla info` and `dupla verify` operate directly on the sharded directory. Before reading training windows with `Dupla(...)`, assemble the shards you need via `dupla assemble ... --shards ... --out DIR`, then open `DIR`.

For partial downloads, pass `--partial` to skip missing shards while verifying everything present. Sharded verification unpacks one shard at a time in `--tmp-dir` to bound scratch disk usage. Once every file in `SHA256SUMS` is downloaded, run `dupla verify .` at the release root.

### Verification

`dupla verify` checks file checksums, JSON schemas, control/audio clocks, tensor shapes, family membership, counterfactual prefix digests, transcript/word alignment, finite trajectory values, and full RGB archive CRC integrity. When both demonstrations and benchmark are present, it also checks cross-split exposure and exact resource reuse. A passing check validates the dataset assets; evaluating a policy requires a separate closed-loop runner.

## Current scope and limitations

- **Structural `event_tags` validation**: `dupla verify` checks that each window's `event_tags` field is a list of strings; dataset-specific tag semantics are documented by each release.
- **Full index loading**: constructing a `WindowDataset` over a small subset of episodes parses the release's complete `windows.jsonl` once per `Dupla` instance.
- **Full-modality window assembly**: every window reads all streams (RGB prefix, both PCM tracks, trajectory, and ground truth) before any `transform` runs.
- **Assemble before training**: sharded `demonstrations/` directories must be unpacked with `dupla assemble` before reading windows.

## Documentation

- [Format specification](https://github.com/habaniu/duplex-vla/blob/main/FORMAT.md): file layout, clocks, and causal window contract.
- [SDK architecture](https://github.com/habaniu/duplex-vla/blob/main/ARCHITECTURE.md): module map, data flow, verification pipeline, and caching.
- [Changelog](https://github.com/habaniu/duplex-vla/blob/main/CHANGELOG.md)

## License

The SDK, specification, and schemas are licensed under Apache-2.0. Datasets and third-party examples carry their own terms. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [Example provenance](src/dupla/conformance/golden/README.md)
