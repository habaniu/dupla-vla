# DUPLA Interchange Format

This specification defines the portable DUPLA on-disk format (`dupla-*/0.1` schemas) and the SDK's causal reading contract.

## 1. Components and clocks

A DUPLA release contains `demonstrations/`, `benchmark/`, or both; either component can be used independently.

- **Path safety & hashes**: all declared asset paths resolve relative to the declaring file and must stay inside their component root. File digests use SHA-256 of raw file bytes; numeric array digests use SHA-256 of C-order little-endian bytes in the recorded dtype.
- **Shared timeline**: each episode declares `control_hz`, `control_steps` (`N`), `audio_sample_rate`, and `audio_samples`. Both mono PCM16 channels (`user.wav`, `robot.wav`) start at state `0` and span the exact duration of the `N` control steps (`audio_samples * control_hz == N * audio_sample_rate`).
- **Control & capture convention**: action `k` transitions state `k` to state `k + 1`. An RGB capture at tick `k` is available before action `k`.
- **Decision boundary in audio samples**: `s(k) = floor(k * audio_sample_rate / control_hz)`.
- **Time-to-tick conversion**: durations passed to the SDK in seconds must align to integer control ticks. Floating-point values snap to the nearest tick only within one float ULP (when smaller than half a tick); exact `Fraction` and decimal strings are checked without rounding.

## 2. Demonstrations, states, and optional ground truth

### Component manifest (`dupla-dataset/0.1`)
Declares `info`, `event_audio`, `action_specs`, `state_specs`, episode rows, families, and counterfactual pairs. Every episode belongs to exactly one family and split. A singleton family has one episode and an empty pair list. Subsets and tar shards always preserve whole families.

### Episode streams (`dupla-episode/0.1`)
Each episode references its `action_spec_id` and `state_spec_id` from the manifest:
- **Actions (`trajectory.h5`)**: `actions` and `executed_actions` are numeric `[N, D]` arrays; `action_mask` is a boolean `[N]` array.
- **Proprioception (`trajectory.h5`)**: each field in `state_spec.fields` declares trailing `shape` (`[]` for scalars), numeric/boolean `dtype`, `unit`, and coordinate `frame`, stored at `states/<name>` with shape `[N + 1, *shape]`.
- **Vision (`rgb.npz`)**: `uint8` captures in `[capture, camera, height, width, channel]` (`MVHWC`, RGB) order with strictly increasing integer capture ticks. Camera order and archive keys are declared in `episode.json`.

### Optional privileged ground truth
Privileged streams under `ground_truth/` in `trajectory.h5` are optional (for example, hardware recordings may omit them). Each declared stream specifies its `axis` under `streams.trajectory.ground_truth.<name>.axis`:

| Axis | HDF5 layout | Slice returned for action interval `[k, j)` |
| --- | --- | --- |
| `state` | `ground_truth/<name>`, `N + 1` rows | States `k` through `j` inclusive |
| `interval` | `ground_truth/<name>`, `N` rows | Rows `k` through `j - 1` |
| `event` | `ground_truth/<name>/{ticks,values}`, equal lengths | Ticks in `[k, j)`, plus terminal tick `N` when `j == N` (repeated ticks allowed) |

Optional simulator replay metadata lives under `extensions.<backend>`. Ground truth is exposed via `Episode.ground_truth()` and `window["metadata"]["ground_truth"]`; omitting it returns `{}`.

### Speech events and alignment
Each event in `episode.json` records `role` (`user` or `robot`), reference `text`, `category`, clip bounds (`clip_start_sample`, `clip_end_sample`), voice envelope (`voice_onset_sample`, `voice_offset_sample`), `voiced_intervals`, and `word_alignment`:
- User events also declare `control_op` and `determination_sample`; robot events declare a nullable `ref_event_id`.
- On-disk `word_alignment` entries store `{word, start_sample, end_sample}` **relative to the clip**.
- `voiced_intervals` are disjoint, positive-duration `[start, end)` intervals in **absolute episode samples** within the played clip. Their outer bounds match `[voice_onset_sample, voice_offset_sample]`; internal pauses may split one utterance into multiple intervals.
- For interrupted utterances, transcripts and alignments cover only completed words in the actual playback; a cut syllable contributes played audio without a completed word.

## 3. Causal training windows and counterfactual pairs

For decision tick `k` and horizon `h`, write `b = s(k)` and `e = s(k + h)`. The reader converts word timings to absolute episode samples and orders them by `(end_sample, start_sample)` per speaker track, preserving genuine overlap.

| Window field | Returned value |
| --- | --- |
| `observations.user_audio`, `robot_audio` | Recorded mono PCM16 samples over `[0, b)` for each speaker |
| `observations.user_text`, `robot_text` | Completed aligned words of that speaker with `end_sample <= b` |
| `observations.rgb_frames`, `rgb_ticks`, `proprioception_history`, `executed_actions` | Captures through `k`, states through `k`, executed actions before `k` (bounded by `history_s` / `history_ticks` when set) |
| `observations.rgb`, `history_rgb`, `proprioception` | Convenience single-step views (`rgb` at latest causal frame, `proprioception` at `k`, `history_rgb` at lookback) |
| `targets.robot_audio`, `robot_text` | Actual robot PCM over `[b, e)`, and completed robot words with `b < end_sample <= e` |
| `targets.robot_speaking` | `True` iff `[b, e)` has positive overlap with any robot `voiced_intervals` entry (may be `True` with empty `robot_text` during a partial word) |
| `targets.expert_actions`, `action_mask` | Steps `[k, k + h)` |
| `metadata` | Index categories, `event_tags`, `phase` convenience view (when present), and `ground_truth` over `[k, k + h)` |

### Causality guarantees
- Adjacent non-overlapping windows assign every completed word to **at most one** target window; at the next decision it moves into observation history.
- A half-spoken word immediately contributes its played PCM samples without leaking its uncompleted word token.
- Changing future actions or speech after `(k, b)` cannot alter any field in `observations`. Task IDs, full transcripts, future user words, event intent, goal predicates, and scoring rules stay outside `observations`.

### Window index and batching
- By default, the reader returns the complete past; `history_s` / `history_ticks` bound only captured RGB frames, proprioception history, and executed actions (retaining the active RGB frame at the left boundary).
- A `windows.jsonl` row stores `episode_id`, `decision_tick`, `horizon_steps`, `coarse_category`, `fine_category`, and optional `event_tags`, unique by `(episode_id, decision_tick, horizon_steps)`. Without an index, `WindowDataset` generates fully supervised windows from `action_mask`. Category sampling weights resolve from `fine_category`, then `coarse_category`, then `1.0`.
- NumPy and PyTorch collators require matching camera, clock, action, state, and horizon specs. PCM tracks are right-padded with lengths; visual, state, and executed-action histories are left-padded with lengths; word records stay variable-length lists.

### Counterfactual pairs
Each pair links a `reference` branch and an `intervention` branch at `(physics_fork_tick, audio_fork_sample)`. Published `prefix_sha256` digests cover:
- `actions` and `executed_actions` before `physics_fork_tick`;
- every `states/<name>` through `physics_fork_tick` (plus `sim_states` when MuJoCo replay states are declared);
- `rgb_frames` and `rgb_ticks` through `physics_fork_tick`;
- For `user_pcm` and `robot_pcm`, hash the PCM samples in `[0, audio_fork_sample)`.
- For `user_text` and `robot_text`, keep each speaker's absolute word records with `end_sample <= audio_fork_sample`.
  Sort by `(end_sample, start_sample)`, preserving input order for ties.
  Hash the bytes returned by `json.dumps(words, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")`.

## 4. Public benchmark and evidence

A benchmark manifest (`dupla-benchmark/0.1`) indexes end-to-end evaluation cases (`dupla-case/0.1`), their three exposure axes (`voice`, `wording`, `script`, each `seen` or `unseen`), a timing/scoring profile, and speech provenance.

### Case bindings and rules
- **`assets.env_binding`**: declares `backend`, backend-specific `spec`, `capabilities`, and optional `resources.<name>` (`path` + SHA-256). LIBERO initial states include array SHA-256 and seed.
- **`rules.goals.<id>`**: declares a human-readable `description` and `verifier` (`kind` and `spec`). Standard verifier kinds are `bddl_predicate`, `env_success_fn`, `human_or_vlm_rubric`, and `dynamic_state_qa`; custom kinds can advertise `verifier:<kind>`.
- **Milestones and scheduling**: milestone `check` values are `motion`, `stop`, `goal`, `clarification`, `cancel`, and `return`; `trigger` values are `ready`, `motion`, and `paused` (concurrent dialogue events may also use `robot_voiced`). Any verifier, milestone, concurrent event, or `reference_branch` may declare additional `requires_evidence`.

### Evidence-gated scoring
- `case.evidence()` reports requirements against backend capabilities; pass rollout-supplied evidence to `case.evidence(available)` or `case.milestone_result(milestone_id, score, available=...)`.
- Missing required evidence always yields `status="not_evaluable"` and `score=None` (even if a caller supplies `0`). A verified failure with complete evidence can score `0`.
- For concurrent events or reference branches, pass the selected entry to `dupla.evidence.evidence_result()`. Evaluation summaries should report evaluable coverage separately from scores.

### Speech playback tracks
- **Primary track (`native_pcm`)**: delivers **only played PCM** to the policy. Call `cursor.advance_to(played_samples)` as the renderer plays audio, using one cursor per clip (including robot self-speech).
- **Diagnostic track (`reference_subtitles`)**: additionally exposes completed reference words with absolute timestamps when `word_alignment` is present; otherwise `cursor.status("reference_subtitles")` returns `"not_evaluable"`.
- **Interruption**: calling `cursor.interrupt()` seals the clip at the played sample count and discards unplayed tail audio and unfinished words. Case rules, media indexes, expected answers, and unplayed clips remain evaluator-side.

## 5. Validation, conformance, and utilities

- **Schemas and `dupla verify`**: the package includes four Draft 2020-12 JSON schemas (`manifest`, `episode`, `windows_index`, `benchmark_case`). `dupla verify` checks schemas, file/array checksums, clocks, shapes, finiteness, family/pair structure, counterfactual prefixes, public benchmark leakage guardrails, and transcript-to-word alignment (Unicode NFKC, casefolding, punctuation normalization, and word-boundary matching, including spaceless scripts such as Chinese).
- **Conformance (`dupla conformance`)**: runs the bundled golden fixture covering cross-boundary words, interrupted audible syllables, counterfactual prefix equality, a hardware trajectory without privileged ground truth, evidence gating, and playback tracks.
- **Export & shard assembly**: `dupla export-eval` writes a self-contained benchmark subset preserving WAVs, initial states, exposure groups, and verifiers. `dupla assemble` verifies shard tar digests, merges whole families, and checks spec compatibility.
