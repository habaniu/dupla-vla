# DUPLA golden conformance release

Run `dupla conformance` for the checked expectations in `expected.json`. The demonstration and benchmark components are independently readable. `dupla verify` also checks their serialized schemas, media, named states, timing, and both branches' prefix digests.

The small reference and intervention use synthetic deterministic signals and a 1 kHz sample clock for exact comparisons. At sample 300 the interrupted branch cuts the word “moving” in mid-playback. The prefix contains its played PCM and the completed word “Okay”. The disjoint robot voicing intervals describe the actual generated signal. The reference later completes “moving” at sample 330. Audio, words, states, frames and past actions must agree across the fork. Dense state, interval and sparse contact labels are privileged metadata.

## Physical robot excerpt

`demonstrations/episodes/so100` contains the first four actions, five measured six-dimensional joint states and five top-camera captures from episode 0 of Hugging Face LeRobot's SO-100 pick-and-place dataset. Source rows 0–4 are at 30 Hz. The RGB frames were resized to 32 × 24. Joints and controls retain the original numerical values. The two silent PCM channels are controlled fixture inputs added for conformance. The source contains no microphone recording. No simulator ground truth was generated. The fixture is for interoperability testing.

Source revision `728583b5eaf9e739a7f119e2def466fa1d552402`, files `data/chunk-000/file-000.parquet`, `videos/observation.images.top/chunk-000/file-000.mp4`, and `meta/info.json`. The upstream dataset card specifies Apache-2.0. The accompanying SO100-LICENSE.txt contains its license. [Pinned dataset and card](https://huggingface.co/datasets/lerobot/svla_so100_pickplace/tree/728583b5eaf9e739a7f119e2def466fa1d552402)
