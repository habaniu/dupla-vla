# DUPLA

DUPLA is a data protocol and Python SDK for full-duplex vision-language-action (VLA). It aligns camera images, robot states and actions, and separate user and robot audio tracks on a shared timeline.

## What it does

- **Prepare training windows.** Load the observations available at each decision and the expert action and robot speech targets for the next window.
- **Read benchmark cases.** Load scene setup, audio instructions, goals, and scoring rules.
- **Validate data.** Check timing and file integrity, and verify that paired trajectories share the same history before an intervention.

LIBERO-OmniDuplex uses DUPLA for its training data and evaluation benchmark. [Dataset](https://huggingface.co/datasets/habaniu/Libero-OmniDuplex) · [Format specification](FORMAT.md)

## License

The SDK, specification, and schemas are licensed under Apache-2.0. Datasets and third-party examples carry their own terms. [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [Example provenance](src/dupla/conformance/golden/README.md)
