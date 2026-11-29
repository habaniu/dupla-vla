"""Clean local reader, training window builder, validator and exporter for DUPLA releases."""
from importlib.metadata import PackageNotFoundError, version

from .benchmark import Benchmark, BenchmarkCase
from .dataset import Dupla
from .episode import Episode
from .shards import assemble_shards
from .speech import SpeechPlayback
from .verify import verify_release
from .windows import WindowDataset, collate_windows

__version__: str
try:
    __version__ = version("dupla-vla")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "Benchmark", "BenchmarkCase", "Dupla", "Episode", "SpeechPlayback", "WindowDataset",
    "__version__", "assemble_shards", "collate_windows", "verify_release",
]
