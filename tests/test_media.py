from concurrent.futures import ThreadPoolExecutor
import io
import shutil
import zipfile

import numpy as np
import pytest

from dupla import Dupla, verify_release
from dupla._media import RgbArchive
from dupla.conformance import GOLDEN


class _StreamingZip(io.BytesIO):
    """Force the ZIP writer to emit data descriptors."""

    def seek(self, *args):
        raise io.UnsupportedOperation("not seekable")


def _npy(array, version=(1, 0)):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, version=version, allow_pickle=False)
    return stream.getvalue()


@pytest.mark.parametrize(("compression", "version", "fortran", "suffix"), [
    (zipfile.ZIP_STORED, (1, 0), False, ""),
    (zipfile.ZIP_DEFLATED, (2, 0), False, ".npy"),
    (zipfile.ZIP_DEFLATED, (1, 0), True, ""),
    (zipfile.ZIP_BZIP2, (3, 0), False, ""),
])
def test_concurrent_rgb_prefixes(tmp_path, compression, version, fortran, suffix):
    p = tmp_path / "rgb.npz"
    data = np.random.default_rng(22).integers(0, 256, (21, 2, 56, 64, 3), dtype=np.uint8)
    if fortran:
        data = np.asfortranarray(data)
    ticks = np.arange(len(data)) * 2
    out = _StreamingZip()
    with zipfile.ZipFile(out, "w", compression=compression) as archive:
        with archive.open("pixels.npy", "w", force_zip64=True) as member:
            member.write(_npy(data, version))
        archive.writestr("capture.npy", _npy(ticks))
    p.write_bytes(out.getvalue())

    rgb = RgbArchive(p, "pixels" + suffix, "capture" + suffix)
    stops = [1, 4, 2, 9, 3, 15, 12, 19, 21]
    first = rgb.prefix(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for stop, prefix in zip(stops, pool.map(rgb.prefix, stops)):
            np.testing.assert_array_equal(prefix, data[:stop])
            assert not prefix.flags.writeable
    np.testing.assert_array_equal(first, data[:1])
    frames, capture = rgb.all()
    np.testing.assert_array_equal(frames, data)
    np.testing.assert_array_equal(capture, ticks)
    assert not frames.flags.writeable and not capture.flags.writeable


@pytest.mark.parametrize("warm", [False, True])
def test_full_rgb_verification_detects_storage_damage(tmp_path, warm):
    root = tmp_path / "demonstrations"
    shutil.copytree(GOLDEN / "demonstrations", root)
    ep = Dupla(root)["so100"]
    path = ep.root / "rgb.npz"
    with np.load(path) as source:
        pixels, ticks = source["images"], source["ticks"]
    np.savez(path, images=pixels, ticks=ticks)
    # Simulate one damaged pixel in a stored image member; the original CRC remains in the ZIP.
    data = bytearray(path.read_bytes())
    body = _npy(pixels)
    end = data.index(body) + len(body) - 1
    data[end] ^= 1
    path.write_bytes(data)
    if warm:
        np.testing.assert_array_equal(ep.frame_at(ep.first_tick)[0], pixels[0])
        try:
            ep.frame_at(ep.steps)
        except zipfile.BadZipFile:
            pass
    with pytest.raises(zipfile.BadZipFile):
        ep.verify_streams()
    with pytest.raises(zipfile.BadZipFile):
        ep.rgb_frames()
    report = verify_release(root)
    assert not report["ok"] and any("so100" in msg and "CRC" in msg for msg in report["errors"])


def test_truncated_archive_is_reported(tmp_path):
    root = tmp_path / "demo"
    shutil.copytree(GOLDEN / "demonstrations", root)
    path = root / "episodes/so100/rgb.npz"
    path.write_bytes(path.read_bytes()[:-24])
    result = verify_release(root)
    assert not result["ok"] and any("so100" in message for message in result["errors"])
