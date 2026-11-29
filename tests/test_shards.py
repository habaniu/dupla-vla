import copy
from hashlib import sha256
import io
import json
import tarfile

import pytest

from dupla import Dupla, WindowDataset, assemble_shards, verify_release
from dupla.conformance import GOLDEN

from .helpers import dump, file_hash, load, save


def test_verified_shard_assembly(prepare_shards, tmp_path):
    root = prepare_shards
    joined = assemble_shards(root, tmp_path / "joined")
    data = Dupla(joined)
    assert len(data) == 4 and len(data.pairs) == 2
    assert data.window_fallback_episode_ids == {"solo"}
    assert len(WindowDataset(data, ["solo"])) == 1
    assert verify_release(joined)["ok"]
    subset = assemble_shards(root, tmp_path / "paired", shards=["multi.tar"])
    assert Dupla(subset).get_family_ids() == ["multi"]
    report = verify_release(root)
    assert report["ok"] and report["shards_checked"] == 2


@pytest.mark.parametrize("name, link", [("../escaped.txt", False), ("safe.txt", True)])
def test_shard_rejects_unsafe_members(tmp_path, name, link):
    root = tmp_path / "packed"
    root.mkdir()
    archive = root / "unsafe.tar"
    with tarfile.open(archive, "w") as stored:
        entry = tarfile.TarInfo(name)
        if link:
            entry.type, entry.linkname = tarfile.SYMTYPE, "../escaped.txt"
            stored.addfile(entry)
        else:
            entry.size = 1
            stored.addfile(entry, io.BytesIO(b"x"))
    dump(root / "shards.json", {"schema": "dupla-shards/0.1", "shards": [{
        "path": archive.name, "bytes": archive.stat().st_size, "sha256": file_hash(archive),
        "manifest": "manifest.json", "episode_ids": [], "family_ids": [], "pair_ids": [],
    }]})
    target = tmp_path / "out"
    with pytest.raises(ValueError, match="shard member"):
        assemble_shards(root, target)
    assert not target.exists() and not list(tmp_path.rglob("escaped.txt"))


@pytest.mark.parametrize("incompatible", [False,True])
def test_shards_keep_compatible_state_specs(tmp_path, incompatible):
    source = GOLDEN/"demonstrations"
    master = load(source/"manifest.json")
    rows = []
    for i, family in enumerate(master["families"]):
        part = tmp_path/("part"+str(i)); part.mkdir()
        ids = family["member_episode_ids"]
        payload = dict(master, episodes=[r for r in master["episodes"] if r["id"] in ids],
                       families=[family], pairs=[p for p in master["pairs"] if p["id"] in family["pair_ids"]])
        if incompatible and i:
            payload = copy.deepcopy(payload)
            payload["state_specs"]["fixture_cartesian"]["fields"]["handle_position"]["unit"] = "cm"
        save(part/"manifest.json",payload)
        windows = [json.loads(line) for line in (source/"windows.jsonl").read_text().splitlines()]
        (part/"windows.jsonl").write_text("".join(json.dumps(w)+"\n" for w in windows if w["episode_id"] in ids))
        archive = tmp_path/(family["id"]+".tar")
        with tarfile.open(archive,"w") as tar:
            for file in part.iterdir():
                tar.add(file,arcname=file.name)
            for key in ids:
                tar.add(source/"episodes"/key,arcname=f"episodes/{key}")
        rows.append({"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha256(archive.read_bytes()).hexdigest(),
                     "manifest":"manifest.json","episode_ids":ids,"family_ids":[family["id"]],"pair_ids":family["pair_ids"]})
    save(tmp_path/"shards.json",{"schema":"dupla-shards/0.1","shards":rows})
    dest = tmp_path/"joined"
    if incompatible:
        with pytest.raises(ValueError, match=r"[.]tar: incompatible state_specs"):
            assemble_shards(tmp_path,dest)
        assert not dest.exists()
    else:
        assert verify_release(assemble_shards(tmp_path,dest))["ok"]


def test_assembled_manifest_declares_state_specs(prepare_shards, tmp_path):
    packed = prepare_shards
    assembled = assemble_shards(packed, tmp_path / "out")
    manifest = json.loads((assembled / "manifest.json").read_text())
    assert manifest["schema"] == "dupla-dataset/0.1"
    assert "fixture_state" in manifest["state_specs"]


def test_assemble_shards_preserves_bytes_and_cleans_staging(tmp_path, two_shards):
    sharded = two_shards
    out = tmp_path / "assembled_out"
    assembled = assemble_shards(sharded, out)
    assert assembled == out.resolve()
    assert not any(p.name.startswith(".shard-") for p in tmp_path.iterdir())
    report = verify_release(assembled)
    assert report["ok"]
