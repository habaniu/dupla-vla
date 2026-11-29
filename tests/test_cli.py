import json

import pytest

import dupla
from dupla.cli import main


def test_cli(release, tmp_path, capsys):
    assert main(["info", str(release)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["demonstrations"]["episodes"] == 4 and info["benchmark"]["total"] == 2
    assert main(["verify", str(release)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["export-eval", str(release), "--out", str(tmp_path / "subset"), "--script", "seen"]) == 0
    assert json.loads(capsys.readouterr().out)["total"] == 1


def test_cli_version(capsys):
    assert dupla.__version__ == "0.1.0"
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "0.1.0" in capsys.readouterr().out
