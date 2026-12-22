import csv

import pytest
import yaml

from caevac import config as C
from caevac.scan import run_scan


def test_dotted():
    cfg = C.from_dict({})
    C.set_dotted(cfg, "model.k_S", 5.0)
    assert C.get_dotted(cfg, "model.k_S") == 5.0


def test_validation():
    with pytest.raises(ValueError):
        C.from_dict({"model": {"mu": 1.5}})
    with pytest.raises(ValueError):
        C.from_dict({"pedestrians": {"number": 10, "density": 0.1}})


@pytest.mark.parametrize("procs", [1, 2])
def test_scan(tmp_path, procs):
    base = {"geometry": {"room": {"width": 10, "height": 10,
                                  "exits": [{"side": "left", "center": 5}]}},
            "pedestrians": {"number": 20}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    scan = {"base": "base.yaml", "name": "t", "n_seeds": 3, "processes": procs,
            "parameters": {"model.k_S": [1.0, 3.0], "model.mu": [0.0, 0.5]}}
    (tmp_path / "scan.yaml").write_text(yaml.safe_dump(scan))
    out = run_scan(tmp_path / "scan.yaml", tmp_path / "out")
    rows = list(csv.DictReader(open(out / "runs.csv")))
    agg = list(csv.DictReader(open(out / "aggregate.csv")))
    assert len(rows) == 12 and len(agg) == 4
    assert all(r["completed"] == "True" for r in rows)


def test_scan_cli_parallel(tmp_path):
    """python -m caevac scan を並列（spawn）で実行しても正しく終わる．"""
    import subprocess
    import sys
    base = {"geometry": {"room": {"width": 8, "height": 8,
                                  "exits": [{"side": "left", "center": 4}]}},
            "pedestrians": {"number": 10}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "scan.yaml").write_text(yaml.safe_dump(
        {"base": "base.yaml", "name": "p", "n_seeds": 2, "processes": 2,
         "parameters": {"model.k_S": [1.0, 2.0]}}))
    subprocess.run([sys.executable, "-m", "caevac", "scan", str(tmp_path / "scan.yaml"),
                    "--out", str(tmp_path / "out")], check=True, timeout=120)
    (out,) = (tmp_path / "out").iterdir()
    assert len(list(csv.DictReader(open(out / "runs.csv")))) == 4


ROOM = "geometry:\n  room:\n    width: 10\n    height: 8\n    exits:\n      - {side: right, center: 3, width: 1}\npedestrians:\n  number: 5\n"


@pytest.mark.parametrize("text, msg", [
    ("seed:1\n", "キー: 値"),                              # コロンの後に空白なし
    ("seed：1\nname: a\n", "YAML"),                        # 全角コロン
    ("seed:　1\n" + ROOM, "全角"),                     # 全角スペース
    ("seed: 1\n" + ROOM + "model:\n  K_S: 2.0\n", "k_S"),  # 大文字・小文字
    ("seed: 1\nk_S: 2.0\n" + ROOM, "model:"),              # 字下げ忘れ
    ("seed: 1\n" + ROOM + "model:\n\tk_S: 2.0\n", "YAML"),  # タブ
    ("seed: 1\n" + ROOM.replace("width: 10", "width: 10セル"), "整数"),
    ("seed: 1\n" + ROOM.replace("right", "rigth"), "side"),
    ("seed: 1\n" + ROOM + "simulation:\n  record_trajectory: yes please\n", "true"),
])
def test_friendly_errors(tmp_path, text, msg):
    """学生がよくする書き間違いを，分かりやすいメッセージで検出する．"""
    p = tmp_path / "c.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(C.ConfigError, match=msg):
        C.load(p)


def test_example_configs_are_valid():
    from pathlib import Path
    paths = [p for p in (Path(__file__).parents[1] / "configs").glob("*.yaml")
             if not p.name.startswith("scan_")]
    assert len(paths) >= 3
    for p in paths:
        C.load(p)


def test_physical_section_removed(tmp_path):
    """時間・長さの換算は analysis 側に移したので，physical は分かりやすいエラーにする．"""
    p = tmp_path / "c.yaml"
    p.write_text("seed: 1\n" + ROOM + "physical:\n  dt: 0.3\n", encoding="utf-8")
    with pytest.raises(C.ConfigError, match="analysis"):
        C.load(p)
