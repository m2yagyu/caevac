"""スキャン設定（scan_*.yaml）の書き間違いを，計算を始める前に分かりやすいメッセージで検出できること．"""
from pathlib import Path

import pytest

from caevac import config as C
from caevac.scan import build_jobs, load_scan_config

OK = "base: room_single_exit.yaml\nparameters:\n  model.k_S: [1.0, 2.0]\n"


@pytest.mark.parametrize("text, msg", [
    (OK + "n_seed: 10\n", "n_seeds"),                 # 綴り間違い → もしかして
    ("base: a.yaml\n", "parameters"),                 # parameters が無い
    ("parameters:\n  model.k_S: [1]\n", "base"),      # base が無い
    ("base: a.yaml\nparameters:\n  model.k_S: 2.0\n", "リスト"),  # リストでない
    (OK + "n_seeds: 0\n", "1 以上"),
    (OK + "processes: 4コア\n", "整数"),
    ("base: a.yaml\nparameters:\n\tmodel.k_S: [1]\n", "YAML"),    # タブ
])
def test_scan_config_errors(tmp_path, text, msg):
    p = tmp_path / "s.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(C.ConfigError, match=msg):
        load_scan_config(p)


def test_example_scan_configs_are_valid():
    paths = list((Path(__file__).parents[1] / "configs").glob("scan_*.yaml"))
    assert paths
    for p in paths:
        sc = load_scan_config(p)
        base, base_dir = C.load(p.parent / sc["base"])
        build_jobs(sc, base, base_dir)  # 全パラメータ点の設定が正しいこと
