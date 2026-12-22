# caevac v0.1.0 修正内容

2026年12月21日 · @mikun

## 概要

修正は3件で，すべてスキャンまわりとテストの記述です．モデル本体（model.py，floorfield.py）の変更はありません．行番号は 2026-12-01 版 caevac.zip のものです．

| # | 種類 | ファイル | 内容 |
| --- | --- | --- | --- |
| 1 | バグ | caevac/scan.py（aggregate），docs/manual.tex | 未完了の試行を集計から外す |
| 2 | 改善 | caevac/scan.py（run\_scan の前） | スキャン設定ファイルの検証を追加する |
| 3 | 記述 | tests/test\_trends.py | 存在しない scripts/ への言及を直す |

下の修正案とテストは，手元のコピーに当てて全テストが通ることを確認済みです（既存44本＋追加10本＝54本）．

## 修正1：未完了の試行が集計に混ざる（バグ）

`aggregate.csv` の平均・標準偏差・標準誤差を，完了した試行（`completed == True`）だけで計算するように直します．全試行が完了している点の値は，修正の前後で変わりません．

**症状**

- `max_steps` に達した試行では，`Result.evacuation_steps` が −1 を返し（model.py），それが `summary.json` と `runs.csv` に入ります．
- `scan.py` 116行目は `None` だけを除いて平均を取るので，−1 がそのまま平均に入ります．10試行中9回が300ステップ，1回が未完了なら平均は (9×300−1)/10 ≈ 270 となり，本当の値より短く出ます．
- `mean_evac_step` と `flow_10_90_per_step` も，未完了の試行では避難できた人だけから計算されるので，同じように偏ります．
- `max_steps: 60` で試すと，`evacuation_steps_mean = -1.0` になることを確認しました．`plotscan` ではこれが −0.3 s として描かれます．

**修正（caevac/scan.py の aggregate，113〜116行目）**

```python
# 修正前
        row["n_completed"] = sum(bool(r["completed"]) for r in rs)
        for m in METRICS:
            v = np.array([r[m] for r in rs if r.get(m) is not None], dtype=float)

# 修正後
        done = [r for r in rs if r["completed"]]
        row["n_completed"] = len(done)
        for m in METRICS:
            # 未完了の試行（evacuation_steps = -1 など）は平均に入れない
            v = np.array([r[m] for r in done if r.get(m) is not None], dtype=float)
```

- 全試行が未完了の点では `_mean` が `None` になり，CSV では空欄になります．`analysis/load.py` の `_num` は空欄を NaN にするので，`plotscan` はその点を描かずに飛ばします．analysis 側の変更は要りません．
- `summary.json` と `runs.csv` の −1 は「未完了」の印としてそのまま残します．1試行ごとの値は `completed` 列と合わせて読めば判別できます．

**マニュアル（docs/manual.tex）**

- 836行目（9.2節 aggregate.csv）の説明の後に追記します：「平均などは max\_steps 以内に完了した試行だけで計算する．n\_completed が n\_runs より小さい点は，完了しやすい試行だけの平均になっているので，max\_steps を増やして計算し直す．」
- 798行目（evacuation\_steps）に追記します：「スキャンの集計（aggregate.csv）では未完了の試行を除く．」

**追加するテスト（例：tests/test\_aggregate\_incomplete.py）**

```python
import csv
import yaml
from caevac.scan import aggregate, run_scan


def test_aggregate_ignores_incomplete_runs():
    full = [
        {"p": 1.0, "completed": True,  "evacuation_steps": 300, "mean_evac_step": 150.0, "flow_10_90_per_step": 0.5},
        {"p": 1.0, "completed": True,  "evacuation_steps": 310, "mean_evac_step": 160.0, "flow_10_90_per_step": 0.4},
        {"p": 1.0, "completed": False, "evacuation_steps": -1,  "mean_evac_step": 50.0,  "flow_10_90_per_step": 0.1},
    ]
    (row,) = aggregate(full, ["p"])
    assert row["n_runs"] == 3 and row["n_completed"] == 2
    assert row["evacuation_steps_mean"] == 305.0
    assert row["mean_evac_step_mean"] == 155.0


def test_scan_all_incomplete_gives_empty_mean(tmp_path):
    base = {"geometry": {"room": {"width": 10, "height": 10,
                                  "exits": [{"side": "left", "center": 5}]}},
            "pedestrians": {"number": 40}, "simulation": {"max_steps": 20}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "scan.yaml").write_text(yaml.safe_dump(
        {"base": "base.yaml", "n_seeds": 2, "processes": 1,
         "parameters": {"model.k_S": [1.0]}}))
    out = run_scan(tmp_path / "scan.yaml", tmp_path / "out")
    (row,) = list(csv.DictReader(open(out / "aggregate.csv")))
    assert row["n_completed"] == "0"
    assert row["evacuation_steps_mean"] == ""   # -1.0 ではなく空欄
```

1つ目のテストは修正前のコードでは失敗します（平均が 203 になる）．

## 修正2：スキャン設定ファイルの検証

スキャン設定（scan\_\*.yaml）にも，通常の設定ファイルと同じ方式の検証を入れます．今は `run_scan` が `yaml.safe_load` の結果をそのまま使うので，次のことが起きます．

- `n_seed: 10` のような綴り間違いはエラーにならず，既定値の1試行で黙って走る（`seed0`，`processes` も同じ）．
- `parameters` や `base` が無いと KeyError になる．cli.py 42行目は ValueError と FileNotFoundError しか捕まえないので，Traceback がそのまま出る．
- `model.k_S: 2.0` のようにリストにし忘れると，`itertools.product` で TypeError になる．
- YAML の書式エラーも Traceback で出る．

なお `parameters` と `overrides` のキー（`model.K_S` など）の綴り間違いは，今でも `build_jobs` の中の `C.validate` が分かりやすいエラーにしています．ここは変更不要です．

**修正（caevac/scan.py）**

`run_scan` の前（62行目の後）に次を追加します．config.py の `ConfigError`，`_unknown`，`_HINT`，`_INT` をそのまま使うので，エラーの書き方は通常の設定ファイルと揃います．`ConfigError` は ValueError のサブクラスなので，cli.py はそのまま「エラー: …」の1行で表示します．

```python
_SCAN_KEYS = {"base", "name", "n_seeds", "seed0", "processes", "overrides", "parameters"}


def validate_scan(sc) -> None:
    """スキャン設定の誤りを見つけたら ConfigError を出す．"""
    if not isinstance(sc, dict):
        raise C.ConfigError(f"スキャン設定が 'キー: 値' の形になっていません{C._HINT}")
    for k in sc:
        if k not in _SCAN_KEYS:
            raise C._unknown(k, _SCAN_KEYS)
    for k in ("base", "parameters"):
        if k not in sc:
            raise C.ConfigError(f"スキャン設定に '{k}' がありません")
    if not isinstance(sc["base"], str):
        raise C.ConfigError(f"base には基準の設定ファイル名を書いてください（今の値: {sc['base']!r}）")
    params = sc["parameters"]
    if not isinstance(params, dict) or not params:
        raise C.ConfigError("parameters の下に '  model.k_S: [1.0, 2.0]' のように字下げして書いてください")
    for k, v in params.items():
        if not isinstance(v, list) or not v:
            raise C.ConfigError(f"parameters の {k} は [1.0, 2.0] のようにリストで書いてください"
                                f"（値が 1 つでも [2.0] とする．今の値: {v!r}）")
    for k in ("n_seeds", "processes"):
        if k in sc and not (C._INT[0](sc[k]) and sc[k] >= 1):
            raise C.ConfigError(f"{k} は 1 以上の整数で書いてください（今の値: {sc[k]!r}）{C._HINT}")
    if "seed0" in sc and not (C._INT[0](sc["seed0"]) and sc["seed0"] >= 0):
        raise C.ConfigError(f"seed0 は 0 以上の整数で書いてください（今の値: {sc['seed0']!r}）")
    if sc.get("overrides") is not None and not isinstance(sc["overrides"], dict):
        raise C.ConfigError("overrides の下には '  simulation.record_trajectory: false' のように字下げして書いてください")


def load_scan_config(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            sc = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise C.ConfigError(f"スキャン設定 {path} の書式（YAML）が正しくありません{C._HINT}\n{e}") from None
    validate_scan(sc)
    return sc
```

`run_scan` の64〜66行目を差し替えます．

```python
# 修正前
    scan_path = Path(scan_path)
    with open(scan_path, encoding="utf-8") as f:
        scan_cfg = yaml.safe_load(f)

# 修正後
    scan_path = Path(scan_path)
    scan_cfg = load_scan_config(scan_path)
```

修正後に `n_seed: 3` と書いたスキャン設定を `python -m caevac scan` に渡すと，次の1行が出ます．

```text
エラー: 設定に知らない項目 'n_seed' があります．もしかして 'n_seeds' ですか？（使える項目: base, n_seeds, name, overrides, parameters, processes, seed0）
```

**追加するテスト（例：tests/test\_scan\_validate.py）**

```python
import pytest
from caevac import config as C
from caevac.scan import load_scan_config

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
    from pathlib import Path
    for p in (Path(__file__).parents[1] / "configs").glob("scan_*.yaml"):
        load_scan_config(p)
```

**マニュアル（docs/manual.tex）**

- 9.1節に「スキャン設定の書き間違いも，計算を始める前にエラーとして表示される」と1文を追記します．
- 11節のテスト一覧の test\_config\_scan.py の行に，test\_scan\_validate.py（スキャン設定の書き間違いの検出）を加えます．

## 修正3：test\_trends.py の docstring

`tests/test_trends.py` 6行目は，zip に含まれていない `scripts/` を参照しています．次のどちらかにします．

```python
# 修正前
数値の一致は scripts/ の検証スクリプトで既往研究の図と比べて確認すること．

# 修正後（案）
数値の一致は，既往研究の図との比較で別途確認すること（このテストは傾向だけを見る）．
```

既往研究の再現スクリプトを後で `scripts/` に置く予定なら，文言はそのままにして，そのときに追加する形でも構いません．

## 参考：修正ではない検討事項

自分の足跡を感じるかどうかは，バグではなく更新規則の定義の選択です．今の実装は「移動元にボソンを1個置き，全員が同じ D を見る」です（model.py の `_choose_targets` と `step`）．KS2002 に合わせて自分の痕跡を除く場合は，ここを変えることになります．

基準の部屋（30×30，密度0.3，k\_S=2，α=0.3）で，直前に自分が置いた1個を差し引いて見る近似版と比べた結果です（3試行の平均）．

| k\_D | δ | 現行 \[step\] | 自分の痕跡を除外 \[step\] |
| --- | --- | --- | --- |
| 1 | 0.3 | 346 | 342 |
| 1 | 0.01 | 621 | 566 |
| 3 | 0.3 | 492 | 432 |
| 3 | 0.01 | 1262 | 1103 |
| 6 | 0.3 | 701 | 537 |
| 6 | 0.01 | 1861 | 1534 |

k\_D が大きいほど差が開くので，k\_D を大きく振るサーベイの前に決めておく必要があります．
