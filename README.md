# caevac — フロアフィールドモデルによる避難シミュレーション

セル・オートマトンのフロアフィールドモデル（Burstedde et al. 2001; Kirchner & Schadschneider 2002）による歩行者避難シミュレーション．Python + NumPy で書いており，設定ファイルを渡して実行する．計算は再現可能で，検証テストを備えている．

版ごとの変更点と，zip 版（v0.1.0）から移る手順は `CHANGELOG.md` を参照．

詳しい使い方は `docs/caevac_manual.pdf`（ソースは `docs/manual.tex`，LuaLaTeX でコンパイル）を参照．

## 構成

計算本体と，可視化・解析を別のパッケージに分けている．両者をつなぐのは保存されたファイルだけである．

```
caevac/            計算本体．計算して結果を保存するだけ（NumPy と PyYAML のみに依存）
  geometry.py        セル格子（部屋・マップファイル）
  floorfield.py      静的FF・動的FF
  model.py           更新則（Simulation）
  config.py          設定ファイルの読み込みと既定値
  io.py              実行と保存（config.yaml, result.npz, summary.json, meta.json）
  scan.py            パラメータスキャン（runs.csv, aggregate.csv）
analysis/          可視化・解析．保存ファイルだけを読み，caevac は import しない
  load.py            結果の読み込み（load_run, load_scan）
  plots.py           静的FF，避難完了曲線，スキャン結果の図
  animate.py         アニメーション
  units.py           ステップ・セル → 秒・メートルの換算係数（sec_per_step, m_per_cell）
configs/           設定ファイルとマップ
tests/             テスト
docs/              マニュアル（PDF と LaTeX ソース）
```

**単位**：計算本体はステップ数とセル数だけを扱い，秒・メートルを知らない．実時間・実寸法への換算は `analysis/units.py` の `Units(sec_per_step=0.3, m_per_cell=0.4)` で一元管理する（時間 = ステップ数 × sec_per_step）．コマンドでは `--sec-per-step`，`--m-per-cell` で変えられる．

この分離はテスト（`tests/test_separation.py`）で確かめている．本体は matplotlib を読み込まず，analysis は caevac を読み込まない．新しい解析は `analysis/` にモジュールを足すか，保存ファイルを読むスクリプトやノートブックとして書くこと．**本体に作図や解析のコードを入れないこと．**

## インストール

```bash
# WSL2 / Ubuntu では初回のみ: sudo apt install -y python3-venv python3-pip git
git clone https://github.com/m2yagyu/caevac.git
cd caevac
python3 -m venv .venv
source .venv/bin/activate    # ターミナルを開くたびに必要
pip install -e .             # 計算本体・可視化・テストに必要なものがすべて入る
python -m pytest -q          # 全テストが通ることを確認
```

最新版への更新は `caevac` フォルダで `git pull` を実行する．自分用の設定ファイルは付属のものをコピーして別名で作り，コードを改造するときは自分のブランチ（`git switch -c my-work`）で作業すると，更新とぶつからない．

## 使い方

```bash
# --- 計算（caevac）: results/<name>_<日時>/ に保存 ---
python -m caevac run  configs/room_single_exit.yaml
python -m caevac run  configs/room_single_exit.yaml --set model.k_S=4 --set seed=7
python -m caevac scan configs/scan_kS_mu.yaml           # 全組合せ × n_seeds 回，並列実行
python -m caevac scan configs/scan_exit_width.yaml
python -m caevac scan configs/scan_ks2002_fig5b.yaml    # Kirchner & Schadschneider (2002) 図 5(b) との比較
# 論文の図の正確な値は validation/ks2002/ks2002_paper_values.csv（arXiv 原稿の図から抽出）
# 再現計算の結果と，caevac の既定との違い: docs/ks2002_reproduction.pdf（ソースは .tex）

# --- 可視化・解析（analysis）: 保存された結果を読む ---
python -m analysis plot     results/<run_dir>            # overview.png（静的FF＋避難完了曲線）
python -m analysis animate  results/<run_dir>            # mp4（ffmpeg は imageio-ffmpeg に同梱）．-o a.gif で gif
python -m analysis animate  results/<run_dir> --dynamic  # 動的FFを重ねる（record_dynamic_field: true が必要）
python -m analysis plotscan results/<scan_dir> --x model.k_S --hue model.mu
python -m analysis plotscan results/<scan_dir> --x geometry.room.exits.0.width --y flow_10_90_per_step
```

アニメーションを作るには，計算時に `simulation.record_trajectory: true` を指定しておく必要がある．

Python から使う場合:

```python
# 計算
from caevac import config, geometry
from caevac.model import Simulation
from caevac.io import save
cfg, base = config.load("configs/room_single_exit.yaml")
sim = Simulation(geometry.build(cfg["geometry"], base), cfg)
res = sim.run()
run_dir = save(sim, res, cfg)

# 解析（別のスクリプトやノートブックで）
from analysis.load import load_run, load_scan
run = load_run(run_dir)
run.arrays["n_remaining"], run.summary, run.positions_at(10)
```

## モデル

1 ステップの手順（全員同時の並列更新）:

1. 各歩行者について，近傍（von Neumann 4 方向＋停止，または Moore 8 方向＋停止）への遷移確率を計算する．
   $p_{ij} \propto \exp(-k_S S_{ij})\,\exp(k_D D_{ij})\,(1-n_{ij})\,\xi_{ij}$
   - $S$：静的FF．最寄り出口までの距離．`moore` と `manhattan` では障害物を回り込む距離を Dijkstra 法で求め，`euclidean` では直線距離を使う．
   - $D$：動的FF（ボソン数）．
   - $n$：ステップ開始時の占有．
   - $\xi$：壁なら 0．
2. 確率に従って目標セルを選ぶ．
3. 競合（同じセルを複数人が狙う）があれば，確率 μ で全員停止し，そうでなければ一様ランダムに 1 人だけが動く．
4. 移動した人は元のセルにボソンを 1 個置く．その後 $D$ を減衰（確率 δ）・拡散（確率 α）させる．
5. 出口セルに入った人はそのステップの終わりに除去する．

**注意（並列更新の性質）**：ステップ開始時に人がいたセルには，その人が動き去る場合でも入れない．そのため 1 列の渋滞は「動く・止まる」を交互に繰り返し，出口 1 セルあたりの最大流量は 1/2 人/ステップ（0.3 s/step，0.4 m/cell なら約 4.2 人/m/s）になる．この性質はテスト（`tests/test_exact.py`）で確認している．

## 設定ファイル

既定値と各項目の意味は `caevac/config.py` の `DEFAULTS` にある．主な項目:

| キー | 意味 |
|---|---|
| `seed` | 乱数シード（同じ設定・シードなら同じ結果になる） |
| `geometry.room` / `geometry.map_file` | 矩形の部屋，またはテキストマップ（`#` 壁，`.` 床，`E` 出口，`P` 歩行者） |
| `pedestrians.number` / `density` / `region` | 人数または密度，配置する領域 `[y0,y1,x0,x1]` |
| `model.k_S, k_D, alpha, delta, mu` | 感度パラメータ，ボソンの拡散・減衰確率，摩擦 |
| `model.neighborhood` | `von_neumann` / `moore` |
| `model.ff_metric` | 静的FFの距離．`moore`（斜め √2）/ `manhattan` / `euclidean`（直線距離．障害物の無い部屋だけ） |
| `model.self_trace` | 自分の足跡の扱い．`none`（既定）/ `burstedde` / `burstedde_clamp` / `exact` / `last` |
| `model.exit_trace` | `true` なら出口から出る人も出口セルに足跡を残す（既定 `false`） |
| `model.boson_boundary` | 壁・領域外へ拡散する足跡: `stay`（留まる，既定）/ `absorb`（消える）/ `absorb_exit`（出口からのものだけ消える）/ `absorb_walls` |
| `model.boson_decay` | 足跡の減衰の規則: `binomial`（既定）/ `kirchner_loop`（Kirchner 2002 のコードのループを再現） |
| `model.max_bosons` | 1 セルの足跡の数の上限（既定 `null` = 上限なし） |

## 出力

`results/<name>_<日時>/` に次のファイルを保存する．

- `config.yaml`：既定値を含めた完全な設定．このファイルで再計算できる．
- `result.npz`：`n_remaining`（残り人数の時系列），`evac_step`（各人の避難ステップ），`static_field`，`traj_*`（軌跡）など．
- `summary.json`：避難完了ステップ数，平均避難ステップ，定常流出率（10〜90%，人/ステップ）．秒への換算は analysis で行う．
- `meta.json`：バージョンと実行環境．

スキャンでは次を出力する．

- `runs.csv`：1 試行 1 行．
- `aggregate.csv`：パラメータ点ごとの平均・標準偏差・標準誤差．

## テスト（`tests/`）

| ファイル | 内容 |
|---|---|
| `test_exact.py` | 厳密解との一致．自由歩行（L セル → L ステップ）．1 列の渋滞で k 番目が 2k−1 ステップ目に避難．μ=1 で競合が永久に解けない．競合の勝者が等確率 |
| `test_invariants.py` | 人数保存，1 セル 1 人，壁に入らない，近傍以外へ跳ばない（近傍の種類 × μ） |
| `test_floorfield.py` | 距離場（通路，斜め，障害物の回り込み，到達不能），ボソンの保存・減衰率 |
| `test_self_trace.py` | 自分の足跡の扱い（4 通り）の遷移確率，持ち主付きボソンの数え上げと統計 |
| `test_trends.py` | 定性的な傾向．k_S↑で避難時間↓，μ↑で避難時間↑，出口幅↑で避難時間↓ |
| `test_config_scan.py` | 設定の検証とスキャンの動作 |
| `test_scan_validate.py` | スキャン設定の書き間違いの検出 |
| `test_aggregate_incomplete.py` | 未完了の試行が aggregate.csv の平均に混ざらないこと |
| `test_analysis.py` | 保存した結果を analysis で読み込み，図とアニメーションが作れること |
| `test_separation.py` | 本体と解析が依存し合っていないこと |

モデルを改造したら必ず `pytest` を通すこと．新しい機能には，それを確かめるテストを追加すること．

## 拡張の予定

慣性（向きの保持），歩行速度の違い，複数出口の選択，煙・FDS 連携（時間変化する場で通過可能性・速度を変える）．
