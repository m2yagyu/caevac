# 変更履歴

計算結果の `meta.json` の `caevac_version` で，どの版で計算した結果かがわかる．

## v0.2.0（2026-12-22）

GitHub（https://github.com/m2yagyu/caevac）からの配布を始めた版．

### バグ修正

- **スキャンの集計に未完了の試行が混ざっていた．**
  `max_steps` 以内に避難が終わらなかった試行は `evacuation_steps = -1` になるが，`aggregate.csv` の平均・標準偏差・標準誤差にこの -1 がそのまま入っていた．
  完了した試行だけで計算するように直した．全試行が未完了の点では平均の欄が空になる．
  - 影響があるのは `aggregate.csv` で `n_completed` が `n_runs` より小さい点だけ．全点で両者が等しければ，値は v0.1.0 と同じ．
  - `run` で 1 回だけ計算した結果と `runs.csv` は影響を受けない．
- **スキャン設定の書き間違いが見逃されていた．**
  `n_seed: 10` のような綴り間違いはエラーにならず，既定値の 1 試行で黙って計算していた．
  計算を始める前に，項目名・必須項目・値の形を確かめてエラーを出すようにした．
  v0.1.0 で書き間違いのあったスキャン設定は，v0.2.0 ではエラーで止まる．

### 追加

既定値はすべて v0.1.0 と同じ動作になる（同じ設定・同じシードなら同じ結果）．

- `model.ff_metric: euclidean`：静的フロアフィールドに出口までの直線距離を使う（Kirchner & Schadschneider 2002 の付録 A）．障害物のある部屋では使えない．
- `model.self_trace`：自分が残した足跡の扱い．`none`（既定）/ `burstedde` / `burstedde_clamp` / `exact`．
- `model.exit_trace`：出口から出る人も出口セルに足跡を残すか（既定 `false`）．
- `configs/ks2002.yaml`：Kirchner & Schadschneider (2002) と同じ部屋．
- `configs/scan_ks2002_fig5b.yaml`，`configs/scan_ks2002_fig7a.yaml`：同論文の図 5(b)，図 7(a) との比較．

### zip 版（v0.1.0）から移る手順

zip を展開したフォルダでは `git pull` は使えない．新しく `git clone` してから，自分の設定と結果を移す．

```bash
cd ~
mv caevac caevac_zip                                     # 旧版をよけておく
git clone https://github.com/m2yagyu/caevac.git
cp -rn caevac_zip/configs/. caevac/configs/              # 自分で作った設定だけを足す
cp -r  caevac_zip/results caevac/                        # 計算結果を移す
cd caevac
python3 -m venv .venv                                    # 仮想環境は作り直す
source .venv/bin/activate
pip install -e .
python -m pytest -q
```

- 付属の設定ファイルを直接書き換えていた場合は，別名でコピーし直す（そのままだと次の `git pull` でぶつかる）．
- 移した `results/` は v0.1.0 で計算したもの．スキャンの `aggregate.csv` で `n_completed` が `n_runs` より小さい点があれば，v0.2.0 で計算し直す．
- `caevac/` のコードを書き換えていた場合は，その変更を手で移す．

以後の更新は `git pull` で受け取る．

## v0.1.0（2026-12-01）

zip（caevac.zip）で配布した最初の版．
