# KS2002 の図の数値

`ks2002_paper_values.csv` は，Kirchner & Schadschneider (2002), Physica A 312, 260 の
図 5(b), 7(a), 7(b), 8(a) に描かれた曲線の値です．arXiv:cond-mat/0203461 の原稿に含まれる
ベクター形式の図（xmgr が出力した EPS）から，折れ線の座標を読み出し，目盛りのラベルで
データの値に換算しました．目で読み取った値ではありません．

- 列: `figure, k_S, k_D, alpha, delta, T`（T は 500 標本の平均の避難時間，単位はステップ）
- 精度: EPS の座標は整数なので，T の分解能は図 5(b) で約 3.6 ステップ，図 7 で約 2.9 ステップ
- 図 8(a) は横軸が alpha（k_S = k_D = 0.4）
- 確認: 図 7(a) の alpha = 0.3 は図 5(b) の k_S = 0.4 と，図 7(b) の delta = 0.3 は図 7(a) の
  alpha = 0 と，図 8(a) の alpha = 0 は図 7(b) の k_D = 0.4 と，それぞれ数ステップ以内で一致します．

作り直すとき（`<dir>` は arXiv の原稿 https://arxiv.org/e-print/cond-mat/0203461 を展開した場所）:

```bash
.venv/bin/python -I validation/ks2002/build_csv.py <dir> validation/ks2002/ks2002_paper_values.csv
```

# 報告書の表と図を作り直す

`make_tables.py` は，`configs/ks2002_repro/` のスキャンの結果を集め，報告書
（`docs/ks2002_reproduction.pdf`）の表 1 と図 1〜3 を作ります．手順の詳細は報告書の
「再現計算の詳細な手順」の節を参照してください．

```bash
for f in configs/ks2002_repro/*.yaml; do
    .venv/bin/python -m caevac scan "$f" --out results/ks2002_repro
done
.venv/bin/python validation/ks2002/make_tables.py results/ks2002_repro results/ks2002_repro/tables
```
