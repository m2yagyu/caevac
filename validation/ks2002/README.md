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
