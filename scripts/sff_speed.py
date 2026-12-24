"""静的フロアフィールド（SFF）だけで歩く 1 人の速さを測り，理論値と比べる図を作るスクリプト．

【何をするか】
  部屋に歩行者を 1 人だけ置き，k_D = 0（動的フロアフィールドの影響なし）で出口まで歩かせる．
  k_S を変えて，出口へ向かう平均の速さ v [cell/step] を測り，理論値と比べる．
    → 図 sff_speed_vs_kS.png（縦軸 v，横軸 k_S，点線が理論値）
  近傍は von Neumann（上下左右＋停止）と Moore（8 方向＋停止）の 2 通り．
  測った値は CSV にも保存する．保存先は既定でこのスクリプトと同じフォルダ（scripts/）．

【なぜ 1 人・k_D = 0 にするか】
  1 人なら他人との競合（同じセルの取り合い）も，他人の足跡も無い．
  k_D = 0 なら自分の足跡の影響も無い．すると各ステップの行き先の確率は SFF だけで決まり，
  「距離場から遷移確率への変換」が式どおりかを，他の効果と切り離して確かめられる．
  （DFF の確認 boson_scale.py と同じ考え方で，SFF だけを切り出した試験である．）

【部屋の作り方】
  出口を右の壁の全面に置く．すると出口までの距離 d は「右の壁までの横の距離」だけになり，
  上下に動いても d は変わらない．部屋は上下に十分広くし（壁に届くと選択肢が減って速くなる），
  出発点の後ろにも余裕を取る．

【理論値】
  caevac では，行き先 j を選ぶ重みは exp(-k_S (d_j - d_0))（d_0 は今いるセルの距離）．
  確率は「その選択肢の重み ÷ 全選択肢の重みの合計」．

  von Neumann（5 つの選択肢）:
      前 1 つ（d が 1 減る）: e^{k_S}    後ろ 1 つ（d が 1 増える）: e^{-k_S}
      上・下（d は変わらない）: 1, 1     留まる: 1
    平均の速さ = 前に進む確率 − 後ろに戻る確率
      v = (e^{k_S} - e^{-k_S}) / (e^{k_S} + e^{-k_S} + 3) = 2 sinh k_S / (2 cosh k_S + 3)
    分母の +3 は，d が変わらない 3 つの選択肢（上・下・留まる）の重み 1 の合計．

  Moore（9 つの選択肢）:
      前・右上・右下の 3 つ（d が 1 減る）: e^{k_S} ずつ
      後ろ・左上・左下の 3 つ（d が 1 増える）: e^{-k_S} ずつ
      上・下・留まる（d は変わらない）: 1 ずつ
      v = 3(e^{k_S} - e^{-k_S}) / (3e^{k_S} + 3e^{-k_S} + 3) = 2 sinh k_S / (2 cosh k_S + 1)

  どちらも k_S → ∞ で v → 1（毎ステップ必ず前進），k_S → 0 で v → 0．

【測り方】
  出口から距離 D_START のセルから歩き始め，出口に入るまでのステップ数 T を N_RUNS 回測る．
  1 ステップに横の距離は 0 か ±1 しか変わらないので，出口にはちょうど D_START 進んだ時点で着く．
  このとき平均の到着時間は E[T] = D_START / v になる（ワルドの等式）．そこで v = D_START / 平均 T とする．
  誤差棒は平均 T の標準誤差から求めた v の標準誤差．

【使い方】
  caevac をインストールした仮想環境で
      python scripts/sff_speed.py              # 図と CSV を scripts/ に保存
      python scripts/sff_speed.py --out 別の場所
  このスクリプトは caevac を import するので，analysis/ ではなく scripts/ に置く．
  計算には数分かかる（2 近傍 × 8 点 × 200 試行）．急ぐときは N_RUNS を減らす．
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from caevac import config as C
from caevac import geometry as G
from caevac.model import Simulation

# ---- 調べるパラメータ（自由に変えてよい） ----
K_S_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
NEIGHBORHOODS = ["von_neumann", "moore"]
D_START = 60         # 出発点から出口までの距離 [cell]
BACK = 40            # 出発点の後ろの余裕 [cell]
HEIGHT = 121         # 部屋の高さ [cell]（上下の壁に届かないよう十分広く）
N_RUNS = 200         # 各点での試行回数
SEED0 = 0            # 試行 i の乱数シード = SEED0 + i

HERE = Path(__file__).resolve().parent   # このスクリプトのあるフォルダ（scripts/）


def theory_v(k_s, neighborhood: str):
    """1 人が SFF だけで歩くときの平均の速さ [cell/step]．"""
    k_s = np.asarray(k_s, dtype=float)
    extra = 3.0 if neighborhood == "von_neumann" else 1.0
    return 2 * np.sinh(k_s) / (2 * np.cosh(k_s) + extra)


def make_room() -> tuple[G.Geometry, tuple[int, int]]:
    """右の壁の全面が出口の部屋と，出発点 (y, x) を返す．"""
    width = BACK + D_START
    geom = G.rectangular_room(width, HEIGHT, [
        {"side": "right", "center": (HEIGHT - 1) // 2, "width": HEIGHT}])
    # 出口は x = width + 1 の列．そこから D_START だけ左のセルから出発する
    start = (1 + (HEIGHT - 1) // 2, width + 1 - D_START)
    return geom, start


def measure(k_s: float, neighborhood: str) -> dict:
    geom, start = make_room()
    T = []
    for i in range(N_RUNS):
        cfg = C.from_dict({"seed": SEED0 + i,
                           "model": {"neighborhood": neighborhood, "k_S": k_s,
                                     "k_D": 0.0, "mu": 0.0,
                                     # k_D = 0 なので足跡は歩き方に影響しない．計算を速くするため，
                                     # 足跡を 1 ステップで消し（delta = 1），拡散もさせない（alpha = 0）
                                     "alpha": 0.0, "delta": 1.0}})
        sim = Simulation(geom, cfg, positions=[start])
        res = sim.run(100_000)
        if not res.completed:
            raise RuntimeError(f"k_S = {k_s} で出口に着きませんでした")
        T.append(res.evacuation_steps)
    T = np.array(T, dtype=float)
    mean_T = T.mean()
    sem_T = T.std(ddof=1) / np.sqrt(len(T))
    v = D_START / mean_T
    return {"neighborhood": neighborhood, "k_S": k_s, "n_runs": len(T),
            "mean_T": mean_T, "sem_T": sem_T,
            "v_sim": v, "v_sem": v * sem_T / mean_T,     # 誤差の伝播（v = d/T）
            "v_theory": float(theory_v(k_s, neighborhood))}


def save_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"von_neumann": "#2a6fdb", "moore": "#d95f02"}
    names = {"von_neumann": "von Neumann", "moore": "Moore"}
    ink = "0.15"
    kk = np.linspace(0, max(K_S_VALUES) * 1.05, 200)

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for nb in NEIGHBORHOODS:
        rs = [r for r in rows if r["neighborhood"] == nb]
        ax.plot(kk, theory_v(kk, nb), ls=":", lw=2, color=colors[nb], alpha=0.8,
                label=f"{names[nb]} theory")
        ax.errorbar([r["k_S"] for r in rs], [r["v_sim"] for r in rs],
                    yerr=[r["v_sem"] for r in rs], fmt="o", ms=7, color=colors[nb],
                    mec="white", mew=1, capsize=0, label=f"{names[nb]} simulation")
    ax.set_xlim(0, max(K_S_VALUES) * 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"static field sensitivity $k_S$", color=ink)
    ax.set_ylabel(r"mean speed $v$ [cell/step]", color=ink)
    ax.set_title(rf"Single pedestrian, $k_D$ = 0, distance {D_START}, {N_RUNS} runs", color=ink)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "sff_speed_vs_kS.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="SFF だけで歩く 1 人の速さを測り，理論値と比べる")
    p.add_argument("--out", default=str(HERE),
                   help="結果（CSV と図）の保存先（既定はこのスクリプトのあるフォルダ）")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for nb in NEIGHBORHOODS:
        print(f"近傍: {nb}")
        for k_s in K_S_VALUES:
            r = measure(k_s, nb)
            rows.append(r)
            print(f"  k_S = {k_s:<5}  v 数値 {r['v_sim']:.4f} ± {r['v_sem']:.4f}"
                  f"  理論 {r['v_theory']:.4f}")

    save_csv(rows, out / "sff_speed_vs_kS.csv")
    plot(rows, out)
    print(f"保存先: {out}/（sff_speed_vs_kS.png と CSV）")


if __name__ == "__main__":
    main()
