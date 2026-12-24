"""足跡（動的フロアフィールドのボソン）の寿命と広がりを測り，理論値と比べる図を作るスクリプト．

【何をするか】
  歩行者は入れず，動的フロアフィールド D だけを動かす．
  広い部屋の中央に足跡を人工的に N0 個置き，毎ステップの減衰・拡散を繰り返して，
    系列 A: delta を変えて，足跡が平均で何ステップ残るか（寿命 tau）を測る
            → 図 tau_vs_delta.png（縦軸 tau，横軸 delta，点線が理論値 (1-delta)/delta）
    系列 B: alpha を変えて，足跡の広がる速さ <r^2>/t を測る
            → 図 msd_vs_alpha.png（縦軸 <r^2>/t，横軸 alpha，点線が理論値 alpha）
  測った値は CSV にも保存する．保存先は既定でこのスクリプトと同じフォルダ（scripts/）．

【なぜこれで本番の計算の性質がわかるか】
  caevac の既定の規則（boson_decay: binomial，max_bosons: なし，boson_boundary: stay）では，
  足跡はいったん置かれると，その後の振る舞い（消える・広がる）が歩行者と無関係に決まる
  （人のいるセルにも広がり，止まるのは壁だけ）．また足跡どうしも互いに影響しない．
  そのため本番の D は「各歩行者が置いた足跡が，それぞれここで調べたとおりに減衰・拡散したもの」
  の足し合わせになる．ここで使う DynamicField は，本番の Simulation が内部で使うものと同じクラス．
  ※ kirchner_loop や max_bosons を使うと足跡どうしが影響し合うので，この前提は成り立たない．

【足跡の更新規則（caevac/floorfield.py）】
  毎ステップ，足跡 1 個ごとに
    1. 確率 delta で消える（減衰）
    2. 消えなかったものは確率 alpha で上下左右のどれか（等確率）へ 1 セル移る（拡散）
  足跡どうしは独立なので，N0 個を一度に置くのは「1 個の実験を N0 回やる」のと同じ．

【理論値】
  寿命:  tau = (1 - delta) / delta   [step]
         k ステップ後まで残る確率は (1-delta)^k．「残っていれば 1，消えていれば 0」を
         各時点で平均したものがこの確率なので，それを全時点で足すと 1 個あたりの平均の寿命になる．
           tau = (1-delta) + (1-delta)^2 + ... = (1-delta)/delta
         alpha にはよらない．
  広がり: <r^2>(t) = alpha * t   [cell^2]
         1 ステップの変位 Δ は，確率 1-alpha で 0，確率 alpha/4 ずつ上下左右の単位ベクトル．
         <Δ> = 0，<|Δ|^2> = alpha．位置 R_{t+1} = R_t + Δ を 2 乗して平均すると，
         交差項 2<R_t・Δ> は独立性から 0 になり，<|R_{t+1}|^2> = <|R_t|^2> + alpha．
         よって <r^2>/t = alpha（delta にはよらない）．2 次元の慣習 <r^2> = 4 D_eff t では D_eff = alpha/4．
  拡散長: ell = sqrt(alpha * tau)   [cell]（消えるまでに広がる典型的な距離）

【測り方】
  寿命: 各ステップ後に残っている個数 N(t) を，足跡が全部消えるまで記録し，
        tau = (N(1) + N(2) + ...) / N0 とする（各時点の「残っている割合」の和）．
  広がり: 各ステップで，残っている足跡の中央からの距離の 2 乗の平均
        <r^2>(t) = Σ D_ij r_ij^2 / Σ D_ij を求め，t = 1..T_FIT の範囲で
        原点を通る直線 <r^2> = s t を当てはめた傾き s を <r^2>/t とする．

【使い方】
  caevac をインストールした仮想環境で
      python scripts/boson_scale.py              # 図と CSV を scripts/ に保存
      python scripts/boson_scale.py --out 別の場所
  このスクリプトは caevac を import するので，analysis/ ではなく scripts/ に置く
  （analysis/ は caevac を import しない，という分離のルールがあるため）．
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from caevac.floorfield import DynamicField

# ---- 調べるパラメータ（自由に変えてよい） ----
SERIES_A_ALPHA = 0.3                                  # 系列 A: alpha は固定
SERIES_A_DELTAS = [0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005]
SERIES_B_DELTA = 0.05                                 # 系列 B: delta は固定
SERIES_B_ALPHAS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]
T_FIT = 40           # 系列 B で <r^2> の傾きを当てはめる時間範囲 [step]
N0 = 100_000         # 最初に置く足跡の個数（多いほど統計誤差が小さい）
L = 201              # 部屋の一辺 [セル]．足跡が壁に届かないよう十分大きくする
SEED = 0             # 乱数シード

HERE = Path(__file__).resolve().parent   # このスクリプトのあるフォルダ（scripts/）


def make_room() -> tuple[np.ndarray, int]:
    """外周 1 セルだけ壁（False），内側は床（True）の正方形の部屋と，中央の座標を返す．"""
    walk = np.ones((L, L), dtype=bool)
    walk[0, :] = walk[-1, :] = walk[:, 0] = walk[:, -1] = False
    return walk, L // 2


def measure(alpha: float, delta: float, rng: np.random.Generator,
            t_fit: int | None = None) -> dict:
    """中央に N0 個置いて更新を繰り返し，寿命 tau と（t_fit を与えれば）<r^2>/t を測る．"""
    walk, c = make_room()
    df = DynamicField(walk, alpha, delta)   # 本番と同じクラス（既定の規則）
    df.D[c, c] = N0

    yy, xx = np.mgrid[0:L, 0:L]
    r2 = (yy - c) ** 2 + (xx - c) ** 2      # 各セルの中央からの距離の 2 乗

    alive_sum = 0          # N(1) + N(2) + ...
    ts, msds = [], []      # 当てはめに使う (t, <r^2>(t))
    t = 0
    while True:
        df.update(rng)                      # 減衰 → 拡散 を 1 ステップ
        t += 1
        n = int(df.D.sum())                 # 残っている足跡の個数 N(t)
        if n == 0:
            break
        alive_sum += n
        if t_fit is not None and t <= t_fit:
            # 足跡が壁の隣まで届くと <r^2> の式が崩れるので確認する
            if df.D[1, :].any() or df.D[-2, :].any() or df.D[:, 1].any() or df.D[:, -2].any():
                raise RuntimeError("足跡が壁に届きました．L を大きくしてください")
            ts.append(t)
            msds.append(float((df.D * r2).sum() / n))

    out = {"alpha": alpha, "delta": delta, "steps_until_extinct": t,
           "tau_sim": alive_sum / N0, "tau_theory": (1 - delta) / delta}
    if t_fit is not None:
        ts_a, msd_a = np.array(ts), np.array(msds)
        out["msd_slope_sim"] = float((ts_a * msd_a).sum() / (ts_a ** 2).sum())  # 原点を通る最小二乗
        out["msd_slope_theory"] = alpha
    return out


def save_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(rows_a: list[dict], rows_b: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_c, theory_c, ink = "#2a6fdb", "0.35", "0.15"

    # 系列 A: tau vs delta（両対数）
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    d = np.array([r["delta"] for r in rows_a])
    dd = np.geomspace(d.min() * 0.8, d.max() * 1.2, 200)
    ax.plot(dd, (1 - dd) / dd, ls=":", lw=2, color=theory_c, label=r"theory $(1-\delta)/\delta$")
    ax.plot(d, [r["tau_sim"] for r in rows_a], "o", ms=7, color=data_c,
            mec="white", mew=1, label="simulation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"decay probability $\delta$", color=ink)
    ax.set_ylabel(r"lifetime $\tau$ [step]", color=ink)
    ax.set_title(rf"Series A: $\alpha$ = {rows_a[0]['alpha']}, $N_0$ = {N0:,}", color=ink)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "tau_vs_delta.png", dpi=150)
    plt.close(fig)

    # 系列 B: <r^2>/t vs alpha
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    a = np.array([r["alpha"] for r in rows_b])
    aa = np.linspace(0, 1.05, 50)
    ax.plot(aa, aa, ls=":", lw=2, color=theory_c, label=r"theory $\langle r^2\rangle/t=\alpha$")
    ax.plot(a, [r["msd_slope_sim"] for r in rows_b], "o", ms=7, color=data_c,
            mec="white", mew=1, label="simulation")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"diffusion probability $\alpha$", color=ink)
    ax.set_ylabel(r"$\langle r^2\rangle / t$ [cell$^2$/step]", color=ink)
    ax.set_title(rf"Series B: $\delta$ = {rows_b[0]['delta']}, fit over $t \leq$ {T_FIT}", color=ink)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "msd_vs_alpha.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="足跡の寿命と広がりを測り，理論値と比べる")
    p.add_argument("--out", default=str(HERE),
                   help="結果（CSV と図）の保存先（既定はこのスクリプトのあるフォルダ）")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("系列 A: alpha を固定して delta を変える（寿命 tau）")
    rows_a = []
    for delta in SERIES_A_DELTAS:
        r = measure(SERIES_A_ALPHA, delta, rng)
        rows_a.append(r)
        print(f"  delta = {delta:<6}  tau 数値 {r['tau_sim']:8.2f}  理論 {r['tau_theory']:8.2f}")

    print("系列 B: delta を固定して alpha を変える（広がり <r^2>/t と寿命 tau）")
    rows_b = []
    for alpha in SERIES_B_ALPHAS:
        r = measure(alpha, SERIES_B_DELTA, rng, t_fit=T_FIT)
        rows_b.append(r)
        print(f"  alpha = {alpha:<5}  <r^2>/t 数値 {r['msd_slope_sim']:.4f}  理論 {alpha:.4f}"
              f"   tau 数値 {r['tau_sim']:6.2f}（alpha によらず理論 {r['tau_theory']:.2f}）")

    save_csv(rows_a, out / "boson_series_A_tau_vs_delta.csv")
    save_csv(rows_b, out / "boson_series_B_msd_vs_alpha.csv")
    plot(rows_a, rows_b, out)
    print(f"保存先: {out}/（tau_vs_delta.png, msd_vs_alpha.png と CSV）")


if __name__ == "__main__":
    main()
