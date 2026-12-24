"""KS2002 の再現スキャンの結果を集め，報告書（docs/ks2002_reproduction.pdf）の表 1 と図 1〜3 を作る．

使い方（caevac のフォルダで）:
    .venv/bin/python validation/ks2002/make_tables.py results/ks2002_repro results/ks2002_repro/tables

第 1 引数は configs/ks2002_repro/ のスキャンの結果を置いたフォルダ（scan の --out に渡したもの）．
同じ名前のスキャンが複数あるときは，いちばん新しいものを使う．第 2 引数に表（CSV）と図を保存する．

規則の組（自分の足跡，出口の足跡，足跡の消え方，上限，減衰）ごとに次を求める．
    図5(b) のずれ : 図 5(b) の 27 点（k_S 3 通り x k_D 9 通り）で |T/T_論文 - 1| の平均 [%]
    図7(a) のずれ : 図 7(a) の alpha = 0, 0.1 の 18 点で同じもの [%]
    alpha の効果  : k_D >= 4 での T(alpha=0.3) - T(alpha=0) の平均 [step]
    最小          : k_S = 0.4，alpha = 0.3 で min(T(k_D=0.5), T(k_D=1)) - T(k_D=0) [step]（負なら最小がある）
alpha = 0.3 の値は，図 5(b) の k_S = 0.4 と同じ条件なので，そこから取る．
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
KD = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
RULES = ["model.self_trace", "model.exit_trace", "model.boson_boundary",
         "model.max_bosons", "model.boson_decay"]

# 報告書の表 1 の行（自分の足跡，出口の足跡，足跡の消え方，上限，減衰）
TABLE1 = [
    ("none", False, "stay", None, "binomial"),
    ("burstedde", False, "stay", None, "binomial"),
    ("exact", False, "stay", None, "binomial"),
    ("exact", True, "stay", None, "binomial"),
    ("exact", True, "absorb_walls", None, "binomial"),
    ("exact", True, "absorb_exit", None, "binomial"),
    ("exact", True, "absorb", None, "binomial"),
    ("exact", True, "absorb", None, "kirchner_loop"),
    ("last", True, "absorb", None, "kirchner_loop"),
]
# 手順 E（上限の影響，参考）
TABLE_CAP = [("exact", True, "absorb", c, "binomial") for c in (None, 5, 3, 2, 1)]


# ---------------------------------------------------------------- 読み込み
def paper_values() -> dict:
    """論文の値 {(図, パネル, k_D): T}．パネルは 5b: k_S，7a: alpha，7b: delta．"""
    out = {}
    with open(HERE / "ks2002_paper_values.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fig = r["figure"]
            if fig not in ("5b", "7a", "7b"):
                continue
            panel = {"5b": "k_S", "7a": "alpha", "7b": "delta"}[fig]
            out[(fig, float(r[panel]), float(r["k_D"]))] = float(r["T"])
    return out


def _value(v):
    """CSV や YAML の値を比べられる形にそろえる．"""
    if v in (None, "", "None", "null"):
        return None
    if isinstance(v, bool) or v in ("True", "False"):
        return v if isinstance(v, bool) else v == "True"
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in str(v) else f
    except (TypeError, ValueError):
        return v


def latest_scans(root: Path) -> list[Path]:
    """名前ごとにいちばん新しいスキャンのフォルダ（名前_日時）を返す．"""
    by_name = {}
    for d in sorted(root.iterdir()):
        if (d / "aggregate.csv").exists() and (d / "scan.yaml").exists():
            by_name[d.name.rsplit("_", 1)[0]] = d     # sorted なので後のものが新しい
    return list(by_name.values())


def load(root: Path) -> dict:
    """{規則の組: {(図, パネル, k_D): (平均, 標準誤差, 未完了の数)}}"""
    data = defaultdict(dict)
    for d in latest_scans(root):
        with open(d / "scan.yaml", encoding="utf-8") as f:
            sy = yaml.safe_load(f)
        base_model = sy["base_config"]["model"]
        params = sy["scan"]["parameters"]
        fig = "5b" if "model.k_S" in params else "7b" if "model.delta" in params else "7a"
        with open(d / "aggregate.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                # 振っていない値は scan.yaml の base_config（overrides を当てた後）から取る
                m = {f"model.{k}": v for k, v in base_model.items()}
                m.update({k: _value(v) for k, v in r.items() if k.startswith("model.")})
                rule = (m.get("model.self_trace", "none"), bool(m.get("model.exit_trace", False)),
                        m.get("model.boson_boundary", "stay"), _value(m.get("model.max_bosons")),
                        m.get("model.boson_decay", "binomial"))
                kd = float(m["model.k_D"])
                val = (float(r["evacuation_steps_mean"]), float(r["evacuation_steps_sem"] or 0),
                       int(r["n_runs"]) - int(r["n_completed"]))
                if fig == "5b":
                    data[rule][("5b", float(m["model.k_S"]), kd)] = val
                    if float(m["model.k_S"]) == 0.4:       # 図 7(a) の alpha = 0.3 と同じ条件
                        data[rule][("7a", 0.3, kd)] = val
                elif fig == "7a":
                    data[rule][("7a", float(m["model.alpha"]), kd)] = val
                else:
                    data[rule][("7b", float(m["model.delta"]), kd)] = val
    return data


# ---------------------------------------------------------------- 指標
def scores(pts: dict, paper: dict) -> dict:
    def err(fig, panels):
        rel = [pts[(fig, p, k)][0] / paper[(fig, p, k)] - 1
               for p in panels for k in KD if (fig, p, k) in pts]
        return (float(np.mean(np.abs(rel))) * 100, len(rel)) if rel else (np.nan, 0)

    e5, n5 = err("5b", (0.4, 1.0, 10.0))
    e7, n7 = err("7a", (0.0, 0.1))
    da = [pts[("7a", 0.3, k)][0] - pts[("7a", 0.0, k)][0]
          for k in KD if k >= 4 and ("7a", 0.3, k) in pts and ("7a", 0.0, k) in pts]
    dip = np.nan
    if all(("5b", 0.4, k) in pts for k in (0.0, 0.5, 1.0)):
        dip = min(pts[("5b", 0.4, 0.5)][0], pts[("5b", 0.4, 1.0)][0]) - pts[("5b", 0.4, 0.0)][0]
    return {"err_5b_pct": e5, "n_5b": n5, "err_7a_pct": e7, "n_7a": n7,
            "alpha_effect": float(np.mean(da)) if len(da) else np.nan, "dip": dip,
            "incomplete": sum(v[2] for v in pts.values())}


def label(rule) -> str:
    st, et, bb, cap, dec = rule
    return (f"{st:9s} exit_trace={str(et):5s} {bb:12s} "
            f"max_bosons={'null' if cap is None else cap:<4} {dec}")


def write_table(rows, data, paper, path: Path, title: str) -> None:
    out = []
    print(f"\n{title}")
    print(f"{'規則の組':70s}{'図5(b)':>8s}{'図7(a)':>8s}{'alphaの効果':>12s}{'最小':>7s}{'未完了':>6s}")
    print(f"{'論文':70s}{'-':>8s}{'-':>8s}{'+1085':>12s}{'-75':>7s}")
    for rule in rows:
        if rule not in data:
            print(f"{label(rule):70s}  （結果がない．スキャンを実行したか確認すること）")
            continue
        s = scores(data[rule], paper)
        print(f"{label(rule):70s}{s['err_5b_pct']:7.1f}%{s['err_7a_pct']:7.1f}%"
              f"{s['alpha_effect']:+12.0f}{s['dip']:+7.0f}{s['incomplete']:6d}")
        out.append(dict(zip(["self_trace", "exit_trace", "boson_boundary", "max_bosons", "boson_decay"], rule), **s))
    if out:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)


def fig7b_summary(data, paper) -> None:
    """図 7(b)：k_D >= 4 での T/T_論文 - 1 の平均（報告書の「δ=0.3 で約 4%，δ=0.4 で約 7%」）．"""
    print("\n図 7(b)（alpha = 0）：k_D >= 4 での論文との差の平均 [%]")
    for rule in [("exact", True, "absorb", None, "binomial"), ("exact", True, "absorb", None, "kirchner_loop"),
                 ("last", True, "absorb", None, "kirchner_loop")]:
        pts = data.get(rule, {})
        cells = []
        for de in (0.2, 0.3, 0.4):
            rel = [pts[("7b", de, k)][0] / paper[("7b", de, k)] - 1
                   for k in KD if k >= 4 and ("7b", de, k) in pts and ("7b", de, k) in paper]
            cells.append(f"delta={de}: {np.mean(rel) * 100:+5.1f}" if rel else f"delta={de}:   -  ")
        print(f"  {rule[0]:6s} {rule[4]:14s} " + "   ".join(cells))


# ---------------------------------------------------------------- 図
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ALPHA_COL = {0.0: "#9cc3f0", 0.1: "#4d8fdc", 0.3: "#16457e"}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def figures(data, paper, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def xy(rule, fig, p):
        pts = data.get(rule, {})
        ks = [k for k in KD if (fig, p, k) in pts]
        return ks, [pts[(fig, p, k)][0] for k in ks], [pts[(fig, p, k)][1] for k in ks]

    V = [(("exact", True, "stay", None, "binomial"), "exact, exit trace, stay", "#257de0"),
         (("exact", True, "absorb", None, "binomial"), "exact, exit trace, absorb", "#00b894"),
         (("exact", True, "absorb", None, "kirchner_loop"), "exact, exit trace, absorb, loop decay", "#f47230")]

    # 図 1：図 5(b)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, ks in zip(axes, [0.4, 1.0, 10.0]):
        ax.plot(KD, [paper[("5b", ks, k)] for k in KD], ls="--", color=INK2, lw=2, marker="s", ms=5,
                label="KS2002 (values from arXiv EPS)")
        for rule, lab, c in V:
            x, y, e = xy(rule, "5b", ks)
            ax.errorbar(x, y, yerr=e, color=c, lw=2, marker="o", ms=4.5, capsize=2, label=lab)
        ax.set_title(f"$k_S$ = {ks}", color=INK, fontsize=11)
        ax.set_xlabel("$k_D$", color=INK)
        _style(ax)
    axes[0].set_ylabel("evacuation time $T$ [steps]", color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(r"KS2002 Fig. 5(b) vs caevac with Kirchner (2002) rules: $\alpha=\delta=0.3$, "
                 r"euclidean $S$, 50 seeds", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig5b.png", dpi=150)
    plt.close(fig)

    # 図 2：図 7(a)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), sharey=True)
    for a in (0.0, 0.1, 0.3):
        axes[0].plot(KD, [paper[("7a", a, k)] for k in KD], color=ALPHA_COL[a], lw=2, ls="--",
                     marker="s", ms=4, label=fr"$\alpha$={a}")
    axes[0].set_title("KS2002 Fig. 7(a)\n(values from arXiv EPS)", color=INK, fontsize=10)
    for ax, (rule, lab, _) in zip(axes[1:], V):
        for a in (0.0, 0.1, 0.3):
            x, y, e = xy(rule, "7a", a)
            ax.errorbar(x, y, yerr=e, color=ALPHA_COL[a], lw=2, marker="o", ms=4, capsize=2,
                        label=fr"$\alpha$={a}")
        ax.set_title("caevac:\n" + lab, color=INK, fontsize=10)
    for ax in axes:
        _style(ax)
        ax.set_xlabel("$k_D$", color=INK)
    axes[0].set_ylabel("evacuation time $T$ [steps]", color=INK)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(r"KS2002 Fig. 7(a) vs caevac with Kirchner (2002) rules: $k_S=0.4$, $\delta=0.3$, 50 seeds",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig7a.png", dpi=150)
    plt.close(fig)

    # 図 3：図 7(b)
    V7 = [(("exact", True, "absorb", None, "binomial"), "exact, binomial decay", "#00b894"),
          (("exact", True, "absorb", None, "kirchner_loop"), "exact, loop decay", "#f47230"),
          (("last", True, "absorb", None, "kirchner_loop"), "last, loop decay", "#257de0")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, de in zip(axes, (0.2, 0.3, 0.4)):
        ax.plot(KD, [paper[("7b", de, k)] for k in KD], ls="--", color=INK2, lw=2, marker="s", ms=5,
                label="KS2002 (values from arXiv EPS)")
        for rule, lab, c in V7:
            x, y, e = xy(rule, "7b", de)
            ax.errorbar(x, y, yerr=e, color=c, lw=2, marker="o", ms=4.5, capsize=2, label=lab)
        ax.set_title(fr"$\delta$ = {de}", color=INK, fontsize=11)
        ax.set_xlabel("$k_D$", color=INK)
        _style(ax)
    axes[0].set_ylabel("evacuation time $T$ [steps]", color=INK)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(r"KS2002 Fig. 7(b) vs caevac: $\alpha=0$ (no diffusion), $k_S=0.4$, exit trace, 50 seeds",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig7b_alpha0.png", dpi=130)
    plt.close(fig)


def main(root: str, out: str) -> None:
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paper = paper_values()
    data = load(root)
    write_table(TABLE1, data, paper, out / "table1.csv", "表 1：規則の組と論文とのずれ")
    write_table(TABLE_CAP, data, paper, out / "table_max_bosons.csv", "手順 E：1 セルの上限（参考）")
    fig7b_summary(data, paper)
    figures(data, paper, out)
    print(f"\n表と図を保存しました: {out}/（table1.csv, table_max_bosons.csv, fig5b.png, fig7a.png, fig7b_alpha0.png）")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
