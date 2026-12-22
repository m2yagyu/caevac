"""図: 静的FFのヒートマップ，避難完了曲線，スキャン結果．"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .load import load_csv, load_run  # noqa: E402
from .units import DEFAULT, Units, convert_metric  # noqa: E402


def plot_static_field(run, ax=None):
    ax = ax or plt.gca()
    S, wall = run.arrays["static_field"], run.wall
    Sm = np.ma.masked_where(wall, S)
    im = ax.imshow(Sm, cmap="viridis", origin="upper")
    ax.imshow(np.ma.masked_where(~wall, np.ones_like(S)), cmap="gray_r",
              vmin=0, vmax=1.5, origin="upper")
    ey, ex = np.nonzero(run.exit)
    ax.scatter(ex, ey, marker="s", c="red", s=12, label="exit")
    plt.colorbar(im, ax=ax, label="distance to exit [cells]")
    ax.set_title("static floor field")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def plot_evacuation_curve(n_remaining: np.ndarray, units: Units = DEFAULT, ax=None, label=None):
    ax = ax or plt.gca()
    t = units.time(np.arange(len(n_remaining)))
    ax.plot(t, n_remaining[0] - n_remaining, label=label)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("number of evacuated pedestrians")
    ax.grid(alpha=0.3)
    return ax


def report(run_dir: str | Path, units: Units | None = None) -> Path:
    """静的FFと避難完了曲線を 1 枚の図にして run_dir/overview.png に保存する．"""
    run_dir = Path(run_dir)
    run = load_run(run_dir, units)
    cfg = run.config
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_static_field(run, axes[0])
    plot_evacuation_curve(run.arrays["n_remaining"], run.units, axes[1])
    axes[1].set_title(f"k_S={cfg['model']['k_S']}, k_D={cfg['model']['k_D']}, "
                      f"mu={cfg['model']['mu']}")
    fig.tight_layout()
    out = run_dir / "overview.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_scan(scan_dir: str | Path, x: str, y: str = "evacuation_steps",
              hue: str | None = None, out: str | Path | None = None,
              units: Units | None = DEFAULT) -> Path:
    """aggregate.csv から y（平均±標準誤差）を x に対してプロットする．

    units を与えると（既定），ステップ単位の指標を秒・[人/s] に直して描く．
    units=None ならステップ単位のまま描く．
    """
    scan_dir = Path(scan_dir)
    rows = load_csv(scan_dir / "aggregate.csv")

    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[hue] if hue else "", []).append(r)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    label = y
    for g, rs in groups.items():
        rs = sorted(rs, key=lambda r: float(r[x]))
        xv = [float(r[x]) for r in rs]
        mean = [float(r[f"{y}_mean"]) for r in rs]
        sem = [float(r[f"{y}_sem"]) for r in rs]
        if units is not None:
            mean, label = convert_metric(y, mean, units)
            sem, _ = convert_metric(y, sem, units)  # 換算は比例なので誤差も同じ係数
        ax.errorbar(xv, mean, yerr=sem, marker="o", capsize=3,
                    label=f"{hue}={g}" if hue else None)
    ax.set_xlabel(x)
    ax.set_ylabel(f"{label} (mean ± s.e.)")
    ax.grid(alpha=0.3)
    if hue:
        ax.legend()
    fig.tight_layout()
    out = Path(out) if out else scan_dir / f"{y}_vs_{x.split('.')[-1]}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
