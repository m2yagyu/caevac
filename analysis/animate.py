"""軌跡からアニメーションを作る．"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import EllipseCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .load import load_run  # noqa: E402
from .units import Units  # noqa: E402

_WALL_C = np.array([0.25, 0.25, 0.25])
_FLOOR_C = np.array([1.0, 1.0, 1.0])
_EXIT_C = np.array([0.30, 0.75, 0.35])
_PED_C = np.array([0.15, 0.35, 0.80])


# 足跡（動的FF）の表示色: 0 で透明 → 淡い黄 → 橙 → 赤みの橙（多いほど濃く）
_GLOW = LinearSegmentedColormap.from_list(
    "footprint_glow", [(0.0, (1.0, 0.85, 0.3, 0.0)),
                       (0.15, (1.0, 0.8, 0.3, 0.55)),
                       (0.5, (1.0, 0.55, 0.1, 0.8)),
                       (1.0, (0.9, 0.25, 0.0, 0.95))])


def ffmpeg_available() -> bool:
    """mp4 を書き出せるか．システムの ffmpeg が無ければ imageio-ffmpeg 同梱の ffmpeg を使う．"""
    if animation.writers.is_available("ffmpeg"):
        return True
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return False
    return animation.writers.is_available("ffmpeg")


PED_DIAMETER = 0.8  # 歩行者の丸の直径 [セル]


def animate(run_dir: str | Path, out: str | Path | None = None, fps: int = 10,
            every: int = 1, show_dynamic: bool = False, scale: int = 1,
            units: Units | None = None, show_grid: bool = False) -> Path:
    """軌跡（record_trajectory: true で保存）からアニメーションを作る．

    out の拡張子が .mp4 なら ffmpeg，.gif なら Pillow で書き出す．
    out を省略すると，ffmpeg があれば animation.mp4，無ければ animation.gif を作る．
    show_dynamic=True なら動的FF（record_dynamic_field: true が必要）を背景に重ねる．
    show_grid=True ならセルの境界に薄いグリッド線を引く．
    歩行者は直径 PED_DIAMETER セルの丸で描く（大きさはセル単位で決めるので，図の大きさや
    解像度によらずセルとの比が一定になる）．
    """
    run_dir = Path(run_dir)
    run = load_run(run_dir, units)
    a = run.arrays
    if not run.has_trajectory:
        raise ValueError("軌跡がありません．simulation.record_trajectory: true で計算してください")
    if out is None:
        # 既定: ffmpeg があれば mp4，無ければ gif
        out = run_dir / ("animation.mp4" if ffmpeg_available() else "animation.gif")
    out = Path(out)
    if out.suffix not in (".gif", ".mp4"):
        raise ValueError(f"出力形式は .mp4 か .gif にしてください: {out}")
    if out.suffix == ".mp4" and not ffmpeg_available():
        raise RuntimeError(
            "mp4 の作成には ffmpeg が必要ですが見つかりません．"
            "pip install -e . をやり直して imageio-ffmpeg を入れるか，-o で .gif を指定してください")
    grid = run.grid
    wall = run.wall
    steps = np.arange(0, a["traj_step"].max() + 1, every)
    Dall = a.get("dynamic_fields") if show_dynamic else None
    if show_dynamic and Dall is None:
        raise ValueError("動的FFがありません．simulation.record_dynamic_field: true で計算してください")
    if Dall is not None:
        pos = Dall[Dall > 0]
        # 外れ値に引っ張られないよう 99 パーセンタイルで規格化（それ以上は最も明るい色）
        Dmax = float(np.percentile(pos, 99)) if len(pos) else 1.0
    order = np.argsort(a["traj_step"], kind="stable")
    st, ys, xs = a["traj_step"][order], a["traj_y"][order], a["traj_x"][order]
    bounds = np.searchsorted(st, np.arange(st.max() + 2))

    ny, nx = grid.shape
    w = 6.0 * scale
    fig, ax = plt.subplots(figsize=(w, w * ny / nx + 0.6))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=1 - 0.5 / (w * ny / nx + 0.6))
    ax.set_xticks([])
    ax.set_yticks([])
    title = ax.set_title("")

    # 重ね順: 床 → 足跡（滑らかに補間） → 壁・出口 → 歩行者
    floor = np.empty(grid.shape + (3,))
    floor[:] = _FLOOR_C
    ax.imshow(floor, origin="upper", interpolation="nearest")
    glow = None
    if Dall is not None:
        glow = ax.imshow(np.zeros(grid.shape), cmap=_GLOW, vmin=0, vmax=Dmax, origin="upper",
                         interpolation="bicubic", interpolation_stage="data")
    walls = np.zeros(grid.shape + (4,))
    walls[wall, :3] = _WALL_C
    walls[run.exit, :3] = _EXIT_C
    walls[wall | run.exit, 3] = 1.0
    if show_grid:
        kw = dict(color="0.6", lw=0.4, alpha=0.5, zorder=1.5)
        ax.vlines(np.arange(nx + 1) - 0.5, -0.5, ny - 0.5, **kw)
        ax.hlines(np.arange(ny + 1) - 0.5, -0.5, nx - 0.5, **kw)
    ax.imshow(walls, origin="upper", interpolation="nearest", zorder=2)
    # 歩行者: 直径をデータ座標（セル単位）で指定する丸
    peds = EllipseCollection(PED_DIAMETER, PED_DIAMETER, 0, units="xy",
                             offsets=np.zeros((0, 2)), offset_transform=ax.transData,
                             facecolors=[_PED_C], edgecolors="white", linewidths=0.6, zorder=3)
    ax.add_collection(peds)
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(ny - 0.5, -0.5)

    def frame(t):
        if glow is not None:
            glow.set_data(Dall[t].astype(float))
        s0, s1 = bounds[t], bounds[t + 1]
        n = s1 - s0
        peds.set_offsets(np.c_[xs[s0:s1], ys[s0:s1]])
        peds.set_widths(np.full(n, PED_DIAMETER))
        peds.set_heights(np.full(n, PED_DIAMETER))
        peds.set_angles(np.zeros(n))
        title.set_text(f"t = {float(run.units.time(t)):.1f} s (step {t}), remaining {s1 - s0}")
        return peds, title

    anim = animation.FuncAnimation(fig, frame, frames=steps, blit=False)
    if out.suffix == ".gif":
        anim.save(out, writer=animation.PillowWriter(fps=fps))
    else:
        anim.save(out, writer=animation.FFMpegWriter(fps=fps), dpi=120)
    plt.close(fig)
    return out


