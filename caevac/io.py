"""1 回の計算の実行と保存．

出力ディレクトリ <output.dir>/<name>_<日時>/ に
    config.yaml   : 実際に使った設定（既定値を含む完全な形）
    geometry.txt  : 使用したマップ
    result.npz    : 時系列・各歩行者の避難時刻・（あれば）軌跡
    summary.json  : 主要な指標
    meta.json     : 実行日時，バージョン，Python/NumPy のバージョン
を保存する．config.yaml と seed があれば同じ結果を再現できる．
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
from pathlib import Path

import numpy as np
import yaml

from . import __version__, geometry
from .geometry import EXIT, FLOOR, WALL
from .model import Result, Simulation


def summarize(res: Result, cfg: dict) -> dict:
    done = res.evac_step[res.evac_step >= 0]
    s = {
        "n_initial": res.n_initial,
        "n_evacuated": int(len(done)),
        "completed": bool(res.completed),
        "n_steps": res.n_steps,
        "evacuation_steps": res.evacuation_steps,
        "mean_evac_step": float(done.mean()) if len(done) else None,
    }
    # 定常的な流出率: 避難者の 10%〜90% が出る間の平均流出 [人/ステップ]
    if len(done) >= 10:
        t10, t90 = np.quantile(np.sort(done), [0.1, 0.9])
        n_between = int(((done > t10) & (done <= t90)).sum())
        s["flow_10_90_per_step"] = n_between / max(t90 - t10, 1)
    return s


def run_config(cfg: dict, base_dir: Path | None = None) -> tuple[Simulation, Result]:
    geom = geometry.build(cfg["geometry"], base_dir)
    sim = Simulation(geom, cfg)
    res = sim.run()
    return sim, res


def save(sim: Simulation, res: Result, cfg: dict, out_root: Path | None = None,
         tag: str | None = None) -> Path:
    out_root = Path(out_root if out_root is not None else cfg["output"]["dir"])
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = out_root / (tag or f"{cfg['name']}_{stamp}")
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    (out / "geometry.txt").write_text(sim.geom.to_text() + "\n", encoding="utf-8")

    arrays = {
        "grid": sim.geom.grid,
        "static_field": sim.S,
        "n_remaining": res.n_remaining,
        "evac_step": res.evac_step,
        "initial_positions": res.initial_positions,
    }
    if res.trajectory is not None:
        arrays.update({f"traj_{k}": v for k, v in res.trajectory.items()})
    if res.dynamic_fields is not None:
        arrays["dynamic_fields"] = res.dynamic_fields
    np.savez_compressed(out / "result.npz", **arrays)

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summarize(res, cfg), f, indent=2, ensure_ascii=False)
    meta = {
        "caevac_version": __version__,
        "datetime": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        # result.npz の grid の値の意味（解析側はこれを読んで判定する）
        "cell_codes": {"wall": WALL, "floor": FLOOR, "exit": EXIT},
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out

