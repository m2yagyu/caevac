"""保存された計算結果の読み込み．"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .units import DEFAULT, Units

_DEFAULT_CODES = {"wall": 0, "floor": 1, "exit": 2}


@dataclass
class Run:
    """1 回の計算結果．"""
    path: Path
    config: dict
    summary: dict
    meta: dict
    arrays: dict
    units: Units = field(default_factory=lambda: DEFAULT)  # 実時間・実寸法への換算係数

    @property
    def grid(self) -> np.ndarray:
        return self.arrays["grid"]

    @property
    def codes(self) -> dict:
        return self.meta.get("cell_codes", _DEFAULT_CODES)

    @property
    def wall(self) -> np.ndarray:
        return self.grid == self.codes["wall"]

    @property
    def exit(self) -> np.ndarray:
        return self.grid == self.codes["exit"]

    @property
    def time(self) -> np.ndarray:
        """各ステップ（n_remaining の各要素）の時刻 [s]．"""
        return self.units.time(np.arange(len(self.arrays["n_remaining"])))

    @property
    def has_trajectory(self) -> bool:
        return "traj_step" in self.arrays

    def positions_at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """step 終了時点の (id, y, x)．軌跡が保存されている場合のみ．"""
        m = self.arrays["traj_step"] == step
        return self.arrays["traj_id"][m], self.arrays["traj_y"][m], self.arrays["traj_x"][m]


def load_run(run_dir: str | Path, units: Units | None = None) -> Run:
    """1 回の計算結果を読む．units を省略すると既定の換算係数（0.3 s/step, 0.4 m/cell）を使う．"""
    run_dir = Path(run_dir)
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    meta_p = run_dir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    with np.load(run_dir / "result.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return Run(run_dir, cfg, summary, meta, arrays, units or DEFAULT)


def _num(v):
    if v in ("", "None", None):
        return np.nan
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def load_csv(path: str | Path) -> list[dict]:
    """runs.csv / aggregate.csv を，数値は float に変換して読む．"""
    with open(path, encoding="utf-8") as f:
        return [{k: _num(v) for k, v in r.items()} for r in csv.DictReader(f)]


def load_scan(scan_dir: str | Path) -> tuple[list[dict], list[dict], dict]:
    """(runs, aggregate, scan設定) を返す．"""
    scan_dir = Path(scan_dir)
    with open(scan_dir / "scan.yaml", encoding="utf-8") as f:
        sc = yaml.safe_load(f)
    return load_csv(scan_dir / "runs.csv"), load_csv(scan_dir / "aggregate.csv"), sc
