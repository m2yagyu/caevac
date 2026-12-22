"""ステップ・セル単位から実時間・実寸法への換算．

計算本体（caevac）はステップ数とセル数だけを扱う．秒やメートルに直すのは解析側の仕事で，
換算係数はここで一元管理する:

    時間 [s]     = ステップ数 × sec_per_step
    長さ [m]     = セル数     × m_per_cell
    率   [1/s]   = 率 [1/step] / sec_per_step

既定値はセル 0.4 m，1 ステップ 0.3 s（自由歩行速度 0.4/0.3 ≈ 1.33 m/s に相当）．
変えたい場合は Units(sec_per_step=..., m_per_cell=...) を作って各関数に渡すか，
コマンドラインで --sec-per-step, --m-per-cell を指定する．
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Units:
    sec_per_step: float = 0.3   # 1 ステップあたりの実時間 [s/step]
    m_per_cell: float = 0.4     # セルの一辺 [m/cell]

    def __post_init__(self):
        if self.sec_per_step <= 0 or self.m_per_cell <= 0:
            raise ValueError("sec_per_step と m_per_cell は正の値にしてください")

    def time(self, steps):
        """ステップ数 → 秒．"""
        return np.asarray(steps, dtype=float) * self.sec_per_step

    def length(self, cells):
        """セル数 → メートル．"""
        return np.asarray(cells, dtype=float) * self.m_per_cell

    def rate(self, per_step):
        """[1/step] → [1/s]（流出率など）．"""
        return np.asarray(per_step, dtype=float) / self.sec_per_step

    @property
    def free_speed(self) -> float:
        """1 ステップ 1 セル進むときの速さ [m/s]．"""
        return self.m_per_cell / self.sec_per_step


DEFAULT = Units()

# スキャン・要約の指標のうち，秒単位に直せるもの: 指標名 -> (換算の種類, 表示名)
CONVERTIBLE = {
    "evacuation_steps": ("time", "evacuation time [s]"),
    "mean_evac_step": ("time", "mean evacuation time [s]"),
    "flow_10_90_per_step": ("rate", "outflow (10-90%) [persons/s]"),
}


def convert_metric(name: str, values, units: Units):
    """指標 name の値を実単位に直す．(値, 軸ラベル) を返す．換算できない指標はそのまま．"""
    if name not in CONVERTIBLE:
        return np.asarray(values, dtype=float), name
    kind, label = CONVERTIBLE[name]
    f = units.time if kind == "time" else units.rate
    return f(values), label
