"""フロアフィールド（静的・動的）．

静的フロアフィールド S:
    各歩行可能セルから最寄り出口までの距離（セル単位）．障害物を回り込む距離を
    Dijkstra 法で求める．metric で隣接の取り方を選ぶ．
      - "manhattan" : 上下左右のみ（各 1）
      - "moore"     : 8 近傍（上下左右 1，斜め √2）．空の部屋ではユークリッド距離に近い
    壁セルは np.inf．出口セルは 0．

動的フロアフィールド D（Kirchner & Schadschneider 型のボソン模型）:
    整数場．歩行者が移動するとき元のセルにボソンを 1 個置く．各ステップで
      1. 減衰: 各ボソンは確率 delta で消える
      2. 拡散: 残ったボソンは確率 alpha で上下左右のいずれか（等確率）へ移る．
               移動先が壁ならその場に留まる
    この順で更新する．
"""
from __future__ import annotations

import heapq

import numpy as np

from .geometry import Geometry

_VN = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def static_field(geom: Geometry, metric: str = "moore",
                 exit_mask: np.ndarray | None = None) -> np.ndarray:
    """最寄り出口までの距離場．exit_mask を与えるとその出口だけを目標にする．"""
    if metric == "manhattan":
        steps = [(dy, dx, 1.0) for dy, dx in _VN]
    elif metric == "moore":
        steps = [(dy, dx, 1.0) for dy, dx in _VN] + \
                [(dy, dx, float(np.sqrt(2.0))) for dy, dx in _DIAG]
    else:
        raise ValueError(f"metric が不正です: {metric}")

    walk = geom.walkable
    targets = geom.is_exit if exit_mask is None else (exit_mask & geom.is_exit)
    if not targets.any():
        raise ValueError("目標となる出口セルがありません")
    ny, nx = walk.shape
    dist = np.full((ny, nx), np.inf)
    heap = []
    for y, x in zip(*np.nonzero(targets)):
        dist[y, x] = 0.0
        heap.append((0.0, int(y), int(x)))
    heapq.heapify(heap)
    while heap:
        d, y, x = heapq.heappop(heap)
        if d > dist[y, x]:
            continue
        for dy, dx, w in steps:
            yy, xx = y + dy, x + dx
            if not (0 <= yy < ny and 0 <= xx < nx) or not walk[yy, xx]:
                continue
            # 斜め移動は角をすり抜けないよう，両脇が歩行可能なときだけ許す
            if dy != 0 and dx != 0 and not (walk[y + dy, x] and walk[y, x + dx]):
                continue
            nd = d + w
            if nd < dist[yy, xx]:
                dist[yy, xx] = nd
                heapq.heappush(heap, (nd, yy, xx))
    return dist


class DynamicField:
    """ボソン模型の動的フロアフィールド．"""

    def __init__(self, walkable: np.ndarray, alpha: float, delta: float):
        if not (0.0 <= alpha <= 1.0 and 0.0 <= delta <= 1.0):
            raise ValueError("alpha, delta は [0, 1] の範囲で指定してください")
        self.walkable = walkable
        self.alpha = alpha
        self.delta = delta
        self.D = np.zeros(walkable.shape, dtype=np.int64)

    def deposit(self, ys: np.ndarray, xs: np.ndarray) -> None:
        """移動した歩行者の元のセルにボソンを置く．"""
        np.add.at(self.D, (ys, xs), 1)

    def update(self, rng: np.random.Generator) -> None:
        D = self.D
        if self.delta > 0:
            D = rng.binomial(D, 1.0 - self.delta)
        if self.alpha > 0 and D.any():
            movers = rng.binomial(D, self.alpha)
            D = D - movers
            # 移動するボソンを 4 方向へ多項分布で振り分ける（逐次二項分布）
            remaining = movers
            for k, (dy, dx) in enumerate(_VN):
                if k < 3:
                    part = rng.binomial(remaining, 1.0 / (4 - k))
                    remaining = remaining - part
                else:
                    part = remaining
                D = D + self._shift_or_stay(part, dy, dx)
        self.D = D

    def _shift_or_stay(self, part: np.ndarray, dy: int, dx: int) -> np.ndarray:
        """part を (dy, dx) 方向にずらす．行き先が壁・領域外ならその場に残す．"""
        ny, nx = part.shape
        out = np.zeros_like(part)
        # 行き先の歩行可能性（領域外は False）
        dest_ok = np.zeros_like(self.walkable)
        ys = slice(max(0, -dy), ny - max(0, dy))
        xs = slice(max(0, -dx), nx - max(0, dx))
        yd = slice(max(0, dy), ny - max(0, -dy))
        xd = slice(max(0, dx), nx - max(0, -dx))
        dest_ok[ys, xs] = self.walkable[yd, xd]
        moving = np.where(dest_ok, part, 0)
        out[yd, xd] += moving[ys, xs]
        out += part - moving
        return out
