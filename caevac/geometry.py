"""空間（セル格子）の定義．

セルの種類:
    WALL  = 0 : 壁・障害物（侵入不可）
    FLOOR = 1 : 床（歩行可能）
    EXIT  = 2 : 出口（歩行可能．到達した歩行者はそのステップの終わりに除去）

配列は grid[y, x]（行 = y, 列 = x）で持つ．y は下向きに増える（画像と同じ向き）．

マップの文字表現（テキストファイル）:
    '#' : 壁    '.' : 床    'E' : 出口    'P' : 床＋初期歩行者
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WALL, FLOOR, EXIT = 0, 1, 2

_CHAR2CELL = {"#": WALL, ".": FLOOR, "E": EXIT, "P": FLOOR}


@dataclass
class Geometry:
    grid: np.ndarray                      # (ny, nx) int8
    initial_positions: np.ndarray = field(  # (n, 2) [y, x]．'P' で指定された場合のみ
        default_factory=lambda: np.zeros((0, 2), dtype=np.int64))

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape

    @property
    def walkable(self) -> np.ndarray:
        return self.grid != WALL

    @property
    def is_exit(self) -> np.ndarray:
        return self.grid == EXIT

    def to_text(self) -> str:
        inv = {WALL: "#", FLOOR: ".", EXIT: "E"}
        return "\n".join("".join(inv[int(c)] for c in row) for row in self.grid)


def from_text(text: str) -> Geometry:
    lines = [ln.rstrip("\n") for ln in text.strip("\n").splitlines()]
    lines = [ln for ln in lines if not ln.startswith(";")]  # ';' 行はコメント
    nx = max(len(ln) for ln in lines)
    ny = len(lines)
    grid = np.full((ny, nx), WALL, dtype=np.int8)
    peds = []
    for y, ln in enumerate(lines):
        for x, ch in enumerate(ln):
            if ch not in _CHAR2CELL:
                raise ValueError(f"マップに不明な文字 {ch!r} があります（行 {y}, 列 {x}）")
            grid[y, x] = _CHAR2CELL[ch]
            if ch == "P":
                peds.append((y, x))
    if not (grid == EXIT).any():
        raise ValueError("マップに出口 'E' がありません")
    return Geometry(grid, np.array(peds, dtype=np.int64).reshape(-1, 2))


def from_file(path: str | Path) -> Geometry:
    return from_text(Path(path).read_text(encoding="utf-8"))


def rectangular_room(width: int, height: int, exits: list[dict]) -> Geometry:
    """壁で囲まれた矩形の部屋．width, height は内部（床）のセル数．

    exits: [{"side": "left|right|top|bottom", "center": int, "width": int}, ...]
        center は辺に沿った内部座標（0 始まり）．出口は壁の位置に置く．
    """
    ny, nx = height + 2, width + 2
    grid = np.full((ny, nx), WALL, dtype=np.int8)
    grid[1:-1, 1:-1] = FLOOR
    for ex in exits:
        side, c, w = ex["side"], int(ex["center"]), int(ex.get("width", 1))
        lo = c - (w - 1) // 2
        idx = np.arange(lo, lo + w) + 1  # 壁分のオフセット
        if side in ("left", "right"):
            if idx.min() < 1 or idx.max() > height:
                raise ValueError(f"出口 {ex} が部屋の範囲外です")
            grid[idx, 0 if side == "left" else nx - 1] = EXIT
        elif side in ("top", "bottom"):
            if idx.min() < 1 or idx.max() > width:
                raise ValueError(f"出口 {ex} が部屋の範囲外です")
            grid[0 if side == "top" else ny - 1, idx] = EXIT
        else:
            raise ValueError(f"side が不正です: {side}")
    return Geometry(grid)


def build(cfg: dict, base_dir: Path | None = None) -> Geometry:
    """設定の geometry セクションから Geometry を作る．"""
    if "map_file" in cfg and cfg["map_file"]:
        p = Path(cfg["map_file"])
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        return from_file(p)
    if "room" in cfg:
        r = cfg["room"]
        return rectangular_room(r["width"], r["height"], r["exits"])
    raise ValueError("geometry には map_file か room を指定してください")
