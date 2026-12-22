"""フロアフィールド（静的・動的）．

静的フロアフィールド S:
    各歩行可能セルから最寄り出口までの距離（セル単位）．障害物を回り込む距離を
    Dijkstra 法で求める．metric で隣接の取り方を選ぶ．
      - "manhattan" : 上下左右のみ（各 1）
      - "moore"     : 8 近傍（上下左右 1，斜め √2）．空の部屋ではユークリッド距離に近い
      - "euclidean" : 最寄り出口セルまでの直線距離（Kirchner & Schadschneider 2002 の付録 A）．
                      壁を回り込まないので，床が長方形を隙間なく埋める部屋でしか使えない
    壁セルは np.inf．出口セルは 0．

動的フロアフィールド D（Kirchner & Schadschneider 型のボソン模型）:
    整数場．歩行者が移動するとき元のセルにボソンを 1 個置く．各ステップで
      1. 減衰: 各ボソンは確率 delta で消える
      2. 拡散: 残ったボソンは確率 alpha で上下左右のいずれか（等確率）へ移る．
               移動先が壁ならその場に留まる（boundary="stay"，既定）．
               boundary="absorb" なら壁・領域外へ移ろうとしたボソンは消える
               （Kirchner 2002 学位論文の付録 D のコードと同じ）
    この順で更新する．
"""
from __future__ import annotations

import heapq

import numpy as np

from .geometry import FLOOR, Geometry

_VN = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _euclidean_field(geom: Geometry, targets: np.ndarray) -> np.ndarray:
    floor = geom.grid == FLOOR
    ys, xs = np.nonzero(floor)
    if len(ys):
        box = floor[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if not box.all():
            raise ValueError("ff_metric: euclidean は，床が長方形を隙間なく埋める部屋（中に障害物の無い部屋）"
                             "でしか使えません．障害物のある部屋では moore か manhattan を使ってください")
    yy, xx = np.indices(geom.shape)
    dist = np.full(geom.shape, np.inf)
    for ty, tx in zip(*np.nonzero(targets)):
        dist = np.minimum(dist, np.hypot(yy - ty, xx - tx))
    dist[~geom.walkable] = np.inf
    return dist


def static_field(geom: Geometry, metric: str = "moore",
                 exit_mask: np.ndarray | None = None) -> np.ndarray:
    """最寄り出口までの距離場．exit_mask を与えるとその出口だけを目標にする．"""
    walk = geom.walkable
    targets = geom.is_exit if exit_mask is None else (exit_mask & geom.is_exit)
    if not targets.any():
        raise ValueError("目標となる出口セルがありません")
    if metric == "euclidean":
        return _euclidean_field(geom, targets)
    if metric == "manhattan":
        steps = [(dy, dx, 1.0) for dy, dx in _VN]
    elif metric == "moore":
        steps = [(dy, dx, 1.0) for dy, dx in _VN] + \
                [(dy, dx, float(np.sqrt(2.0))) for dy, dx in _DIAG]
    else:
        raise ValueError(f"metric が不正です: {metric}")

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


# 壁・領域外へ拡散しようとしたボソンの扱い
#   stay         : その場に留まる（既定）
#   absorb       : 消える（Kirchner 2002 学位論文 付録 D のコード）
#   absorb_exit  : 出口セルから出ようとしたものだけ消える（それ以外は留まる）
#   absorb_walls : 出口セル以外から出ようとしたものだけ消える
BOUNDARY_MODES = ("stay", "absorb", "absorb_exit", "absorb_walls")


def _absorb_mask(walkable: np.ndarray, boundary: str, exit_mask: np.ndarray | None) -> np.ndarray:
    """ボソンが壁・領域外へ出ようとしたとき，出発セルごとに消えるかどうか．"""
    if boundary not in BOUNDARY_MODES:
        raise ValueError(f"boundary が不正です: {boundary}")
    if boundary in ("absorb_exit", "absorb_walls") and exit_mask is None:
        raise ValueError(f"boundary={boundary} には exit_mask が必要です")
    if boundary == "stay":
        return np.zeros(walkable.shape, dtype=bool)
    if boundary == "absorb":
        return np.ones(walkable.shape, dtype=bool)
    return exit_mask.copy() if boundary == "absorb_exit" else ~exit_mask


# ボソンの減衰の規則
#   binomial      : 各ボソンが独立に確率 delta で消える（既定）
#   kirchner_loop : Kirchner (2002) 学位論文 付録 D のコードの減衰ループをそのまま再現する．
#                   for (j = 0; j < n; j++) if (rand < delta) n -= 1;
#                   ループの上限 n が減衰のたびに減るため，試行回数が n より少なくなり，
#                   ボソンの多いセルほど実効的な減衰率が delta より小さくなる．
DECAY_RULES = ("binomial", "kirchner_loop")


def _loop_survivors(n: np.ndarray, delta: float, rng: np.random.Generator) -> np.ndarray:
    """kirchner_loop の減衰後のボソン数（n は 1 次元の整数配列）．"""
    c = n.astype(np.int64).copy()
    j = np.zeros_like(c)
    act = np.nonzero(j < c)[0]
    while len(act):
        c[act] -= rng.random(len(act)) < delta
        j[act] += 1
        act = act[j[act] < c[act]]
    return c


def _check_cap(max_bosons):
    if max_bosons is not None and not (isinstance(max_bosons, (int, np.integer)) and max_bosons >= 1):
        raise ValueError(f"max_bosons は 1 以上の整数か None にしてください: {max_bosons!r}")


class DynamicField:
    """ボソン模型の動的フロアフィールド．"""

    def __init__(self, walkable: np.ndarray, alpha: float, delta: float, boundary: str = "stay",
                 exit_mask: np.ndarray | None = None, max_bosons: int | None = None,
                 decay: str = "binomial"):
        if not (0.0 <= alpha <= 1.0 and 0.0 <= delta <= 1.0):
            raise ValueError("alpha, delta は [0, 1] の範囲で指定してください")
        if decay not in DECAY_RULES:
            raise ValueError(f"decay が不正です: {decay}")
        self.decay = decay
        _check_cap(max_bosons)
        self.walkable = walkable
        self.alpha = alpha
        self.delta = delta
        self.boundary = boundary
        self._absorb_at = _absorb_mask(walkable, boundary, exit_mask)
        self.max_bosons = max_bosons
        self.D = np.zeros(walkable.shape, dtype=np.int64)

    def deposit(self, ys: np.ndarray, xs: np.ndarray) -> None:
        """移動した歩行者の元のセルにボソンを置く．"""
        np.add.at(self.D, (ys, xs), 1)

    def update(self, rng: np.random.Generator) -> None:
        D = self.D
        if self.delta > 0:
            if self.decay == "binomial":
                D = rng.binomial(D, 1.0 - self.delta)
            else:
                D = _loop_survivors(D.ravel(), self.delta, rng).reshape(D.shape)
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
        if self.max_bosons is not None:
            # 1 セルのボソン数の上限（Kirchner 2002 学位論文 付録 D の maxbos）
            D = np.minimum(D, self.max_bosons)
        self.D = D

    def _shift_or_stay(self, part: np.ndarray, dy: int, dx: int) -> np.ndarray:
        """part を (dy, dx) 方向にずらす．行き先が壁・領域外ならその場に残す（absorb なら消す）．"""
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
        out += np.where(self._absorb_at, 0, part - moving)
        return out


class TaggedDynamicField:
    """ボソンを 1 個ずつ（置いた歩行者の番号付きで）持つ動的フロアフィールド．

    model.self_trace: exact のときに使う．減衰・拡散の規則は DynamicField と同じで，
    各ボソンが独立に確率 delta で消え，残ったものが確率 alpha で上下左右のいずれかへ移る
    （移動先が壁ならその場に留まる）．D は各セルのボソン数で，DynamicField と同じ分布に従う．
    ボソンごとに持ち主がわかるので，歩行者ごとに「自分のボソン」を正確に除ける．
    """

    def __init__(self, walkable: np.ndarray, alpha: float, delta: float, boundary: str = "stay",
                 exit_mask: np.ndarray | None = None, max_bosons: int | None = None,
                 decay: str = "binomial"):
        if not (0.0 <= alpha <= 1.0 and 0.0 <= delta <= 1.0):
            raise ValueError("alpha, delta は [0, 1] の範囲で指定してください")
        if decay not in DECAY_RULES:
            raise ValueError(f"decay が不正です: {decay}")
        self.decay = decay
        _check_cap(max_bosons)
        self.walkable = walkable
        self.alpha = alpha
        self.delta = delta
        self.boundary = boundary
        self._absorb_at = _absorb_mask(walkable, boundary, exit_mask)
        self.max_bosons = max_bosons
        self.by = np.zeros(0, dtype=np.int64)     # ボソンの位置
        self.bx = np.zeros(0, dtype=np.int64)
        self.owner = np.zeros(0, dtype=np.int64)  # 置いた歩行者の番号（初期配置の通し番号）
        self.uid = np.zeros(0, dtype=np.int64)    # ボソンの通し番号（置いた順）
        self._next_uid = 0

    @property
    def D(self) -> np.ndarray:
        ny, nx = self.walkable.shape
        return np.bincount(self.by * nx + self.bx, minlength=ny * nx).reshape(ny, nx)

    def deposit(self, ys: np.ndarray, xs: np.ndarray, owners: np.ndarray) -> np.ndarray:
        """移動した歩行者の元のセルに，その歩行者のボソンを置き，その通し番号を返す．"""
        n = len(ys)
        new = np.arange(self._next_uid, self._next_uid + n, dtype=np.int64)
        self._next_uid += n
        self.by = np.concatenate([self.by, np.asarray(ys, dtype=np.int64)])
        self.bx = np.concatenate([self.bx, np.asarray(xs, dtype=np.int64)])
        self.owner = np.concatenate([self.owner, np.asarray(owners, dtype=np.int64)])
        self.uid = np.concatenate([self.uid, new])
        return new

    def _keep(self, keep: np.ndarray) -> None:
        self.by, self.bx = self.by[keep], self.bx[keep]
        self.owner, self.uid = self.owner[keep], self.uid[keep]

    def update(self, rng: np.random.Generator) -> None:
        if self.delta > 0 and len(self.by):
            if self.decay == "binomial":
                self._keep(rng.random(len(self.by)) >= self.delta)
            else:
                # セルごとに生き残る数を決め，どのボソンが残るかはランダムに選ぶ
                nx = self.walkable.shape[1]
                lin = self.by * nx + self.bx
                cells, inv, cnt = np.unique(lin, return_inverse=True, return_counts=True)
                self._keep_per_cell(lin, _loop_survivors(cnt, self.delta, rng)[inv], rng)
        if self.alpha > 0 and len(self.by):
            move = rng.random(len(self.by)) < self.alpha
            d = rng.integers(0, 4, size=len(self.by))
            dirs = np.array(_VN)
            ny, nx = self.walkable.shape
            ty = self.by + np.where(move, dirs[d, 0], 0)
            tx = self.bx + np.where(move, dirs[d, 1], 0)
            inside = (ty >= 0) & (ty < ny) & (tx >= 0) & (tx < nx)
            ok = inside.copy()
            ok[inside] = self.walkable[ty[inside], tx[inside]]
            lost = ~ok & move & self._absorb_at[self.by, self.bx]
            self.by = np.where(ok, ty, self.by)
            self.bx = np.where(ok, tx, self.bx)
            if lost.any():
                self._keep(~lost)
        if self.max_bosons is not None and len(self.by):
            self._cap(rng)

    def _cap(self, rng: np.random.Generator) -> None:
        """上限を超えたセルから，ランダムに選んだボソンを消して上限にそろえる．"""
        nx = self.walkable.shape[1]
        lin = self.by * nx + self.bx
        if np.bincount(lin).max() <= self.max_bosons:
            return
        self._keep_per_cell(lin, np.full(len(lin), self.max_bosons), rng)

    def _keep_per_cell(self, lin: np.ndarray, limit: np.ndarray, rng: np.random.Generator) -> None:
        """セル lin ごとに，ランダムに選んだ limit 個（ボソンごとに与える）だけを残す．"""
        perm = rng.permutation(len(lin))
        order = perm[np.argsort(lin[perm], kind="stable")]
        sl = lin[order]
        start = np.r_[0, np.nonzero(np.diff(sl))[0] + 1]
        rank = np.arange(len(sl)) - np.repeat(start, np.diff(np.r_[start, len(sl)]))
        keep = np.zeros(len(lin), dtype=bool)
        keep[order[rank < limit[order]]] = True
        self._keep(keep)
