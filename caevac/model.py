"""フロアフィールドモデル本体（並列更新）．

1 ステップの手順（Burstedde et al. 2001; Kirchner & Schadschneider 2002 に準拠）:
  1. 各歩行者について，近傍セル（停止を含む）への遷移確率を計算する
         p_ij ∝ exp(-k_S (S_ij - S_0)) · exp(k_D D_ij) · (1 - n_ij) · ξ_ij
     S は出口までの距離（小さいほど出口に近い），S_0 は現在地の値（数値安定化のため
     差を取るだけで確率は変わらない）．n_ij は「ステップ開始時」の占有，ξ_ij は壁で 0．
     現在地（停止）は常に選択可能．
     model.self_trace で，自分の足跡（ボソン）の扱いを選べる（_SELF_TRACE を参照）．
  2. 確率に従って目標セルを選ぶ（全員同時）
  3. 競合処理: 同じセルを目標にした歩行者が複数いる場合，
       確率 mu で誰も動かない（摩擦），確率 1-mu で一様ランダムに 1 人だけ動く
  4. 移動した歩行者は元のセルにボソンを 1 個置き，その後 D を減衰・拡散させる
  5. 出口セルに入った歩行者はこのステップの終わりに除去する（避難完了時刻 = このステップ番号）．
     model.exit_trace: true なら，除去する人も出口セルにボソンを 1 個置く（4 の減衰・拡散の前）

並列更新なので，ステップ開始時に占有されていたセルへは（その人が動き去る場合でも）
入れない．このため 1 列の渋滞では「動く・止まる」が交互になり，出口 1 セルあたりの
最大流量は 1/2 [人/ステップ] になる（tests/test_exact.py 参照）．
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .floorfield import DynamicField, TaggedDynamicField, static_field
from .geometry import EXIT, FLOOR, Geometry

_OFFSETS = {
    "von_neumann": np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]),
    "moore": np.array([(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]),
}


# 自分の足跡の扱い（model.self_trace）
#   none            : 区別しない．自分が置いたボソンにも引かれる（v0.1 までの動作）
#   burstedde       : 直前のステップで移動してきた元のセルの重みに exp(-k_D) を掛ける．
#                     Burstedde et al. (2001) 式 (5) の補正をそのまま使う（D - 1，負にもなる）．
#                     そのボソンが減衰・拡散でもう無くても掛ける
#   burstedde_clamp : 上と同じセルの D から 1 を引くが，0 未満にはしない
#   exact           : ボソンを持ち主付きで管理し，自分が置いたボソンをすべて除いて D を見る
#   last            : 直前のステップで自分が置いた 1 個だけを（減衰・拡散の後の今の位置で）除く．
#                     そのボソンが消えていれば何も除かない．Kirchner (2002) 学位論文 付録 D の記述
SELF_TRACE_MODES = ("none", "burstedde", "burstedde_clamp", "exact", "last")
_TAGGED_MODES = ("exact", "last")


@dataclass
class Result:
    n_initial: int
    evac_step: np.ndarray          # (n_initial,) 各歩行者の避難完了ステップ（未完了は -1）
    n_remaining: np.ndarray        # (n_steps+1,) 各ステップ終了時の残り人数（[0] は初期）
    completed: bool
    initial_positions: np.ndarray  # (n_initial, 2)
    trajectory: dict | None = None # step, id, y, x の 1 次元配列
    dynamic_fields: np.ndarray | None = None

    @property
    def n_steps(self) -> int:
        return len(self.n_remaining) - 1

    @property
    def evacuation_steps(self) -> int:
        """全員の避難完了ステップ（未完了なら -1）．"""
        return int(self.evac_step.max()) if self.completed and self.n_initial > 0 else -1

    @property
    def outflow(self) -> np.ndarray:
        """各ステップの流出人数．"""
        return -np.diff(self.n_remaining)


def place_pedestrians(geom: Geometry, ped_cfg: dict,
                      rng: np.random.Generator) -> np.ndarray:
    """初期配置 (n, 2) [y, x] を返す．"""
    number, density, region = ped_cfg.get("number"), ped_cfg.get("density"), ped_cfg.get("region")
    if number is None and density is None:
        if len(geom.initial_positions) == 0:
            raise ValueError("pedestrians.number / density か，マップの 'P' で歩行者を指定してください")
        return geom.initial_positions.copy()
    cand = geom.grid == FLOOR
    if region is not None:
        y0, y1, x0, x1 = region
        mask = np.zeros_like(cand)
        mask[y0:y1, x0:x1] = True
        cand &= mask
    cells = np.argwhere(cand)
    n = int(number) if number is not None else int(round(float(density) * len(cells)))
    if n > len(cells):
        raise ValueError(f"歩行者 {n} 人が配置可能セル {len(cells)} を超えています")
    idx = rng.choice(len(cells), size=n, replace=False)
    return cells[np.sort(idx)]


class Simulation:
    def __init__(self, geom: Geometry, cfg: dict, positions: np.ndarray | None = None,
                 rng: np.random.Generator | None = None):
        self.geom = geom
        self.cfg = cfg
        m = cfg["model"]
        self.k_S = float(m["k_S"])
        self.k_D = float(m["k_D"])
        self.mu = float(m["mu"])
        self.offsets = _OFFSETS[m["neighborhood"]]
        self.rng = rng if rng is not None else np.random.default_rng(cfg["seed"])

        self.S = static_field(geom, m["ff_metric"])
        reachable = np.isfinite(self.S)
        self.self_trace = m.get("self_trace", "none")
        self.exit_trace = bool(m.get("exit_trace", False))
        if self.self_trace not in SELF_TRACE_MODES:
            raise ValueError(f"self_trace が不正です: {self.self_trace}")
        field_cls = TaggedDynamicField if self.self_trace in _TAGGED_MODES else DynamicField
        self.dyn = field_cls(geom.walkable, float(m["alpha"]), float(m["delta"]),
                             m.get("boson_boundary", "stay"), exit_mask=geom.is_exit,
                             max_bosons=m.get("max_bosons"), decay=m.get("boson_decay", "binomial"))
        # 相対位置 (dy, dx) → offsets の番号（近傍に無ければ -1）
        self._lut = np.full((3, 3), -1, dtype=np.int64)
        for k, (dy, dx) in enumerate(self.offsets):
            self._lut[dy + 1, dx + 1] = k

        if positions is None:
            positions = place_pedestrians(geom, cfg["pedestrians"], self.rng)
        positions = np.asarray(positions, dtype=np.int64).reshape(-1, 2)
        if len(positions) and not reachable[positions[:, 0], positions[:, 1]].all():
            raise ValueError("出口に到達できない位置に歩行者がいます")
        if len(np.unique(positions, axis=0)) != len(positions):
            raise ValueError("同じセルに複数の歩行者がいます")
        if len(positions) and (geom.grid[positions[:, 0], positions[:, 1]] != FLOOR).any():
            raise ValueError("歩行者は床セル（出口以外）に配置してください")

        self.initial_positions = positions.copy()
        self.n_initial = len(positions)
        self.ids = np.arange(self.n_initial)
        self.ys = positions[:, 0].copy()
        self.xs = positions[:, 1].copy()
        self.occ = np.zeros(geom.shape, dtype=bool)
        self.occ[self.ys, self.xs] = True
        self.evac_step = np.full(self.n_initial, -1, dtype=np.int64)
        self.t = 0
        # 直前のステップで移動してきた元のセルの offsets 番号（移動しなかった人は -1）
        self.prev_k = np.full(self.n_initial, -1, dtype=np.int64)
        # 歩行者の番号 → 現在の配列上の行（避難済みは -1）．exact / last で使う
        self._row_of_id = np.arange(self.n_initial)
        # 歩行者の番号 → 直前のステップで置いたボソンの通し番号（置かなかったら -1）．last で使う
        self._last_uid = np.full(self.n_initial, -1, dtype=np.int64)

        # 範囲外参照を避けるため，壁で 1 セル分パディングした配列を用意
        self._walk_pad = np.pad(geom.walkable, 1, constant_values=False)
        self._S_pad = np.pad(self.S, 1, constant_values=np.inf)

    # ------------------------------------------------------------------
    @property
    def n_active(self) -> int:
        return len(self.ids)

    def _own_counts(self) -> np.ndarray:
        """(歩行者, 近傍) ごとの，除くべき自分のボソンの数（exact: すべて，last: 直前の 1 個）．"""
        own = np.zeros((self.n_active, len(self.offsets)), dtype=np.int64)
        dyn = self.dyn
        if len(dyn.owner):
            row = self._row_of_id[dyn.owner]
            alive = row >= 0
            if self.self_trace == "last":
                alive &= dyn.uid == self._last_uid[dyn.owner]
            row = row[alive]
            ry = dyn.by[alive] - self.ys[row]
            rx = dyn.bx[alive] - self.xs[row]
            near = (np.abs(ry) <= 1) & (np.abs(rx) <= 1)
            k = self._lut[ry[near] + 1, rx[near] + 1]
            ok = k >= 0
            np.add.at(own, (row[near][ok], k[ok]), 1)
        return own

    def _logits(self) -> np.ndarray:
        """(歩行者, 近傍) ごとの log 重み．選べないセルは -inf．"""
        oy, ox = self.offsets[:, 0], self.offsets[:, 1]
        cy = self.ys[:, None] + oy[None, :]
        cx = self.xs[:, None] + ox[None, :]
        py, px = cy + 1, cx + 1  # パディング座標

        valid = self._walk_pad[py, px].copy()
        inside = (cy >= 0) & (cy < self.geom.shape[0]) & (cx >= 0) & (cx < self.geom.shape[1])
        occ = np.zeros_like(valid)
        occ[inside] = self.occ[cy[inside], cx[inside]]
        valid &= ~occ
        # 斜め移動は両脇の直交セルが歩行可能なときだけ（壁の角のすり抜け防止）
        diag = (oy != 0) & (ox != 0)
        if diag.any():
            side1 = self._walk_pad[self.ys[:, None] + oy[None, diag] + 1, self.xs[:, None] + 1]
            side2 = self._walk_pad[self.ys[:, None] + 1, self.xs[:, None] + ox[None, diag] + 1]
            valid[:, diag] &= side1 & side2
        valid[:, 0] = True  # 停止は常に可能

        S_c = self._S_pad[py, px]
        S_0 = S_c[:, [0]]
        D_pad = np.pad(self.dyn.D, 1)
        D_c = D_pad[py, px]
        if self.self_trace in ("burstedde", "burstedde_clamp"):
            r = np.nonzero(self.prev_k >= 0)[0]
            k = self.prev_k[r]
            D_c[r, k] -= 1
            if self.self_trace == "burstedde_clamp":
                D_c[r, k] = np.maximum(D_c[r, k], 0)
        elif self.self_trace in _TAGGED_MODES:
            D_c = D_c - self._own_counts()
        with np.errstate(invalid="ignore"):
            logit = -self.k_S * (S_c - S_0) + self.k_D * D_c
        return np.where(valid, logit, -np.inf)

    def transition_probabilities(self) -> np.ndarray:
        """(歩行者, 近傍) ごとの遷移確率．近傍の並びは self.offsets と同じ（[0] は停止）．"""
        logit = self._logits()
        w = np.exp(logit - logit.max(axis=1, keepdims=True))
        return w / w.sum(axis=1, keepdims=True)

    def _choose_targets(self) -> tuple[np.ndarray, np.ndarray]:
        oy, ox = self.offsets[:, 0], self.offsets[:, 1]
        logit = self._logits()
        logit -= logit.max(axis=1, keepdims=True)
        w = np.exp(logit)
        cum = np.cumsum(w, axis=1)
        r = self.rng.random(len(w)) * cum[:, -1]
        choice = (cum < r[:, None]).sum(axis=1)
        choice = np.minimum(choice, w.shape[1] - 1)
        return self.ys + oy[choice], self.xs + ox[choice]

    def step(self) -> int:
        """1 ステップ進め，このステップで避難した人数を返す．"""
        self.t += 1
        if self.n_active == 0:
            return 0
        ty, tx = self._choose_targets()
        moving = np.nonzero((ty != self.ys) | (tx != self.xs))[0]

        winners = moving
        if len(moving):
            nx = self.geom.shape[1]
            order = self.rng.permutation(moving)
            lin = ty[order] * nx + tx[order]
            _, first, counts = np.unique(lin, return_index=True, return_counts=True)
            winners = order[first]  # 各目標セルについてランダムに 1 人
            if self.mu > 0:
                blocked = (counts > 1) & (self.rng.random(len(counts)) < self.mu)
                winners = winners[~blocked]

        # 移動と痕跡（ボソン）の付与
        self.prev_k[:] = -1
        self._last_uid[self.ids] = -1
        if len(winners):
            # 移動後の位置から見た元のセルの向き
            self.prev_k[winners] = self._lut[self.ys[winners] - ty[winners] + 1,
                                             self.xs[winners] - tx[winners] + 1]
            if self.self_trace in _TAGGED_MODES:
                uids = self.dyn.deposit(self.ys[winners], self.xs[winners], self.ids[winners])
                self._last_uid[self.ids[winners]] = uids
            else:
                self.dyn.deposit(self.ys[winners], self.xs[winners])
            self.occ[self.ys[winners], self.xs[winners]] = False
            self.ys[winners] = ty[winners]
            self.xs[winners] = tx[winners]
            self.occ[self.ys[winners], self.xs[winners]] = True
        if self.exit_trace:
            # 出口セルから外へ出る動きにも足跡を付ける（出口セルにボソンを 1 個置く）．
            # 他の移動と同じく，置いた後に 1 回減衰・拡散してから次のステップで見られる
            at_exit = np.nonzero(self.geom.grid[self.ys, self.xs] == EXIT)[0]
            if len(at_exit):
                if self.self_trace in _TAGGED_MODES:
                    self.dyn.deposit(self.ys[at_exit], self.xs[at_exit], self.ids[at_exit])
                else:
                    self.dyn.deposit(self.ys[at_exit], self.xs[at_exit])
        self.dyn.update(self.rng)

        # 出口に入った歩行者を除去
        out = self.geom.grid[self.ys, self.xs] == EXIT
        n_out = int(out.sum())
        if n_out:
            self.evac_step[self.ids[out]] = self.t
            self.occ[self.ys[out], self.xs[out]] = False
            keep = ~out
            self.ids, self.ys, self.xs = self.ids[keep], self.ys[keep], self.xs[keep]
            self.prev_k = self.prev_k[keep]
            self._row_of_id[:] = -1
            self._row_of_id[self.ids] = np.arange(len(self.ids))
        return n_out

    def run(self, max_steps: int | None = None) -> Result:
        sim_cfg = self.cfg["simulation"]
        max_steps = int(max_steps if max_steps is not None else sim_cfg["max_steps"])
        rec_traj = bool(sim_cfg.get("record_trajectory", False))
        rec_D = bool(sim_cfg.get("record_dynamic_field", False))

        n_rem = [self.n_active]
        traj = {"step": [], "id": [], "y": [], "x": []}
        Ds = []

        def record():
            if rec_traj:
                traj["step"].append(np.full(self.n_active, self.t))
                traj["id"].append(self.ids.copy())
                traj["y"].append(self.ys.copy())
                traj["x"].append(self.xs.copy())
            if rec_D:
                Ds.append(self.dyn.D.copy())

        record()
        while self.n_active > 0 and self.t < max_steps:
            self.step()
            n_rem.append(self.n_active)
            record()

        trajectory = None
        if rec_traj:
            trajectory = {k: np.concatenate(v) for k, v in traj.items()}
        return Result(
            n_initial=self.n_initial,
            evac_step=self.evac_step.copy(),
            n_remaining=np.array(n_rem),
            completed=self.n_active == 0,
            initial_positions=self.initial_positions,
            trajectory=trajectory,
            dynamic_fields=np.array(Ds) if rec_D else None,
        )
