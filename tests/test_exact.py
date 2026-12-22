"""厳密に結果がわかる場合の検証．"""
import numpy as np

from caevac import config as C
from caevac import geometry as G
from caevac.model import Simulation
from conftest import corridor


def test_single_pedestrian_free_walk(cfg_det):
    L = 12
    g = G.from_text(corridor(L))
    sim = Simulation(g, cfg_det, positions=[(1, L)])
    res = sim.run(100)
    assert res.completed
    assert res.evacuation_steps == L  # 1 ステップ 1 セル


def test_queue_parallel_update(cfg_det):
    """1 列に詰まった N 人: 並列更新では k 番目の人が 2k-1 ステップ目に避難する．"""
    N = 8
    g = G.from_text(corridor(15))
    pos = [(1, k) for k in range(1, N + 1)]
    sim = Simulation(g, cfg_det, positions=pos)
    res = sim.run(100)
    assert res.completed
    assert list(res.evac_step) == [2 * k - 1 for k in range(1, N + 1)]
    assert res.evacuation_steps == 2 * N - 1


def _conflict_geom():
    return G.from_text("##E##\n#P.P#\n#####")


def test_mu_one_blocks_conflict(cfg_det):
    cfg = C.deep_merge(cfg_det, {"model": {"mu": 1.0}})
    sim = Simulation(_conflict_geom(), cfg)
    res = sim.run(200)
    assert not res.completed
    assert res.n_remaining[-1] == 2
    # 2 人とも初期位置から動いていない
    assert set(map(tuple, np.c_[sim.ys, sim.xs])) == {(1, 1), (1, 3)}


def test_mu_zero_resolves_conflict(cfg_det):
    sim = Simulation(_conflict_geom(), cfg_det)
    res = sim.run(200)
    assert res.completed
    # 1 人目: 1 ステップで前へ，2 ステップで出口．2 人目はその直後に続く
    assert sorted(res.evac_step) == [2, 4]


def test_conflict_winner_is_fair(cfg_det):
    """mu=0 の競合では左右どちらが勝つかが等確率．"""
    wins = 0
    n = 2000
    for s in range(n):
        cfg = C.deep_merge(cfg_det, {"seed": s})
        sim = Simulation(_conflict_geom(), cfg)
        sim.step()
        winner = sim.ids[sim.xs == 2]
        assert len(winner) == 1  # 必ずちょうど 1 人が前に出る
        wins += int(winner[0] == 0)  # 左の人（id 0）が勝った回数
    assert abs(wins / n - 0.5) < 4 * np.sqrt(0.25 / n)
