"""ランダムな計算で常に成り立つべき性質．"""
from pathlib import Path

import numpy as np
import pytest

from caevac import config as C
from caevac import geometry as G
from caevac.geometry import WALL
from caevac.model import Simulation


@pytest.mark.parametrize("neigh", ["von_neumann", "moore"])
@pytest.mark.parametrize("mu", [0.0, 0.5])
def test_invariants(neigh, mu):
    g = G.from_file(Path(__file__).parents[1] / "configs/maps/room_obstacle.txt")
    cfg = C.from_dict({"seed": 3, "pedestrians": {"density": 0.5},
                       "model": {"neighborhood": neigh, "k_S": 1.0, "k_D": 2.0, "mu": mu}})
    sim = Simulation(g, cfg)
    N = sim.n_initial
    for _ in range(300):
        y0, x0, id0 = sim.ys.copy(), sim.xs.copy(), sim.ids.copy()
        n_out = sim.step()
        # 人数の保存
        assert sim.n_active + (sim.evac_step >= 0).sum() == N
        assert len(id0) - sim.n_active == n_out
        # 排他（1 セル 1 人）と占有配列の整合
        assert len(set(zip(sim.ys.tolist(), sim.xs.tolist()))) == sim.n_active
        assert sim.occ.sum() == sim.n_active
        assert sim.occ[sim.ys, sim.xs].all()
        # 壁の上にいない
        assert (g.grid[sim.ys, sim.xs] != WALL).all()
        # 1 ステップの移動は近傍のみ
        keep = np.isin(id0, sim.ids)
        dy = np.abs(sim.ys - y0[keep]); dx = np.abs(sim.xs - x0[keep])
        assert (dy <= 1).all() and (dx <= 1).all()
        if neigh == "von_neumann":
            assert (dy + dx <= 1).all()
        if sim.n_active == 0:
            break


def test_reproducible():
    cfg = C.from_dict({"seed": 42, "geometry": {"room": {"width": 15, "height": 15,
                       "exits": [{"side": "left", "center": 7, "width": 1}]}},
                       "pedestrians": {"number": 60}})
    a = Simulation(G.build(cfg["geometry"]), cfg).run()
    b = Simulation(G.build(cfg["geometry"]), cfg).run()
    assert np.array_equal(a.evac_step, b.evac_step)
    cfg["seed"] = 43
    c = Simulation(G.build(cfg["geometry"]), cfg).run()
    assert not np.array_equal(a.evac_step, c.evac_step)


def test_invalid_placement_raises():
    g = G.from_text("####\n#E.#\n####")
    cfg = C.from_dict({})
    with pytest.raises(ValueError):
        Simulation(g, cfg, positions=[(0, 0)])
    with pytest.raises(ValueError):
        Simulation(g, cfg, positions=[(1, 2), (1, 2)])
