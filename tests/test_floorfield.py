import numpy as np
import pytest

from caevac import geometry as G
from caevac.floorfield import DynamicField, static_field
from conftest import corridor


def test_corridor_distance():
    g = G.from_text(corridor(6))
    S = static_field(g, "manhattan")
    assert np.allclose(S[1, :7], np.arange(7))
    assert np.isinf(S[0]).all()


def test_moore_diagonal_and_corner_rule():
    g = G.from_text("#####\n#...#\n#...#\n#..E#\n#####")
    # 出口が床の内部にある例: (3,3) が出口
    S = static_field(g, "moore")
    assert S[2, 2] == pytest.approx(np.sqrt(2))
    assert S[1, 1] == pytest.approx(2 * np.sqrt(2))
    Sm = static_field(g, "manhattan")
    assert Sm[1, 1] == 4


def test_obstacle_detour():
    txt = ("#######\n"
           "#.....#\n"
           "#.###.#\n"
           "#..P..#\n"
           "###E###")
    g = G.from_text(txt)
    S = static_field(g, "manhattan")
    # (1,3) から出口 (4,3) へは障害物を回り込む: (1,3)->(1,1)->(3,1)->(3,3)->(4,3) = 2+2+2+1
    assert S[1, 3] == 7


def test_unreachable_is_inf():
    g = G.from_text("#####\n#.#.#\n#E###\n#####")
    S = static_field(g, "moore")
    assert np.isinf(S[1, 3])


def test_dynamic_field_diffusion_conserves():
    walk = np.ones((10, 10), dtype=bool)
    walk[0, :] = walk[-1, :] = walk[:, 0] = walk[:, -1] = False
    df = DynamicField(walk, alpha=0.5, delta=0.0)
    df.D[5, 5] = 1000
    rng = np.random.default_rng(0)
    for _ in range(50):
        df.update(rng)
        assert df.D.sum() == 1000
        assert (df.D[~walk] == 0).all()
        assert (df.D >= 0).all()


def test_dynamic_field_decay_mean():
    walk = np.ones((3, 3), dtype=bool)
    df = DynamicField(walk, alpha=0.0, delta=0.2)
    df.D[1, 1] = 100000
    rng = np.random.default_rng(1)
    for _ in range(5):
        df.update(rng)
    expected = 100000 * 0.8 ** 5
    assert abs(df.D.sum() - expected) < 5 * np.sqrt(expected)


def test_dynamic_field_full_decay():
    walk = np.ones((4, 4), dtype=bool)
    df = DynamicField(walk, alpha=0.3, delta=1.0)
    df.D[:] = 7
    df.update(np.random.default_rng(0))
    assert df.D.sum() == 0


def test_euclidean_is_straight_line_distance():
    g = G.from_text("#####E#####\n" + "#.........#\n" * 6 + "###########")
    S = static_field(g, "euclidean")
    assert S[0, 5] == 0.0
    assert S[3, 8] == pytest.approx(np.hypot(3, 3))
    assert S[2, 8] == pytest.approx(np.hypot(2, 3))           # 直線距離 √13 ≈ 3.61
    # moore は経路の長さ．出口セルからは壁の角をすり抜けて斜めに出られないので 3 + √2 ≈ 4.41
    assert static_field(g, "moore")[2, 8] == pytest.approx(3 + np.sqrt(2))
    assert np.isinf(S[6, 0])                                   # 壁


def test_euclidean_rejects_obstacles():
    g = G.from_text("#####E#####\n#.........#\n#...##....#\n#.........#\n###########")
    with pytest.raises(ValueError, match="euclidean"):
        static_field(g, "euclidean")
    static_field(g, "moore")  # 他の測り方は使える


def test_ks2002_room_shape():
    """KS2002: 壁を含めて 63×63，内側 61×61，出口 1 セルが壁の中央．"""
    from caevac import config as C
    cfg = C.from_dict({"geometry": {"room": {"width": 61, "height": 61,
                                             "exits": [{"side": "top", "center": 30, "width": 1}]}},
                       "model": {"ff_metric": "euclidean"}})
    g = G.build(cfg["geometry"], None)
    assert g.shape == (63, 63)
    assert (g.grid == G.FLOOR).sum() == 61 * 61
    assert list(zip(*np.nonzero(g.is_exit))) == [(0, 31)]
    S = static_field(g, "euclidean")
    assert np.isfinite(S[g.walkable]).all()
