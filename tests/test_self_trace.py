"""自分の足跡の扱い（model.self_trace）の検証．

1 列の通路で 1 人を 1 歩動かし（左が出口），k_S = 0, k_D = 1 にして遷移確率を直接比べる．
近傍の並びは [停止, 上, 下, 左, 右]．上下は壁なので，選べるのは停止・左・右の 3 つ．
"""
import numpy as np
import pytest

from caevac import config as C
from caevac import geometry as G
from caevac.floorfield import DynamicField, TaggedDynamicField
from caevac.model import Simulation
from conftest import corridor

E = np.e
STAY, LEFT, RIGHT = 0, 3, 4


def _moved_once(mode, delta=0.0, n_extra=0):
    """x=5 から左へ 1 歩動いた直後の状態（元のセル x=5 は「右」）を返す．"""
    cfg = C.from_dict({"model": {"k_S": 50.0, "k_D": 1.0, "alpha": 0.0, "delta": delta,
                                 "self_trace": mode}})
    pos = [(1, 5)] + [(1, 12 + i) for i in range(n_extra)]
    sim = Simulation(G.from_text(corridor(15)), cfg, positions=pos)
    sim.step()
    assert (sim.ys[0], sim.xs[0]) == (1, 4)
    sim.k_S = 0.0
    return sim


@pytest.mark.parametrize("mode, p_right", [
    ("none", E / (2 + E)),          # 自分のボソンに引かれて戻りやすい
    ("burstedde", 1 / 3),
    ("burstedde_clamp", 1 / 3),
    ("exact", 1 / 3),
    ("last", 1 / 3),
])
def test_own_trace_just_left(mode, p_right):
    p = _moved_once(mode).transition_probabilities()[0]
    assert p[RIGHT] == pytest.approx(p_right)
    assert p.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("mode, p_right", [
    ("none", 1 / 3),
    ("burstedde", np.exp(-1) / (2 + np.exp(-1))),  # 消えたボソンの分まで引いてしまう
    ("burstedde_clamp", 1 / 3),
    ("exact", 1 / 3),
    ("last", 1 / 3),
])
def test_own_trace_already_decayed(mode, p_right):
    """delta = 1 なら置いたボソンはそのステップのうちに消える．"""
    sim = _moved_once(mode, delta=1.0)
    assert sim.dyn.D.sum() == 0
    assert sim.transition_probabilities()[0][RIGHT] == pytest.approx(p_right)


def test_exact_vs_clamp_when_own_boson_moved():
    """自分のボソンが今いるセルへ拡散し，元のセルには他人のボソンがある場合．

    burstedde_clamp は元のセルの（他人の）ボソンを引き，今いるセルの自分のボソンを残す．
    exact は自分のボソンだけを除くので，他人のボソンがある右へ引かれる．
    """
    clamp = _moved_once("burstedde_clamp", n_extra=1)
    clamp.dyn.D[:] = 0
    clamp.dyn.D[1, 4] = 1   # 今いるセル（自分のボソンが移ってきた）
    clamp.dyn.D[1, 5] = 1   # 元のセル（他人のボソン）
    p = clamp.transition_probabilities()[0]
    assert p[STAY] == pytest.approx(E / (2 + E))
    assert p[RIGHT] == pytest.approx(1 / (2 + E))

    exact = _moved_once("exact", n_extra=1)
    d = exact.dyn
    d.by, d.bx, d.owner = np.array([1, 1]), np.array([4, 5]), np.array([0, 1])
    p = exact.transition_probabilities()[0]
    assert p[STAY] == pytest.approx(1 / (2 + E))
    assert p[RIGHT] == pytest.approx(E / (2 + E))


@pytest.mark.parametrize("mode", ["none", "burstedde", "burstedde_clamp", "exact", "last"])
@pytest.mark.parametrize("nb", ["von_neumann", "moore"])
@pytest.mark.parametrize("boundary", ["stay", "absorb"])
def test_modes_evacuate_and_conserve(mode, nb, boundary):
    cfg = C.from_dict({"seed": 3, "geometry": {"room": {"width": 12, "height": 12,
                                                       "exits": [{"side": "top", "center": 6}]}},
                       "pedestrians": {"density": 0.3},
                       "model": {"k_S": 1.0, "k_D": 2.0, "alpha": 0.3, "delta": 0.3,
                                 "neighborhood": nb, "self_trace": mode,
                                 "boson_boundary": boundary, "exit_trace": True}})
    sim = Simulation(G.build(cfg["geometry"], None), cfg)
    res = sim.run(5000)
    assert res.completed
    assert (res.evac_step > 0).all()


def test_exact_own_counts_match_brute_force():
    """避難で人が減った後も，歩行者ごとの「自分のボソン」の数え上げが正しいこと．"""
    cfg = C.from_dict({"seed": 5, "geometry": {"room": {"width": 10, "height": 10,
                                                       "exits": [{"side": "left", "center": 5}]}},
                       "pedestrians": {"density": 0.4},
                       "model": {"k_S": 1.0, "k_D": 1.0, "alpha": 0.5, "delta": 0.1,
                                 "neighborhood": "moore", "self_trace": "exact"}})
    sim = Simulation(G.build(cfg["geometry"], None), cfg)
    checked = 0
    for _ in range(60):
        sim.step()
        if sim.n_active == 0:
            break
        own = sim._own_counts()
        d = sim.dyn
        for row, pid in enumerate(sim.ids):
            mine = d.owner == pid
            for k, (dy, dx) in enumerate(sim.offsets):
                n = int(((d.by[mine] == sim.ys[row] + dy) & (d.bx[mine] == sim.xs[row] + dx)).sum())
                assert own[row, k] == n
        checked += 1
    assert checked > 10 and sim.n_active < sim.n_initial


def _open_room(n=11):
    w = np.zeros((n, n), dtype=bool)
    w[1:-1, 1:-1] = True
    return w


def test_tagged_field_conserves_without_decay():
    walk = _open_room()
    f = TaggedDynamicField(walk, alpha=0.7, delta=0.0)
    f.deposit(np.full(50, 1), np.full(50, 1), np.arange(50))  # 角に置く（壁で跳ね返らず留まる）
    rng = np.random.default_rng(0)
    for _ in range(30):
        f.update(rng)
        assert f.D.sum() == 50
        assert walk[f.by, f.bx].all()


def test_tagged_field_matches_count_field_statistically():
    """持ち主付きの場と個数だけの場で，減衰・拡散後の平均分布が一致すること．"""
    walk = _open_room()
    rng = np.random.default_rng(1)
    reps, n0 = 400, 200
    mean_t = np.zeros(walk.shape)
    mean_c = np.zeros(walk.shape)
    for _ in range(reps):
        t = TaggedDynamicField(walk, alpha=0.5, delta=0.2)
        t.deposit(np.full(n0, 5), np.full(n0, 5), np.zeros(n0, dtype=int))
        c = DynamicField(walk, alpha=0.5, delta=0.2)
        c.deposit(np.full(n0, 5), np.full(n0, 5))
        for _ in range(3):
            t.update(rng)
            c.update(rng)
        mean_t += t.D / reps
        mean_c += c.D / reps
    assert mean_t.sum() == pytest.approx(n0 * 0.8 ** 3, rel=0.02)
    for y, x in [(5, 5), (4, 5), (5, 6), (3, 5), (4, 4)]:
        assert mean_t[y, x] == pytest.approx(mean_c[y, x], rel=0.08, abs=0.3)


def test_unknown_mode_is_config_error():
    with pytest.raises(C.ConfigError, match="self_trace"):
        C.from_dict({"model": {"self_trace": "exactly"}})


@pytest.mark.parametrize("mode", ["none", "exact"])
@pytest.mark.parametrize("exit_trace, d_exit", [(False, 0), (True, 1)])
def test_exit_trace(mode, exit_trace, d_exit):
    """出口に入って除去される人が，出口セルに足跡を残すかどうか（減衰・拡散なし）．"""
    cfg = C.from_dict({"model": {"k_S": 50.0, "k_D": 1.0, "alpha": 0.0, "delta": 0.0,
                                 "self_trace": mode, "exit_trace": exit_trace}})
    sim = Simulation(G.from_text(corridor(5)), cfg, positions=[(1, 2)])
    res = sim.run(10)
    assert res.evacuation_steps == 2
    D = sim.dyn.D
    assert D[1, 0] == d_exit           # 出口セル
    assert D[1, 1] == 1 and D[1, 2] == 1  # 通ってきた床セル
    assert D.sum() == 2 + d_exit


def test_exit_trace_attracts_others_in_exact_mode():
    """exact でも，避難した人が出口セルに残した足跡は他の人を引き寄せる．"""
    cfg = C.from_dict({"model": {"k_S": 50.0, "k_D": 1.0, "alpha": 0.0, "delta": 0.0,
                                 "self_trace": "exact", "exit_trace": True}})
    sim = Simulation(G.from_text(corridor(6)), cfg, positions=[(1, 1), (1, 3)])
    sim.step()                         # 先頭が出口へ，2 人目は x=2 へ
    assert sim.n_active == 1 and (sim.ys[0], sim.xs[0]) == (1, 2)
    sim.step()                         # 2 人目が x=1 へ
    assert (sim.ys[0], sim.xs[0]) == (1, 1)
    sim.k_S = 0.0
    p = sim.transition_probabilities()[0]
    # 停止: 先頭が x=1 から出るときの足跡 1，左（出口）: 先頭が出口に残した足跡 1，
    # 右: 自分の足跡 1 だけなので除く
    assert p[STAY] == pytest.approx(E / (2 * E + 1))
    assert p[LEFT] == pytest.approx(E / (2 * E + 1))
    assert p[RIGHT] == pytest.approx(1 / (2 * E + 1))


def _tagged_state(mode):
    """x=4 にいる 1 人と，自分の古いボソン（x=4，番号 10）・直前のボソン（x=5，番号 11）．"""
    sim = _moved_once(mode)
    d = sim.dyn
    d.by, d.bx = np.array([1, 1]), np.array([4, 5])
    d.owner, d.uid = np.array([0, 0]), np.array([10, 11])
    sim._last_uid[0] = 11
    return sim


def test_last_excludes_only_the_previous_boson():
    """last は直前の 1 個だけを除くので，今いるセルの古い自分のボソンには引かれる．exact はすべて除く．"""
    p = _tagged_state("last").transition_probabilities()[0]
    assert p[STAY] == pytest.approx(E / (2 + E))
    assert p[RIGHT] == pytest.approx(1 / (2 + E))
    p = _tagged_state("exact").transition_probabilities()[0]
    assert p == pytest.approx([1 / 3, 0, 0, 1 / 3, 1 / 3])


def test_last_follows_the_boson_after_diffusion():
    """直前のボソンが今いるセルへ拡散していれば，元のセルではなくそこで除く．"""
    sim = _tagged_state("last")
    sim.dyn.bx = np.array([3, 4])       # 古いボソンは左（出口側）へ，直前のボソンは今いるセルへ
    p = sim.transition_probabilities()[0]
    assert p[STAY] == pytest.approx(1 / (2 + E))
    assert p[LEFT] == pytest.approx(E / (2 + E))
    assert p[RIGHT] == pytest.approx(1 / (2 + E))


def test_last_own_counts_match_brute_force():
    cfg = C.from_dict({"seed": 7, "geometry": {"room": {"width": 10, "height": 10,
                                                       "exits": [{"side": "top", "center": 5}]}},
                       "pedestrians": {"density": 0.4},
                       "model": {"k_S": 1.0, "k_D": 1.0, "alpha": 0.5, "delta": 0.1,
                                 "self_trace": "last", "boson_boundary": "absorb"}})
    sim = Simulation(G.build(cfg["geometry"], None), cfg)
    for _ in range(40):
        sim.step()
        if sim.n_active == 0:
            break
        own = sim._own_counts()
        d = sim.dyn
        assert own.sum(axis=1).max() <= 1   # 除くのは高々 1 個
        for row, pid in enumerate(sim.ids):
            mine = (d.owner == pid) & (d.uid == sim._last_uid[pid])
            for k, (dy, dx) in enumerate(sim.offsets):
                n = int(((d.by[mine] == sim.ys[row] + dy) & (d.bx[mine] == sim.xs[row] + dx)).sum())
                assert own[row, k] == n


@pytest.mark.parametrize("cls", [DynamicField, TaggedDynamicField])
@pytest.mark.parametrize("boundary, keep_floor, keep_exit", [
    ("stay", 1.0, 1.0), ("absorb", 0.5, 0.25), ("absorb_exit", 1.0, 0.25), ("absorb_walls", 0.5, 1.0)])
def test_boson_boundary(cls, boundary, keep_floor, keep_exit):
    """幅 1 の通路（上下は壁，左端 x=0 が出口）で alpha = 1 の拡散を 1 回．

    床セルからは上下 2 方向が壁なので absorb なら半分が消える．
    出口セルからは上下が壁，左が領域外なので 3/4 が消える．
    """
    g = G.from_text(corridor(8))
    n = 8000
    rng = np.random.default_rng(3)
    for (y, x), keep in [((1, 4), keep_floor), ((1, 0), keep_exit)]:
        f = cls(g.walkable, alpha=1.0, delta=0.0, boundary=boundary, exit_mask=g.is_exit)
        if cls is DynamicField:
            f.deposit(np.full(n, y), np.full(n, x))
        else:
            f.deposit(np.full(n, y), np.full(n, x), np.zeros(n, dtype=int))
        f.update(rng)
        assert f.D.sum() == pytest.approx(n * keep, abs=4 * np.sqrt(n * 0.25) + 1)
        assert g.walkable[f.D > 0].all()


def test_unknown_boundary_is_config_error():
    with pytest.raises(C.ConfigError, match="boson_boundary"):
        C.from_dict({"model": {"boson_boundary": "reflect"}})


@pytest.mark.parametrize("cls", [DynamicField, TaggedDynamicField])
def test_max_bosons_caps_each_cell(cls):
    g = G.from_text(corridor(8))
    f = cls(g.walkable, alpha=0.0, delta=0.0, max_bosons=3)
    ys, xs = np.array([1] * 10 + [1] * 2), np.array([4] * 10 + [6] * 2)
    if cls is DynamicField:
        f.deposit(ys, xs)
    else:
        f.deposit(ys, xs, np.arange(12))
    f.update(np.random.default_rng(0))
    assert f.D[1, 4] == 3 and f.D[1, 6] == 2 and f.D.sum() == 5
    if cls is TaggedDynamicField:
        assert len(np.unique(f.uid)) == 5


def test_bad_max_bosons_is_config_error():
    with pytest.raises(C.ConfigError, match="max_bosons"):
        C.from_dict({"model": {"max_bosons": 0}})


@pytest.mark.parametrize("cls", [DynamicField, TaggedDynamicField])
def test_kirchner_loop_decay_matches_dissertation_loop(cls):
    """n = 2 のセルは 1 個未満にならず，2 個残る確率は (1 - delta)^2．"""
    g = G.from_text(corridor(8))
    rng = np.random.default_rng(1)
    delta, kept = 0.3, []
    for _ in range(3000):
        f = cls(g.walkable, alpha=0.0, delta=delta, decay="kirchner_loop")
        ys, xs = np.array([1, 1]), np.array([4, 4])
        f.deposit(ys, xs) if cls is DynamicField else f.deposit(ys, xs, np.arange(2))
        f.update(rng)
        kept.append(f.D[1, 4])
    kept = np.array(kept)
    assert kept.min() == 1
    assert abs(np.mean(kept == 2) - (1 - delta) ** 2) < 0.03


def test_bad_boson_decay_is_config_error():
    with pytest.raises(C.ConfigError, match="boson_decay"):
        C.from_dict({"model": {"boson_decay": "loop"}})
