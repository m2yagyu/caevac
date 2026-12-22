"""既往研究で知られている定性的な傾向の確認（統計的なので複数シードで平均）．

Kirchner & Schadschneider (2002) などで報告されている:
  - k_S を大きくすると（出口へ向かう意思が強いほど）避難時間は短くなる
  - 摩擦 mu を大きくすると避難時間は長くなる
数値の一致は，既往研究の図との比較で別途確認すること（このテストは傾向だけを見る）．
"""
import numpy as np

from caevac import config as C
from caevac import geometry as G
from caevac.model import Simulation

BASE = {"geometry": {"room": {"width": 20, "height": 20,
                              "exits": [{"side": "right", "center": 10, "width": 1}]}},
        "pedestrians": {"density": 0.3},
        "model": {"k_S": 2.0, "k_D": 1.0, "mu": 0.0}}


def mean_T(over, n=8):
    Ts = []
    for s in range(n):
        cfg = C.deep_merge(C.from_dict(BASE), over)
        cfg["seed"] = 100 + s
        res = Simulation(G.build(cfg["geometry"]), cfg).run()
        assert res.completed
        Ts.append(res.evacuation_steps)
    return np.mean(Ts)


def test_T_decreases_with_kS():
    assert mean_T({"model": {"k_S": 0.3}}) > mean_T({"model": {"k_S": 3.0}})


def test_T_increases_with_mu():
    assert mean_T({"model": {"mu": 0.8}}) > mean_T({"model": {"mu": 0.0}})


def test_wider_exit_faster():
    wide = {"geometry": {"room": {"exits": [{"side": "right", "center": 10, "width": 4}]}}}
    assert mean_T(wide) < mean_T({})
