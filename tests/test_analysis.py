"""保存 → 解析側での読み込み・作図の一連の流れ．"""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from analysis.animate import animate  # noqa: E402
from analysis.load import load_run, load_scan  # noqa: E402
from analysis.plots import plot_scan, report  # noqa: E402
from caevac import config as C  # noqa: E402
from caevac.io import run_config, save  # noqa: E402

CFG = {"name": "t", "seed": 1,
       "geometry": {"room": {"width": 8, "height": 6,
                             "exits": [{"side": "right", "center": 3, "width": 1}]}},
       "pedestrians": {"number": 10},
       "simulation": {"record_trajectory": True, "record_dynamic_field": True}}


@pytest.fixture
def run_dir(tmp_path):
    cfg = C.from_dict(CFG)
    sim, res = run_config(cfg)
    return save(sim, res, cfg, tmp_path, tag="run"), res


def test_load_matches_result(run_dir):
    d, res = run_dir
    run = load_run(d)
    assert np.array_equal(run.arrays["evac_step"], res.evac_step)
    assert run.summary["evacuation_steps"] == res.evacuation_steps
    assert run.exit.sum() == 1
    ids, ys, xs = run.positions_at(0)
    assert len(ids) == 10 and not run.wall[ys, xs].any()


def test_plots_and_animation(run_dir):
    d, _ = run_dir
    assert report(d).exists()
    assert animate(d, d / "a.gif", fps=5, show_dynamic=True).stat().st_size > 0
    assert animate(d, d / "b.gif", fps=5, show_grid=True).stat().st_size > 0


def test_scan_plot(tmp_path):
    import yaml
    from caevac.scan import run_scan
    base = {k: v for k, v in CFG.items() if k != "simulation"}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "scan.yaml").write_text(yaml.safe_dump(
        {"base": "base.yaml", "n_seeds": 2, "processes": 1,
         "parameters": {"model.k_S": [1.0, 3.0], "model.mu": [0.0, 0.5]}}))
    out = run_scan(tmp_path / "scan.yaml", tmp_path / "out")
    runs, agg, _ = load_scan(out)
    assert len(runs) == 8 and isinstance(agg[0]["model.k_S"], float)
    assert plot_scan(out, "model.k_S", hue="model.mu").exists()


def test_animation_without_ffmpeg(run_dir, monkeypatch):
    """ffmpeg が無い環境では，既定で gif を作り，mp4 の指定には分かりやすいエラーを出す．"""
    import analysis.animate as A
    d, _ = run_dir
    monkeypatch.setattr(A, "ffmpeg_available", lambda: False)
    assert A.animate(d, fps=5).name == "animation.gif"
    with pytest.raises(RuntimeError, match="ffmpeg"):
        A.animate(d, d / "a.mp4")


def test_units_conversion(run_dir):
    from analysis.units import Units, convert_metric
    d, res = run_dir
    u = Units(sec_per_step=0.5, m_per_cell=0.4)
    run = load_run(d, u)
    assert run.time[-1] == pytest.approx(res.n_steps * 0.5)
    assert u.free_speed == pytest.approx(0.8)
    v, label = convert_metric("evacuation_steps", [10, 20], u)
    assert list(v) == [5.0, 10.0] and "[s]" in label
    v, _ = convert_metric("flow_10_90_per_step", [0.5], u)
    assert v[0] == pytest.approx(1.0)  # 0.5 人/step = 1 人/s
    with pytest.raises(ValueError):
        Units(sec_per_step=0)
