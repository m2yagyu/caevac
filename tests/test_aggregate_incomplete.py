"""max_steps 以内に完了しなかった試行が aggregate.csv の平均に混ざらないこと．"""
import csv

import yaml

from caevac.scan import aggregate, run_scan


def test_aggregate_ignores_incomplete_runs():
    full = [
        {"p": 1.0, "completed": True,  "evacuation_steps": 300, "mean_evac_step": 150.0, "flow_10_90_per_step": 0.5},
        {"p": 1.0, "completed": True,  "evacuation_steps": 310, "mean_evac_step": 160.0, "flow_10_90_per_step": 0.4},
        {"p": 1.0, "completed": False, "evacuation_steps": -1,  "mean_evac_step": 50.0,  "flow_10_90_per_step": 0.1},
    ]
    (row,) = aggregate(full, ["p"])
    assert row["n_runs"] == 3 and row["n_completed"] == 2
    assert row["evacuation_steps_mean"] == 305.0
    assert row["mean_evac_step_mean"] == 155.0


def test_scan_all_incomplete_gives_empty_mean(tmp_path):
    base = {"geometry": {"room": {"width": 10, "height": 10,
                                  "exits": [{"side": "left", "center": 5}]}},
            "pedestrians": {"number": 40}, "simulation": {"max_steps": 20}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "scan.yaml").write_text(yaml.safe_dump(
        {"base": "base.yaml", "n_seeds": 2, "processes": 1,
         "parameters": {"model.k_S": [1.0]}}))
    out = run_scan(tmp_path / "scan.yaml", tmp_path / "out")
    with open(out / "aggregate.csv", encoding="utf-8") as f:
        (row,) = list(csv.DictReader(f))
    assert row["n_completed"] == "0"
    assert row["evacuation_steps_mean"] == ""   # -1.0 ではなく空欄
