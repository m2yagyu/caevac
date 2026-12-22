"""パラメータスキャン．

スキャン設定（YAML）の例:
    base: room_single_exit.yaml      # 基準の設定（このファイルからの相対パス）
    name: scan_kS_mu
    n_seeds: 10                      # 各パラメータ点での試行回数
    seed0: 1000                      # 試行 i の乱数シード = seed0 + i
    processes: 4                     # 並列プロセス数（1 なら逐次）
    overrides:                       # 基準設定の上書き（全試行に共通）
      simulation.record_trajectory: false
    parameters:                      # 直積で全組合せを計算
      model.k_S: [0.5, 1, 2, 4]
      model.mu: [0.0, 0.3, 0.6]

出力:
    runs.csv      : 1 試行 1 行（パラメータ，seed，summary の各指標）
    aggregate.csv : パラメータ点ごとの平均・標準偏差・標準誤差
    scan.yaml     : 使用したスキャン設定と基準設定
"""
from __future__ import annotations

import csv
import datetime as _dt
import itertools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from . import config as C
from .io import run_config, summarize

# 計算本体はステップ・セル単位だけを扱う（秒への換算は analysis 側）
METRICS = ["evacuation_steps", "mean_evac_step", "flow_10_90_per_step"]


def _one(args):
    cfg, base_dir = args
    _, res = run_config(cfg, base_dir)
    return summarize(res, cfg)


def build_jobs(scan_cfg: dict, base_cfg: dict, base_dir: Path):
    keys = list(scan_cfg["parameters"].keys())
    values = [scan_cfg["parameters"][k] for k in keys]
    n_seeds = int(scan_cfg.get("n_seeds", 1))
    seed0 = int(scan_cfg.get("seed0", 0))
    jobs, rows = [], []
    for combo in itertools.product(*values):
        for i in range(n_seeds):
            cfg = C.deep_merge(base_cfg, {})
            for k, v in zip(keys, combo):
                C.set_dotted(cfg, k, v)
            cfg["seed"] = seed0 + i
            C.validate(cfg)
            jobs.append((cfg, base_dir))
            rows.append({**dict(zip(keys, combo)), "seed": cfg["seed"]})
    return keys, jobs, rows


_SCAN_KEYS = {"base", "name", "n_seeds", "seed0", "processes", "overrides", "parameters"}


def validate_scan(sc) -> None:
    """スキャン設定の誤りを見つけたら ConfigError を出す．"""
    if not isinstance(sc, dict):
        raise C.ConfigError(f"スキャン設定が 'キー: 値' の形になっていません{C._HINT}")
    for k in sc:
        if k not in _SCAN_KEYS:
            raise C._unknown(k, _SCAN_KEYS)
    for k in ("base", "parameters"):
        if k not in sc:
            raise C.ConfigError(f"スキャン設定に '{k}' がありません")
    if not isinstance(sc["base"], str):
        raise C.ConfigError(f"base には基準の設定ファイル名を書いてください（今の値: {sc['base']!r}）")
    params = sc["parameters"]
    if not isinstance(params, dict) or not params:
        raise C.ConfigError("parameters の下に '  model.k_S: [1.0, 2.0]' のように字下げして書いてください")
    for k, v in params.items():
        if not isinstance(v, list) or not v:
            raise C.ConfigError(f"parameters の {k} は [1.0, 2.0] のようにリストで書いてください"
                                f"（値が 1 つでも [2.0] とする．今の値: {v!r}）")
    for k in ("n_seeds", "processes"):
        if k in sc and not (C._INT[0](sc[k]) and sc[k] >= 1):
            raise C.ConfigError(f"{k} は 1 以上の整数で書いてください（今の値: {sc[k]!r}）{C._HINT}")
    if "seed0" in sc and not (C._INT[0](sc["seed0"]) and sc["seed0"] >= 0):
        raise C.ConfigError(f"seed0 は 0 以上の整数で書いてください（今の値: {sc['seed0']!r}）")
    if sc.get("overrides") is not None and not isinstance(sc["overrides"], dict):
        raise C.ConfigError("overrides の下には '  simulation.record_trajectory: false' のように字下げして書いてください")


def load_scan_config(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            sc = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise C.ConfigError(f"スキャン設定 {path} の書式（YAML）が正しくありません{C._HINT}\n{e}") from None
    validate_scan(sc)
    return sc


def run_scan(scan_path: str | Path, out_root: str | Path | None = None) -> Path:
    scan_path = Path(scan_path)
    scan_cfg = load_scan_config(scan_path)
    base_cfg, base_dir = C.load(scan_path.parent / scan_cfg["base"])
    for k, v in (scan_cfg.get("overrides") or {}).items():
        C.set_dotted(base_cfg, k, v)
    keys, jobs, rows = build_jobs(scan_cfg, base_cfg, base_dir)

    procs = int(scan_cfg.get("processes", 1))
    print(f"{len(jobs)} 試行を実行します（{procs} プロセス）")
    if procs > 1:
        # OS によらず同じ動作になるよう spawn 方式を使う（macOS の既定と同じ）
        with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as ex:
            summaries = list(ex.map(_one, jobs, chunksize=1))
    else:
        summaries = [_one(j) for j in jobs]

    full = [{**r, **s} for r, s in zip(rows, summaries)]
    agg = aggregate(full, keys)

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_root = Path(out_root if out_root is not None else base_cfg["output"]["dir"])
    out = out_root / f"{scan_cfg.get('name', 'scan')}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scan.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({"scan": scan_cfg, "base_config": base_cfg}, f,
                       allow_unicode=True, sort_keys=False)

    cols = keys + ["seed", "n_initial", "n_evacuated", "completed", "n_steps"] + METRICS
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(full)

    with open(out / "aggregate.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)
    print(f"結果を保存しました: {out}")
    return out


def aggregate(full: list[dict], keys: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in full:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for combo, rs in groups.items():
        row = dict(zip(keys, combo))
        row["n_runs"] = len(rs)
        done = [r for r in rs if r["completed"]]
        row["n_completed"] = len(done)
        for m in METRICS:
            # 未完了の試行（evacuation_steps = -1 など）は平均に入れない
            v = np.array([r[m] for r in done if r.get(m) is not None], dtype=float)
            row[f"{m}_mean"] = float(v.mean()) if len(v) else None
            row[f"{m}_std"] = float(v.std(ddof=1)) if len(v) > 1 else None
            row[f"{m}_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
        out.append(row)
    return out
