"""計算本体のコマンドライン（計算と保存だけを行う．図は analysis で作る）:

    python -m caevac run  configs/room_single_exit.yaml [--set model.k_S=3 --set seed=5]
    python -m caevac scan configs/scan_kS_mu.yaml
"""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from . import config as C
from .io import run_config, save, summarize


def _parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)  # 数値・真偽値・リストを解釈
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="caevac")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="1 回計算して保存する")
    r.add_argument("config")
    r.add_argument("--set", action="append", help="設定の上書き 例: model.k_S=3")
    r.add_argument("--out", default=None, help="出力先ルート（既定は output.dir）")

    s = sub.add_parser("scan", help="パラメータスキャン")
    s.add_argument("scan_config")
    s.add_argument("--out", default=None)

    args = p.parse_args(argv)
    try:
        _dispatch(args)
    except (ValueError, FileNotFoundError) as e:
        # 設定の誤りなどは，Python のエラー表示（Traceback）ではなくメッセージだけを出す
        print(f"エラー: {e}", file=sys.stderr)
        sys.exit(1)


def _dispatch(args):
    if args.cmd == "run":
        cfg, base_dir = C.load(args.config)
        for k, v in _parse_set(args.set).items():
            C.set_dotted(cfg, k, v)
        C.validate(cfg)
        sim, res = run_config(cfg, base_dir)
        out = save(sim, res, cfg, args.out)
        print(json.dumps(summarize(res, cfg), indent=2, ensure_ascii=False))
        print(f"保存先: {out}")
    elif args.cmd == "scan":
        from .scan import run_scan
        run_scan(args.scan_config, args.out)


if __name__ == "__main__":
    main()
