"""可視化・解析のコマンドライン（保存された結果だけを読む）:

    python -m analysis plot     results/<run_dir>
    python -m analysis animate  results/<run_dir> [-o anim.gif --fps 10 --every 2 --dynamic]
    python -m analysis plotscan results/<scan_dir> --x model.k_S [--y evacuation_steps --hue model.mu]
"""
import argparse


def main(argv=None):
    from .units import DEFAULT, Units

    # 実時間・実寸法への換算係数（全コマンド共通）
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sec-per-step", type=float, default=DEFAULT.sec_per_step,
                        help=f"1 ステップあたりの時間 [s]（既定 {DEFAULT.sec_per_step}）")
    common.add_argument("--m-per-cell", type=float, default=DEFAULT.m_per_cell,
                        help=f"セルの一辺 [m]（既定 {DEFAULT.m_per_cell}）")

    p = argparse.ArgumentParser(prog="analysis")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plot", parents=[common], help="静的FFと避難完了曲線（run_dir/overview.png）")
    pl.add_argument("run_dir")

    a = sub.add_parser("animate", parents=[common], help="アニメーション（mp4 / gif）")
    a.add_argument("run_dir")
    a.add_argument("-o", "--output", default=None,
                   help="出力ファイル（.mp4 / .gif）．省略時は ffmpeg があれば mp4，無ければ gif")
    a.add_argument("--fps", type=int, default=10)
    a.add_argument("--every", type=int, default=1, help="何ステップおきに描くか")
    a.add_argument("--dynamic", action="store_true", help="動的FF（足跡）を重ねる")
    a.add_argument("--grid", action="store_true", help="セルの境界に薄いグリッド線を引く")

    ps = sub.add_parser("plotscan", parents=[common], help="スキャン結果（平均 ± 標準誤差）")
    ps.add_argument("scan_dir")
    ps.add_argument("--x", required=True)
    ps.add_argument("--y", default="evacuation_steps")
    ps.add_argument("--hue", default=None)
    ps.add_argument("--raw", action="store_true", help="秒に直さずステップ単位のまま描く")

    args = p.parse_args(argv)
    units = Units(sec_per_step=args.sec_per_step, m_per_cell=args.m_per_cell)
    if args.cmd == "plot":
        from .plots import report
        print(report(args.run_dir, units))
    elif args.cmd == "animate":
        from .animate import animate
        print(animate(args.run_dir, args.output, fps=args.fps, every=args.every,
                      show_dynamic=args.dynamic, units=units, show_grid=args.grid))
    elif args.cmd == "plotscan":
        from .plots import plot_scan
        print(plot_scan(args.scan_dir, args.x, args.y, args.hue,
                        units=None if args.raw else units))


if __name__ == "__main__":
    main()
