"""KS2002 の arXiv 原稿の EPS から，図 5(b), 7(a), 7(b), 8(a) の曲線の値を CSV に書き出す．
usage: build_csv.py <eps_dir> <out.csv>"""
import re, subprocess, sys
src, out = sys.argv[1], sys.argv[2]
P = __file__.replace("build_csv.py", "eps_paths.py")
def curves(fig):
    txt = subprocess.run([sys.executable, "-I", P, f"{src}/kirchner_fig{fig}.eps"], capture_output=True, text=True).stdout
    res = {}
    for ln in txt.splitlines():
        m = re.match(r"#\d+ dash=(\[[^\]]*\]) .* n=(\d+): (.*)", ln)
        if m and int(m.group(2)) >= 11:
            res.setdefault(m.group(1), [tuple(map(float, p.strip("()").split(","))) for p in m.group(3).split()])
    return res
DASH = {"[]": 0, "[4 8]": 1, "[20 20]": 2}
spec = [  # fig, x 名, 線種 -> (k_S, alpha, delta)
    ("5b", "k_D", [(0.4, 0.3, 0.3), (1.0, 0.3, 0.3), (10.0, 0.3, 0.3)]),
    ("7a", "k_D", [(0.4, 0.3, 0.3), (0.4, 0.1, 0.3), (0.4, 0.0, 0.3)]),
    ("7b", "k_D", [(0.4, 0.0, 0.2), (0.4, 0.0, 0.3), (0.4, 0.0, 0.4)]),
    ("8a", "alpha", [(0.4, None, 0.2), (0.4, None, 0.4)]),
]
with open(out, "w") as f:
    f.write("figure,k_S,k_D,alpha,delta,T\n")
    for fig, xname, legend in spec:
        for dash, pts in curves(fig).items():
            ks, a, d = legend[DASH[dash]]
            for x, y in pts:
                x = round(x, 1)
                kd, al = (x, a) if xname == "k_D" else (0.4, x)
                f.write(f"{fig},{ks},{kd},{al},{d},{y:.0f}\n")
print(open(out).read().count("\n") - 1, "rows")
