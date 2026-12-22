"""xmgr EPS の折れ線（m/l ... stroke）を，目盛りラベルから求めた座標変換でデータ座標に直して表示する．"""
import re, sys
import numpy as np

def ticks(lines):
    """'X Y translate' の直後に '(label) CS'（x 軸）/ '(label) RJ'（y 軸）があるものを集める．"""
    xs, ys = [], []
    for i, ln in enumerate(lines):
        m = re.match(r"\s*(-?\d+) (-?\d+) translate", ln)
        if not m:
            continue
        for j in range(i + 1, min(i + 5, len(lines))):
            t = re.match(r"\((-?[\d.]+)\) (CS|RJ)", lines[j])
            if t:
                (xs if t.group(2) == "CS" else ys).append((float(t.group(1)), int(m.group(1)), int(m.group(2))))
                break
    return xs, ys

def fit(pairs):
    v = np.array(pairs, float)
    a, b = np.polyfit(v[:, 1], v[:, 0], 1)
    return lambda p: a * p + b

def main(path):
    lines = open(path, encoding="latin-1").read().splitlines()
    xt, yt = ticks(lines)
    fx = fit([(v, X) for v, X, _ in xt])
    fy = fit([(v, Y) for v, _, Y in yt])
    cur, dash, color, out = [], "[]", "0 0 0", []
    for ln in lines:
        s = ln.strip()
        m = re.match(r"(-?\d+) (-?\d+) ([ml])$", s)
        if m:
            X, Y = int(m.group(1)), int(m.group(2))
            if m.group(3) == "m" and cur:
                out.append((dash, color, cur)); cur = []
            cur.append((X, Y))
        elif s == "stroke":
            if cur:
                out.append((dash, color, cur)); cur = []
        elif s.endswith("setdash"):
            dash = s.split("]")[0] + "]"
        elif s.endswith("setrgbcolor"):
            color = " ".join(s.split()[:3])
    for k, (d, c, pts) in enumerate(out):
        if len(pts) < 2:
            continue
        data = [(round(fx(X), 3), round(fy(Y), 1)) for X, Y in pts]
        print(f"#{k} dash={d} color={c} n={len(pts)}: " + " ".join(f"({x:g},{y:g})" for x, y in data))

main(sys.argv[1])
