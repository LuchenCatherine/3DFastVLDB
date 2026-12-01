#!/usr/bin/env python3
"""Synthetic calibration scene for the small-object update constants c' and d': n closed
spheres (octahedron subdivided twice, 128 triangles) of radius r, uniform in a cube of side S
(set A), 1,000 more as the query side (set B), and two extra spheres, insert.off and
warmup.off, for --update-experiment with RTSJ_UPDATE_WARMUP. 9 significant digits.
usage: calib_spheres.py <out dir> <n> <r> <S> <seed>"""
import sys, os, numpy as np
out, n, r, S, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
rng = np.random.default_rng(seed)
V = [np.array(v, float) for v in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
F = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
for _ in range(2):
    mid = {}
    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            p = V[a] + V[b]; V.append(p / np.linalg.norm(p)); mid[k] = len(V) - 1
        return mid[k]
    F = [t for a, b, c in F for t in ((a, m(a, b), m(c, a)), (b, m(b, c), m(a, b)), (c, m(c, a), m(b, c)), (m(a, b), m(b, c), m(c, a)))]
V = np.array(V); F = np.array(F)
def write(path):
    v = V * r + rng.uniform(0, S, 3)
    with open(path, "w") as h:
        h.write(f"OFF\n{len(v)} {len(F)} 0\n" + "".join("%.9g %.9g %.9g\n" % tuple(p) for p in v) + "".join("3 %d %d %d\n" % tuple(f) for f in F))
for s, cnt in (("A", n), ("B", 1000)):
    os.makedirs(f"{out}/{s}", exist_ok=True)
    for i in range(cnt): write(f"{out}/{s}/{s.lower()}_{i:06d}.off")
write(f"{out}/insert.off"); write(f"{out}/warmup.off")
print(f"{n} spheres of {len(F)} triangles, radius {r}, cube {S}, seed {seed}")
