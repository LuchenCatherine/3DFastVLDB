#!/usr/bin/env python3
"""Synthetic calibration scene for alpha, v4: interleaved thin tubes, the regime in which the
batch boxes a ray overlaps change with K in real data (elongated partitioned objects whose
owned batches stretch along the object and overlap its neighbours). Sets A and B: n straight
closed tubes each (rings of 8 vertices, capped), length L, radius r, ~tris triangles, random
directions through a cube of side S. Edges are short (mesh edges), like real rays. Also
writes one extra A tube (insert.off) for --update-experiment. 9 significant digits.
usage: calib_tubes.py <out dir> <n per set> <tris per tube> <L> <r> <S> <seed>"""
import sys, os, numpy as np
out, n, tris, L, r, S, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
rng = np.random.default_rng(seed); sides = 8; rings = max(2, tris // (2 * sides) + 1)

def tube():
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); w = np.cross(d, u)
    c = rng.uniform(0, S, 3); t = np.linspace(-L / 2, L / 2, rings)
    ang = np.arange(sides) * 2 * np.pi / sides
    V = (c + t[:, None, None] * d + r * (np.cos(ang)[None, :, None] * u + np.sin(ang)[None, :, None] * w)).reshape(-1, 3)
    F = []
    for i in range(rings - 1):
        for j in range(sides):
            a, b, c2, e = i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + j, (i + 1) * sides + (j + 1) % sides
            F += [(a, b, e), (a, e, c2)]
    n0, n1 = len(V), len(V) + 1
    V = np.vstack([V, c - d * L / 2, c + d * L / 2])
    for j in range(sides):
        F += [(n0, (j + 1) % sides, j), (n1, (rings - 1) * sides + j, (rings - 1) * sides + (j + 1) % sides)]
    return V, np.array(F)

def write(path, V, F):
    with open(path, "w") as h:
        h.write(f"OFF\n{len(V)} {len(F)} 0\n" + "".join("%.9g %.9g %.9g\n" % tuple(p) for p in V) + "".join("3 %d %d %d\n" % tuple(f) for f in F))
for s in ("A", "B"):
    os.makedirs(f"{out}/{s}", exist_ok=True)
    for i in range(n): write(f"{out}/{s}/{s.lower()}_{i:05d}.off", *tube())
write(f"{out}/insert.off", *tube())
print(f"{n} tubes per set, {2 * sides * (rings - 1) + 2 * sides} triangles each, L={L}, r={r}, cube {S}, seed {seed}")
