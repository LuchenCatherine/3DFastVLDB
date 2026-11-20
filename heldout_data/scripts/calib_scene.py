#!/usr/bin/env python3
"""Synthetic calibration scene for alpha (cost per ray / batch-box overlap), in the manner of a
database cost-model calibrator: the data are generated, not taken from any dataset.
Set A: n_a thin rods (closed triangular prisms, 8 triangles) of length len_a in random
directions, uniform in a cube of side 100; set B: n_b needles of length len_b likewise; their
edges are the traced rays. Grouping A's rods into batches of K makes batch boxes grow and
overlap, so the number of batch boxes a B ray overlaps changes strongly with K while the
triangles, rays and hits stay the same. Also writes one extra rod (insert.off) for
--update-experiment. 9 significant digits.
usage: calib_scene.py <out dir> <n_a> <n_b> <len_a> <len_b> <seed>"""
import sys, os, numpy as np
out, na, nb, la, lb, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
rng = np.random.default_rng(seed)
F = np.array([[0, 1, 2], [3, 5, 4], [0, 3, 1], [1, 3, 4], [1, 4, 2], [2, 4, 5], [2, 5, 0], [0, 5, 3]])

def prism(center, length, width):
    d = rng.normal(size=3); d /= np.linalg.norm(d)
    u = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u); w = np.cross(d, u)
    ring = [width * (np.cos(a) * u + np.sin(a) * w) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
    a, b = center - d * length / 2, center + d * length / 2
    return np.array([a + r for r in ring] + [b + r for r in ring])

def write(path, v):
    with open(path, "w") as h:
        h.write(f"OFF\n6 8 0\n" + "".join("%.9g %.9g %.9g\n" % tuple(p) for p in v) + "".join("3 %d %d %d\n" % tuple(t) for t in F))
for s, n, L in (("A", na, la), ("B", nb, lb)):
    os.makedirs(f"{out}/{s}", exist_ok=True)
    for i in range(n): write(f"{out}/{s}/{s.lower()}_{i:07d}.off", prism(rng.uniform(0, 100, 3), L, 0.05))
write(f"{out}/insert.off", prism(rng.uniform(0, 100, 3), la, 0.05))
print(f"A {na} rods of length {la}, B {nb} needles of length {lb}, seed {seed}")
