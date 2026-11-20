#!/usr/bin/env python3
"""Synthetic calibration scene for e with large spheres instead of tubes (2026-10-23 check):
sets A and B of n closed UV spheres each (m slices, s stacks, 2m(s-1) triangles), radius r,
uniform in a cube of side S, plus insert.off and warmup.off for --update-experiment with
RTSJ_UPDATE_WARMUP. Defaults match calib_u2 (50k triangles, surface area ~ one tube). 9 significant digits.
usage: calib_bigspheres.py <out dir> <n per set> <m> <s> <r> <S> <seed>"""
import sys, os, numpy as np
out, n, m, s, r, S, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
rng = np.random.default_rng(seed)
th = np.arange(1, s) * np.pi / s; ph = np.arange(m) * 2 * np.pi / m
V = np.vstack([[0, 0, 1], np.c_[(np.sin(th)[:, None] * np.cos(ph)).ravel(), (np.sin(th)[:, None] * np.sin(ph)).ravel(), np.repeat(np.cos(th), m)], [0, 0, -1]])
ring = lambda i, j: 1 + i * m + j % m
F = [(0, ring(0, j), ring(0, j + 1)) for j in range(m)]
for i in range(s - 2):
    for j in range(m):
        F += [(ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)), (ring(i, j), ring(i + 1, j + 1), ring(i, j + 1))]
F += [(len(V) - 1, ring(s - 2, j + 1), ring(s - 2, j)) for j in range(m)]
F = np.array(F)
def write(path):
    v = V * r + rng.uniform(0, S, 3)
    with open(path, "w") as h:
        h.write(f"OFF\n{len(v)} {len(F)} 0\n" + "".join("%.9g %.9g %.9g\n" % tuple(p) for p in v) + "".join("3 %d %d %d\n" % tuple(f) for f in F))
for st in ("A", "B"):
    os.makedirs(f"{out}/{st}", exist_ok=True)
    for i in range(n): write(f"{out}/{st}/{st.lower()}_{i:05d}.off")
write(f"{out}/insert.off"); write(f"{out}/warmup.off")
print(f"{n} spheres per set, {len(F)} triangles each, radius {r}, cube {S}, seed {seed}")
