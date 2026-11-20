#!/usr/bin/env python3
"""Test dataset T1 of paper_experiments/2026-10-19_final_test/TEST_PROTOCOL.md: a Thingi10K
scene. Closed, manifold Thingi10K meshes with 500..200,000 faces; 1,502 sampled for set A
and 500 others for set B (seed 10019); each scaled to a bounding-box diagonal uniform in
[5, 15], randomly rotated and placed uniformly in a cube of side 100 (same seed). Writes
<out>/A/*.off, <out>/B/*.off (9 significant digits) and <out>/insertions.txt naming the
small/large insertion targets and their warm-ups as the protocol defines them.
usage: thingi_scene.py <out dir> <thingi10k cache dir>"""
import sys, os, numpy as np, thingi10k
out, cache = sys.argv[1], sys.argv[2]
thingi10k.init(variant="npz", cache_dir=cache)
ds = thingi10k.dataset(closed=True, manifold=True, num_facets=(500, 200000))
ids = [int(x) for x in ds["file_id"]]; paths = list(ds["file_path"]); nf = [int(x) for x in ds["num_facets"]]
print(f"{len(ids)} meshes pass the filter", flush=True)
rng = np.random.default_rng(10019)
pick = rng.choice(len(ids), size=2002, replace=False)
sets = {"A": pick[:1502], "B": pick[1502:]}

def rotation(r):
    q = r.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
faces_of = {}
for s, idx in sets.items():
    os.makedirs(f"{out}/{s}", exist_ok=True)
    for i in idx:
        v, f = thingi10k.load_file(paths[i])
        v = np.asarray(v, float); f = np.asarray(f, np.int64)
        lo, hi = v.min(0), v.max(0); diag = np.linalg.norm(hi - lo)
        v = (v - (lo + hi) / 2) * (rng.uniform(5, 15) / max(diag, 1e-12))
        v = v @ rotation(rng).T + rng.uniform(0, 100, size=3)
        name = f"thing_{ids[i]:06d}.off"
        with open(f"{out}/{s}/{name}", "w") as h:
            h.write(f"OFF\n{len(v)} {len(f)} 0\n")
            h.write("".join("%.9g %.9g %.9g\n" % tuple(p) for p in v))
            h.write("".join("3 %d %d %d\n" % tuple(t) for t in f))
        if s == "A": faces_of[name] = len(f)
    print(s, len(idx), "written", flush=True)
srt = sorted(faces_of.items(), key=lambda kv: (kv[1], kv[0]))
small = [kv for kv in srt if kv[1] < 30000]; large = [kv for kv in srt if kv[1] >= 30000]
ms, ml = len(small) // 2, len(large) // 2
with open(f"{out}/insertions.txt", "w") as h:
    h.write(f"small {small[ms][0]} {small[ms][1]}\nsmall_warmup {small[ms + 1][0]} {small[ms + 1][1]}\n")
    h.write(f"large {large[ml][0]} {large[ml][1]}\nlarge_warmup {large[ml + 1][0]} {large[ml + 1][1]}\n")
    h.write(f"# set A: {len(srt)} meshes, {len(small)} under 30k faces, {len(large)} at least 30k\n")
print(open(f"{out}/insertions.txt").read())
