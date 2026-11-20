"""Generate vertex-seeded synthetic tissue blocks against the female HuBMAP corpus,
following the paper's description (Section 4.7, as in TICKET): a cuboid whose three
edge lengths are sampled log-uniformly between 1 mm and 5 cm, uniformly random
rotation, centred at a uniformly random vertex of a uniformly random structure.
usage: gen_blocks.py <n> <out_dir> <corpus_dir> [seed=20261013]   (writes tissue_block_0001.off, ...)"""
import glob, os, sys
import numpy as np
n, out = int(sys.argv[1]), sys.argv[2]
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 20261013)
C = sorted(glob.glob(os.path.join(sys.argv[3], "*.off")))

def verts(p):
    with open(p) as f:
        assert f.readline().strip() == "OFF"
        nv = int(f.readline().split()[0])
        return np.array([list(map(float, f.readline().split()[:3])) for _ in range(nv)])

def rot():  # uniform random rotation from a unit quaternion
    q = rng.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

# 8 corners (bit order x,y,z) and the 12 outward triangles of a cube
CORNERS = np.array([[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float) - 0.5
FACES = [(0,2,1),(1,2,3),(4,5,6),(5,7,6),(0,1,4),(1,5,4),(2,6,3),(3,6,7),(0,4,2),(2,4,6),(1,3,5),(3,7,5)]
os.makedirs(out, exist_ok=True)
cache = {}
for k in range(1, n + 1):
    s = C[rng.integers(len(C))]
    if s not in cache: cache[s] = verts(s)
    c = cache[s][rng.integers(len(cache[s]))]
    e = np.exp(rng.uniform(np.log(0.001), np.log(0.05), 3))
    v = (CORNERS * e) @ rot().T + c
    with open(os.path.join(out, f"tissue_block_{k:04d}.off"), "w") as f:
        f.write("OFF\n8 12 0\n")
        for p in v: f.write(f"{p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")
        for a, b, d in FACES: f.write(f"3 {a} {b} {d}\n")
print("wrote", n, "blocks to", out)
