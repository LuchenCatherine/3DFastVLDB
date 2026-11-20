#!/usr/bin/env python3
"""Fit the machine constants of the capacity model (paper Sec. calibration) from the logs
of calibrate.sh and write them as a shell file that config.sh sources.

  u1 (60,000 spheres of 128 triangles, shared capacity sweep), timed insertion after the warm-up:
     U = a' + c' * (rebuilt triangles) + d' * (batches)              -> c', d'   (Eq. update-shared)
     set-A accel-build = b0 + b1 * (batches)                         -> b1       (Eq. build)
  u3 (200+200 spheres of 49,920 triangles, owned capacity sweep):
     U = a'' + e * (new owned batches)                               -> e        (Eq. update-owned)
Medians over repeats per K. Only c', d', b1 are used by the code (Eq. kstar); e is reported
for the paper.
usage: fit_constants.py <calibration log dir> [<output .sh>]"""
import sys, glob, re, statistics as st, collections
import numpy as np

logs = sys.argv[1]
INS = re.compile(r"INCREMENTAL ADD[^:]*:.*?\((\d+) leaf/leaves, \d+ units, (\d+) triangles\).*?"
                 r"TOTAL=([\d.e+-]+)s \(new N=\d+, numBatches=(\d+)\)")
BUILD = re.compile(r"preprocess breakdown \(set A\).*?accel-build: ([\d.e+-]+)s")
NB = re.compile(r"\[buildBatchedGAS timing breakdown\] N=\d+ numBatches=(\d+)")

def rows(scene):
    """{K: medians of (new batches, rebuilt triangles, U s, batches after, build s, batches at build)}"""
    D = collections.defaultdict(list)
    for p in glob.glob(f"{logs}/{scene}_K*_r*.log"):
        k = int(re.search(r"_K(\d+)_r", p).group(1)); t = open(p, errors="ignore").read()
        a = INS.search(t[t.find("#update: ---- insert "):]); b = BUILD.search(t); n = NB.search(t)
        if a and b and n:
            D[k].append((int(a.group(1)), int(a.group(2)), float(a.group(3)), int(a.group(4)),
                         float(b.group(1)), int(n.group(1))))
    if not D: sys.exit(f"no complete {scene} logs in {logs}")
    return {k: tuple(st.median(x) for x in zip(*v)) + (len(v),) for k, v in sorted(D.items())}

def lsq(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()

u1 = rows("u1")
print("u1  K: (repeats, rebuilt tris, batches, U ms, build ms)")
print("   " + " ".join(f"{k}:({v[6]},{v[1]:.0f},{v[3]:.0f},{v[2]*1e3:.3f},{v[4]*1e3:.1f})" for k, v in u1.items()))
V = np.array(list(u1.values()))
(a1, c, d), r2u = lsq(np.c_[np.ones(len(V)), V[:, 1], V[:, 3]], V[:, 2])
(b0, b1), r2b = lsq(np.c_[np.ones(len(V)), V[:, 5]], V[:, 4])
print(f"u1 update fit: a'={a1*1e3:.3f} ms  c'={c:.3e} s/tri  d'={d:.3e} s/batch  (R2 {r2u:.3f})")
print(f"u1 build fit:  b0={b0*1e3:.1f} ms  b1={b1:.3e} s/GAS  (R2 {r2b:.3f})")

e = None
if glob.glob(f"{logs}/u3_K*_r*.log"):
    u3 = rows("u3")
    print("u3  K: (repeats, new batches, U ms) " + " ".join(f"{k}:({v[6]},{v[0]:.0f},{v[2]*1e3:.3f})" for k, v in u3.items()))
    # all K as in the paper; K=1 takes the single-unit insert path, so also without it
    for lo in (1, 2):
        W = np.array([v for k, v in u3.items() if k >= lo])
        (a3, e_lo), r2_lo = lsq(np.c_[np.ones(len(W)), W[:, 0]], W[:, 2])
        print(f"u3 fit (K>={lo}): a''={a3*1e3:.3f} ms  e={e_lo*1e3:.3f} ms/new batch  (R2 {r2_lo:.3f})")
        if lo == 1: e, r2e = e_lo, r2_lo

if min(c, d, b1) <= 0:
    sys.exit("a fitted constant is not positive; inspect the logs before using them")
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as h:
        h.write(f"# machine constants fitted by fit_constants.py from {logs}\n")
        h.write(f"# R2: update {r2u:.3f}, build {r2b:.3f}" + (f"; e = {e:.3e} s/new owned batch (paper only)" if e else "") + "\n")
        h.write(f"export RTSJ_KSTAR_C={c:.3e}\nexport RTSJ_KSTAR_D={d:.3e}\nexport RTSJ_KSTAR_B1={b1:.3e}\n")
    print(f"wrote {sys.argv[2]}")
