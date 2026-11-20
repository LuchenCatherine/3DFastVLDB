#!/usr/bin/env python3
"""Merge a folder of per-object OFF files (sorted by name, same order our engine
loads them) into ONE multi-object OBJ for pierce_preprocess. Vertex coordinate
tokens are copied verbatim (no float re-formatting). OBJ face indices are GLOBAL
across the file, so each object's indices get a running vertex offset (+1).
Polygons with >3 vertices are fan-triangulated. Self-checks index ranges.
usage: off_folder_to_obj.py <off_dir> <out.obj>"""
import os, sys
src, out = sys.argv[1], sys.argv[2]
files = sorted(f for f in os.listdir(src) if f.endswith('.off'))
voff = 0; ntri = 0
with open(out, 'w') as fo:
    fo.write(f"# merged from {src}\n# Objects: {len(files)}\n")
    for fn in files:
        toks = open(os.path.join(src, fn)).read().split('\n')
        lines = [l for l in (x.strip() for x in toks) if l and not l.startswith('#')]
        assert lines[0].startswith('OFF'), fn
        hdr = lines[0][3:].split() or lines[1].split()
        start = 1 if lines[0][3:].split() else 2
        nv, nf = int(hdr[0]), int(hdr[1])
        fo.write(f"o {fn[:-4]}\n")
        for l in lines[start:start + nv]:
            x = l.split(); fo.write(f"v {x[0]} {x[1]} {x[2]}\n")
        lo, hi = 1 << 62, -1
        for l in lines[start + nv:start + nv + nf]:
            x = l.split(); k = int(x[0]); idx = [int(t) for t in x[1:1 + k]]
            lo = min(lo, min(idx)); hi = max(hi, max(idx))
            for j in range(1, k - 1):
                fo.write(f"f {idx[0]+voff+1} {idx[j]+voff+1} {idx[j+1]+voff+1}\n"); ntri += 1
        assert lo >= 0 and hi < nv, (fn, lo, hi, nv)   # local indices in range -> global range = [voff+1, voff+nv]
        voff += nv
print(f"{out}: {len(files)} objects, {voff} vertices, {ntri} triangles")
