#!/usr/bin/env python3
"""Split one of Pierce's multi-object sphere OBJ files ('o obj_i' groups, global
'f a b c' indices) into per-object OFF files for our engine (object_00000.off ...,
zero-padded so sorted order == OBJ order == Pierce's object ids). Coordinates are
copied verbatim. usage: obj_to_off_folder.py <in.obj> <out_dir>"""
import os, sys
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
objs = []; cur = None; vbase = 0; nv_total = 0
def flush():
    if cur is None: return
    name, verts, faces = cur
    with open(os.path.join(out, f"object_{len(objs):05d}.off"), 'w') as fo:
        fo.write(f"OFF\n{len(verts)} {len(faces)} 0\n"); fo.write(''.join(verts))
        fo.write(''.join(f"3 {a} {b} {c}\n" for a, b, c in faces))
    objs.append((name, len(verts), len(faces)))
with open(src) as f:
    for line in f:
        if line.startswith('v '):
            cur[1].append(line[2:]); nv_total += 1
        elif line.startswith('f '):
            idx = [int(t.split('/')[0]) - 1 - vbase for t in line.split()[1:]]
            assert all(0 <= i < len(cur[1]) for i in idx), (cur[0], idx)
            for j in range(1, len(idx) - 1): cur[2].append((idx[0], idx[j], idx[j + 1]))
        elif line.startswith('o ') or line.startswith('g '):
            flush(); vbase = nv_total; cur = (line.split()[1], [], [])
flush()
print(f"{src} -> {out}: {len(objs)} objects, {sum(o[1] for o in objs)} vertices, {sum(o[2] for o in objs)} triangles")
