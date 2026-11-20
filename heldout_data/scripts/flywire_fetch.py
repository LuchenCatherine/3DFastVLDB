#!/usr/bin/env python3
"""Held-out FlyWire dataset: Drosophila Kenyon cells from the public FlyWire 783 release
(static 'flat_783' segmentation, no authentication), full-resolution meshes (lod 0).
Set A (indexed, updated): 102 right-hemisphere KCab cells (100 indexed + 1 insertion target
+ 1 warm-up); set B (query): 100 right KCg-m cells. Sampled with a fixed seed from
Supplemental_file1_neuron_annotations.tsv. Vertices written with 9 significant digits
(FlyWire coordinates are in nm, up to ~1e6; 6 digits would truncate them).
usage: flywire_fetch.py <data dir containing raw/neuron_annotations.tsv>"""
import sys, os, pandas as pd
from fafbseg import flywire
D = sys.argv[1]
a = pd.read_csv(f"{D}/raw/neuron_annotations.tsv", sep="\t", dtype={"root_id": "int64"}, low_memory=False)
right = a[(a.cell_class == "Kenyon_Cell") & (a.side == "right")]
sets = {"A": right[right.cell_type == "KCab"].sample(102, random_state=783).root_id.tolist(),
        "B": right[right.cell_type == "KCg-m"].sample(100, random_state=783).root_id.tolist()}
def write_off(path, m):
    with open(path, "w") as f:
        f.write(f"OFF\n{len(m.vertices)} {len(m.faces)} 0\n")
        for v in m.vertices: f.write("%.9g %.9g %.9g\n" % tuple(v))
        for t in m.faces: f.write("3 %d %d %d\n" % tuple(t))
for s, ids in sets.items():
    os.makedirs(f"{D}/{s}", exist_ok=True)
    for i, rid in enumerate(ids):
        p = f"{D}/{s}/kc_{i:03d}_{rid}.off"
        if os.path.exists(p): continue
        m = flywire.get_mesh_neuron(int(rid), dataset="flat_783", lod=0)
        write_off(p + ".tmp", m); os.rename(p + ".tmp", p)
        print(s, i, rid, len(m.faces), flush=True)
