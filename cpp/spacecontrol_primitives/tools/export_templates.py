#!/usr/bin/env python3
"""Export SpaceControl superquadric templates (.npz) to CSV for the C++ demo.

Local only (reads the cloned repo); no network. Requires numpy.

Usage: python tools/export_templates.py [repo_dir] [out_dir]
CSV columns: id, sx,sy,sz, e1,e2, tx,ty,tz, r0..r8 (row-major rotation).
"""
import os, sys

import numpy as np


def main():
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else "cpp/spacecontrol_primitives/templates"
    src = os.path.join(repo, "gui", "superquadrics")
    if not os.path.isdir(src):
        raise SystemExit(f"SpaceControl superquadric directory not found: {src}")
    os.makedirs(out, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith("_sq.npz"):
            continue
        d = np.load(os.path.join(src, name), allow_pickle=False)
        scales, shapes = d["scales"], d["shapes"]
        rots, trans = d["rotations"], d["translations"]
        target = os.path.join(out, name.replace("_sq.npz", ".csv"))
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write("# id, sx,sy,sz, e1,e2, tx,ty,tz, r0..r8 (row-major)\n")
            for i in range(len(scales)):
                row = [i, *scales[i].tolist(), *shapes[i].tolist(), *trans[i].tolist(),
                       *rots[i].reshape(-1).tolist()]
                f.write(",".join(repr(float(x)) if j else str(int(x)) for j, x in enumerate(row)) + "\n")
        print("wrote", target)


if __name__ == "__main__":
    main()
