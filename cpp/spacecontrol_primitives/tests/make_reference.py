#!/usr/bin/env python3
"""Generate reference superquadric vertices for the C++ unit test.

Pure-Python re-implementation of SpaceControl's create_superquadric_mesh
(math only, no repo imports). Writes tests/reference_sq.csv:
    # case <name> N <N>
    case,idx,x,y,z
Cases cover identity rotation, det<0 rotation (u reversal), and exponents.
"""
import math, os, sys

PI = math.pi


def f(o, m):
    s = math.sin(o)
    return (1 if s >= 0 else -1) * (abs(s) ** m if abs(s) != 0 else 0.0)


def g(o, m):
    s = math.cos(o)
    return (1 if s >= 0 else -1) * (abs(s) ** m if abs(s) != 0 else 0.0)


def mat_det(m):
    return (m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6]))


def superquadric(scale, exps, trans, rot, N):
    A, B, C = scale
    e1, e2 = exps
    flip = mat_det(rot) < 0
    verts = []
    for i in range(N):
        v = -PI / 2 + PI * i / (N - 1)
        for j in range(N):
            ju = (N - 1 - j) if flip else j
            u = -PI + 2 * PI * ju / (N - 1)
            x = A * g(v, e1) * g(u, e2)
            y = B * g(v, e1) * f(u, e2)
            z = C * f(v, e1)
            if i == 0 or i == N - 1:
                x = 0.0
            # rotation @ v + translation (row-major)
            rx = rot[0] * x + rot[1] * y + rot[2] * z
            ry = rot[3] * x + rot[4] * y + rot[5] * z
            rz = rot[6] * x + rot[7] * y + rot[8] * z
            verts.append((rx + trans[0], ry + trans[1], rz + trans[2]))
    ntri = 2 * (N - 1) * (N - 1) + 2 * (N - 1) + 2
    return verts, ntri


CASES = {
    "identity": dict(scale=(0.4, 0.3, 0.2), exps=(0.7, 1.3), trans=(0.1, -0.2, 0.05),
                     rot=(1, 0, 0, 0, 1, 0, 0, 0, 1), N=8),
    "det_neg": dict(scale=(0.4, 0.3, 0.2), exps=(0.7, 1.3), trans=(0.1, -0.2, 0.05),
                    rot=(-1, 0, 0, 0, 1, 0, 0, 0, 1), N=8),
    "sphere": dict(scale=(0.5, 0.5, 0.5), exps=(2.0, 2.0), trans=(0.0, 0.0, 0.0),
                   rot=(1, 0, 0, 0, 1, 0, 0, 0, 1), N=8),
}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "cpp/spacecontrol_primitives/tests/reference_sq.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for name, c in CASES.items():
            verts, ntri = superquadric(c["scale"], c["exps"], c["trans"], c["rot"], c["N"])
            f.write(f"# case {name} N {c['N']} ntri {ntri}\n")
            for i, (x, y, z) in enumerate(verts):
                f.write(f"{name},{i},{x:.9e},{y:.9e},{z:.9e}\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
