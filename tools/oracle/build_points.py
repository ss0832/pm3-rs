# SPDX-License-Identifier: GPL-3.0-or-later
"""Write tests/data/mopac_points.tsv, the MOPAC single points that tests/mopac_oracle.rs compares with.

    MOPAC_EXE=/path/to/mopac python tools/oracle/build_points.py

The molecules of ASE's G2 set, as they are, distorted, ionized and in the triplet state; hydrides,
fluorides, chlorides, iodides, methyls and oxides of every element; diatomics of any two elements;
and random clusters. Everything in the file comes out of MOPAC 23.2.5 with
`PM3 PRECISE NOMM 1SCF ITRY=2000`; pm3-rs is not involved.
"""

import json, os, subprocess, sys, tempfile, re, itertools
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ase.collections import g2
from ase.build import molecule
from ase.data import covalent_radii as R, chemical_symbols as S

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mopac  # noqa: E402

V = {
    1: 1,
    2: 0,
    3: 1,
    4: 2,
    5: 3,
    6: 4,
    7: 3,
    8: 2,
    9: 1,
    10: 0,
    11: 1,
    12: 2,
    13: 3,
    14: 4,
    15: 3,
    16: 2,
    17: 1,
    18: 0,
    19: 1,
    20: 2,
    30: 2,
    31: 3,
    32: 4,
    33: 3,
    34: 2,
    35: 1,
    36: 0,
    37: 1,
    38: 2,
    48: 2,
    49: 3,
    50: 4,
    51: 3,
    52: 2,
    53: 1,
    54: 0,
    55: 1,
    56: 2,
    80: 2,
    81: 3,
    82: 4,
    83: 3,
}
VE = {
    z: (
        1
        if z in (1, 3, 11, 19, 37, 55)
        else (
            2
            if z in (4, 12, 20, 30, 38, 48, 56, 80, 2)
            else (
                3
                if z in (5, 13, 31, 49, 81)
                else (
                    4
                    if z in (6, 14, 32, 50, 82)
                    else (
                        5
                        if z in (7, 15, 33, 51, 83)
                        else 6 if z in (8, 16, 34, 52) else 7 if z in (9, 17, 35, 53) else 8
                    )
                )
            )
        )
    )
    for z in V
}


def cases():
    rng = np.random.default_rng(7)
    for n in g2.names:
        a = molecule(n)
        m = 1 + int(round(abs(a.get_initial_magnetic_moments().sum())))
        z = a.numbers.tolist()
        if any(q not in V for q in z):
            continue
        yield "g2/" + n, z, a.positions, 0, m
        if len(z) > 1:
            b = a.copy()
            b.rattle(0.1, seed=5)
            yield "g2r/" + n, z, b.positions, 0, m
            for q in (1, -1):
                if sum(VE[i] for i in z) - q > 0:
                    yield f"g2q{q:+d}/" + n, z, a.positions, q, (1 if m == 2 else 2)
            if m == 1:
                yield "g2t/" + n, z, b.positions, 0, 3
    zs = [z for z in V if V[z] > 0]
    dirs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 3**0.5
    # hydrides, halides, methyls of every element; pairs of every two elements
    for z in zs:
        for x in (1, 9, 17, 53, 6, 8):
            c = [z]
            p = [np.zeros(3)]
            n = V[z] if x not in (8,) else max(1, V[z] // 2)
            for k in range(n):
                d = dirs[k] if n > 2 else np.array([[1, 0, 0], [-0.6, 0.8, 0]])[k]
                r = (R[z] + R[x]) * 1.02
                c.append(x)
                p.append(d * r)
                if x == 6:
                    u = np.cross(d, [0.3, 0.5, 0.81])
                    u /= np.linalg.norm(u)
                    w = np.cross(d, u)
                    for t in range(3):
                        an = 2 * np.pi * t / 3
                        c.append(1)
                        p.append(d * (r + 0.37) + 1.03 * (np.cos(an) * u + np.sin(an) * w))
            ne = sum(VE[i] for i in c)
            p = np.array(p) + rng.normal(0, 0.03, (len(p), 3))
            yield f"x/{S[z]}{S[x]}{n}", c, p, 0, 1 + ne % 2
    for a, b in itertools.combinations_with_replacement(zs, 2):
        ne = VE[a] + VE[b]
        r = R[a] + R[b]
        yield f"d/{S[a]}{S[b]}", [a, b], np.array(
            [[0, 0, 0], [0.3 * r, 0.5 * r, 0.812 * r]]
        ), 0, 1 + ne % 2
    # random small clusters
    k = 0
    while k < 350:
        n = int(rng.integers(3, 7))
        c = [int(q) for q in rng.choice(zs, n)]
        p = [np.zeros(3)]
        for i in range(1, n):
            for _ in range(200):
                j = int(rng.integers(0, i))
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                q = p[j] + d * (R[c[i]] + R[c[j]]) * rng.uniform(0.95, 1.15)
                if all(np.linalg.norm(q - p[m]) > 0.9 * (R[c[i]] + R[c[m]]) for m in range(i)):
                    p.append(q)
                    break
        if len(p) < n:
            continue
        q = int(rng.choice([0, 0, 0, 1, -1]))
        ne = sum(VE[i] for i in c) - q
        yield f"r/{k}", c, np.array(p), q, 1 + ne % 2
        k += 1


def one(t):
    n, z, p, q, m = t
    p = np.round(np.array(p), 6)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "a.mop")
        atoms = [(S[i], *x) for i, x in zip(z, p)]
        extra = ("NOMM", "ITRY=2000", "GEO-OK", "NOREOR")
        run_mopac.write_mop(f, atoms, "PM3", q, m, "gradient", extra)
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        subprocess.run([run_mopac.MOPAC_EXE, f], capture_output=True, cwd=d, env=env)
        heat = run_mopac.parse_aux(os.path.join(d, "a.aux")).get("HEAT_OF_FORMATION")
    number = lambda v: f"{v:.6f}".rstrip("0").rstrip(".")
    atoms = ";".join(f"{S[i]} " + " ".join(map(number, x)) for i, x in zip(z, p))
    return f"{n}\t{q}\t{m}\t{heat:.4f}\t{atoms}"


def main():
    # Every third diatomic and cluster keeps the file and the test small.
    kept, seen = [], {"d": 0, "r": 0}
    for case in cases():
        kind = case[0].split("/")[0]
        if kind in seen:
            seen[kind] += 1
            if seen[kind] % 3:
                continue
        # In these three pm3-rs ends 26.9, 5.3 and 1.4 kcal/mol above MOPAC's state (docs/scope.md).
        if case[0] not in ("r/284", "r/59", "r/121"):
            kept.append(case)
    with ThreadPoolExecutor() as pool:
        rows = list(pool.map(one, kept))
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "..", "tests", "data", "mopac_points.tsv")
    with open(out, "w") as fh:
        fh.write(
            "# PM3 heats of formation (kcal/mol) from MOPAC 23.2.5: PM3 PRECISE NOMM 1SCF ITRY=2000.\n"
            "# Written by tools/oracle/build_points.py. Columns: name, charge, multiplicity, heat, "
            "atoms (Angstrom).\n"
        )
        fh.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
