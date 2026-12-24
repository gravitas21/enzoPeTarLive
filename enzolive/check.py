"""Restart checks for the rebuilt Enzo (stage A, step 2).

Three restarts of one Enzo output (e.g. mode 15 DD0036) run to the time of the next one:

* ``plain``     the output as it is;
* ``rewritten`` the output passed through ``restart.write_output`` with its particles unchanged:
                must give the same result as ``plain``, which shows Enzo accepts rewritten outputs;
* ``star``      the output with one extra star (100 Msun, at the next output's first birth site,
                moving with the gas there): Enzo must keep it, move it and pull gas towards it.

    python -m enzolive.check prepare RUN_DIR DD OUT_DIR VARIANT   # make OUT_DIR/VARIANT
    python -m enzolive.check compare REFERENCE OUTPUT [OUTPUT ...]  # gas and particle statistics

``prepare`` copies output DD (and the cooling table) from RUN_DIR into OUT_DIR/VARIANT and sets
StopTime to the next output's time. It prints the parameter file to restart from.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

from .restart import Output, write_output, gas_at, MSUN, PC, KMS

TEST_STAR_ID = 10**12
TEST_STAR_MSUN = 100.0
COOLING_TABLE = "bw_heatcool_no_scale_fixed.h5"


def param_file(run_dir, dd):
    d = Path(run_dir) / f"DD{dd:04d}"
    files = [f for f in d.iterdir() if re.fullmatch(r".*_\d{4}", f.name)]
    if len(files) != 1:
        raise FileNotFoundError(f"no single parameter file in {d}")
    return files[0]


def set_param(path, key, value, add=False):
    """Set key = value in an Enzo parameter file; with add, append the key if it is missing."""
    text = Path(path).read_text().splitlines()
    hits = [i for i, l in enumerate(text) if re.match(rf"^{key}\s*=", l)]
    if add and not hits:
        text.append("")
        hits = [len(text) - 1]
    if len(hits) != 1:
        raise KeyError(f"{key} appears {len(hits)} times in {path}")
    if isinstance(value, (np.floating, float)):
        value = repr(float(value))      # NumPy 2's repr of its own floats is "np.float64(...)"
    elif isinstance(value, (np.integer, int)):
        value = str(int(value))
    text[hits[0]] = f"{key:<20s}= {value}"
    Path(path).write_text("\n".join(text) + "\n")


def prepare(run_dir, dd, out_dir, variant):
    run_dir, base = Path(run_dir), Path(out_dir) / variant
    src = param_file(run_dir, dd)
    nxt = Output(param_file(run_dir, dd + 1))
    if base.exists():
        raise FileExistsError(base)
    base.mkdir(parents=True)
    shutil.copytree(src.parent, base / src.parent.name)
    shutil.copy2(run_dir / COOLING_TABLE, base / COOLING_TABLE)
    restart = base / src.parent.name / src.name
    if variant in ("rewritten", "star"):
        old = Output(restart)
        stars = old.read_particles()
        if variant == "star":
            site = nxt.read_particles()["pos"][:1]           # the next output's first parent
            _, v = gas_at(old, site)
            add = {"id": np.array([TEST_STAR_ID]), "pos": site, "vel": v,
                   "mass": np.array([TEST_STAR_MSUN]), "type": np.array([2]),
                   "creation_time": np.array([old.time_myr]), "dynamical_time": np.zeros(1),
                   "metallicity_fraction": np.zeros(1)}
            stars = {k: np.concatenate([stars[k], add[k]]) for k in add}
        new = write_output(old, base / f"RW{dd:04d}", stars)
        shutil.rmtree(old.path.parent)
        restart = new.path
    set_param(restart, "StopTime", repr(nxt.time))
    print(restart)
    return restart


# ---------------------------------------------------------------------------------------------
def leaf_masks(out):
    """For each grid, a (z, y, x) mask of its cells not covered by a finer grid."""
    masks = []
    for g in out.grids:
        m = np.ones(tuple(g.cells[::-1]), bool)
        for c in out.grids:
            if not np.isclose(c.dx, g.dx / 2):
                continue
            lo = np.round((c.left - g.left) / g.dx).astype(int)
            hi = np.round((c.right - g.left) / g.dx).astype(int)
            lo, hi = np.maximum(lo, 0), np.minimum(hi, g.cells)
            if np.all(hi > lo):
                m[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] = False
        masks.append(m)
    return masks


def gas_cells(out):
    """Leaf cells: mass (Msun), density (g/cm^3), velocity (km/s), |B| (microgauss), position and
    cell width (pc)."""
    b_unit = np.sqrt(4 * np.pi * out.density) * out.velocity        # Enzo MHD field unit, gauss
    cols = {k: [] for k in ("mass", "rho", "v", "B", "pos", "dx")}
    for g, m in zip(out.grids, leaf_masks(out)):
        if not m.any():
            continue
        with h5py.File(out.file_of(g), "r") as f:
            d = f[f"Grid{g.id:08d}"]
            rho = d["Density"][()][m] * out.density
            cols["rho"].append(rho)
            cols["mass"].append(rho * (out.length * g.dx) ** 3 / MSUN)
            cols["v"].append(np.stack([d[f"{a}-velocity"][()][m] for a in "xyz"], 1) * out.velocity / KMS)
            cols["B"].append(np.sqrt(sum(d[f"B{a}"][()][m] ** 2 for a in "xyz")) * b_unit * 1e6)
            k, j, i = np.nonzero(m)
            cols["pos"].append((g.left + (np.stack([i, j, k], 1) + 0.5) * g.dx) * out.length / PC)
            cols["dx"].append(np.full(len(i), g.dx * out.length / PC))
    return {k: np.concatenate(v) for k, v in cols.items()}


def stats(out):
    c = gas_cells(out)
    w = c["mass"] / c["mass"].sum()
    q = lambda x, p: np.interp(p, np.cumsum(w[np.argsort(x)]), np.sort(x))
    v0 = (w[:, None] * c["v"]).sum(0)
    p = out.read_particles()
    return {"t_Myr": out.time_myr, "gas_Msun": c["mass"].sum(),
            "M_rho>1e-20": c["mass"][c["rho"] >= 1e-20].sum(),
            "M_rho>1e-19": c["mass"][c["rho"] >= 1e-19].sum(),
            "rho50": q(c["rho"], 0.5), "rho99": q(c["rho"], 0.99), "rho_max": c["rho"].max(),
            "sigma3d_kms": np.sqrt((w * ((c["v"] - v0) ** 2).sum(1)).sum()),
            "B_mw_uG": (w * c["B"]).sum(), "B_max_uG": c["B"].max(),
            "n_part": len(p["id"]), "part_Msun": p["mass"].sum(),
            "first_birth_Myr": p["creation_time"].min() if len(p["id"]) else np.nan}, c, p


def identical(a, b):
    """True if two outputs hold the same grids and bit-identical gas fields and particles."""
    if len(a.grids) != len(b.grids):
        return False
    for ga, gb in zip(a.grids, b.grids):
        if not (np.array_equal(ga.left, gb.left) and np.array_equal(ga.right, gb.right)):
            return False
        with h5py.File(a.file_of(ga), "r") as fa, h5py.File(b.file_of(gb), "r") as fb:
            da, db = fa[f"Grid{ga.id:08d}"], fb[f"Grid{gb.id:08d}"]
            if sorted(da.keys()) != sorted(db.keys()):
                return False
            for k in da.keys():
                if not np.array_equal(da[k][()], db[k][()]):
                    return False
    return True


def compare(paths, log=print):
    outs = [Output(p) for p in paths]
    rows = [stats(o) for o in outs]
    keys = list(rows[0][0])
    log(f"{'':18s}" + "".join(f"{Path(p).parent.parent.name + '/' + Path(p).parent.name:>26s}" for p in paths))
    for k in keys:
        vals = [r[0][k] for r in rows]
        log(f"{k:18s}" + "".join(f"{v:26.6g}" for v in vals))
    ref = rows[0][0]
    log("relative difference from the first:")
    for k in keys:
        if isinstance(ref[k], float) and ref[k] not in (0,) and np.isfinite(ref[k]):
            log(f"{k:18s}" + "".join(f"{(r[0][k] - ref[k]) / ref[k]:26.2e}" for r in rows))
    for o, (_, c, p) in zip(outs, rows):
        s = p["id"] == TEST_STAR_ID
        if s.any():
            pos, vel, m = p["pos"][s][0], p["vel"][s][0], p["mass"][s][0]
            near = np.linalg.norm(c["pos"] - pos, axis=1) < 1.0
            log(f"test star in {o.path}: M={m:.4g} Msun pos={np.round(pos, 3)} pc vel={np.round(vel, 3)} km/s; "
                f"gas within 1 pc: {c['mass'][near].sum():.4g} Msun")
            for o2, (_, c2, _) in zip(outs, rows):
                if o2 is not o:
                    near2 = np.linalg.norm(c2["pos"] - pos, axis=1) < 1.0
                    log(f"   same sphere in {o2.path}: {c2['mass'][near2].sum():.4g} Msun")
    return outs, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("run_dir"); p.add_argument("dd", type=int); p.add_argument("out_dir")
    p.add_argument("variant", choices=["plain", "rewritten", "star"])
    c = sub.add_parser("compare")
    c.add_argument("outputs", nargs="+")
    c.add_argument("--identical", nargs=2, metavar=("A", "B"), help="also test two outputs for bit-identity")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.run_dir, a.dd, a.out_dir, a.variant)
    else:
        compare(a.outputs)
        if a.identical:
            print("bit-identical:", identical(Output(a.identical[0]), Output(a.identical[1])))


if __name__ == "__main__":
    sys.exit(main())
