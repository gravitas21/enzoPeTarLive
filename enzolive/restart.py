"""Read and replace the star particles of an Enzo output, so it can be restarted.

Stage A of the coupling hands the stars back and forth through Enzo outputs. This module reads
every particle of an output in physical units, and writes a new output that is a copy of an old
one with its particles replaced by a given set.

What Enzo (klu_cloud_new, NEW_GRID_IO, text hierarchy) reads, and so what is kept consistent:

* parameter file: ``NumberOfParticles = N (do not modify)``, the total;
* hierarchy, per grid: ``NumberOfParticles``, ``NumberOfActiveParticles`` and the two lines
  after it, then ``ParticleFileName`` if the grid holds any particles; the particle file is
  the grid's own data file;
* HDF5 group ``GridNNNNNNNN`` of that file: ``particle_index``, ``particle_type``,
  ``particle_position_{x,y,z}``, ``particle_velocity_{x,y,z}``, ``particle_mass`` and one
  dataset per particle attribute (``creation_time``, ``dynamical_time``,
  ``metallicity_fraction``).

``particle_mass`` is a density: mass = value * DensityUnits * (LengthUnits * dx)^3, with dx the
cell width of the grid that holds the particle. Each particle is written into the finest grid
that contains it, as Enzo itself keeps them.
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

MSUN = 1.98847e33
PC = 3.0856775814913673e18
MYR = 3.15576e13
KMS = 1e5
ATTRIBUTES = ("creation_time", "dynamical_time", "metallicity_fraction")
STAR = 2  # PARTICLE_TYPE_STAR


@dataclass
class Grid:
    id: int
    left: np.ndarray
    right: np.ndarray
    cells: np.ndarray            # active cells per dimension
    data_file: str | None        # as written in the hierarchy, e.g. ./DD0036/x.cpu0003
    n_particles: int
    lines: list = field(repr=False, default_factory=list)   # the grid's hierarchy block

    @property
    def dx(self):
        return float((self.right[0] - self.left[0]) / self.cells[0])

    def contains(self, pos):
        return np.all((pos >= self.left) & (pos < self.right), axis=-1)


@dataclass
class Output:
    """One Enzo output: ``path`` is its parameter file, e.g. ``DD0036/v10_B10_th60_b05_0036``."""
    path: Path

    def __post_init__(self):
        self.path = Path(self.path)
        self.params = self.path.read_text().splitlines()
        p = self.param
        self.length = float(p("LengthUnits"))
        self.density = float(p("DensityUnits"))
        self.time_unit = float(p("TimeUnits"))
        self.velocity = self.length / self.time_unit
        self.time = float(p("InitialTime"))
        self.n_attributes = int(p("NumberOfParticleAttributes"))
        self.grids, self._head = _read_hierarchy(self.path.with_name(self.path.name + ".hierarchy"))

    def param(self, key):
        for line in self.params:
            m = re.match(rf"^{key}\s*=\s*(.*)$", line)
            if m:
                return m.group(1).split("#")[0].split("(")[0].strip()
        raise KeyError(key)

    @property
    def time_myr(self):
        return self.time * self.time_unit / MYR

    def mass_code(self, msun, dx):
        return np.asarray(msun) * MSUN / (self.density * (self.length * dx) ** 3)

    def file_of(self, grid):
        """Local path of a grid's data file (hierarchy names are relative to the run folder)."""
        return self.path.parent / Path(grid.data_file).name

    def read_particles(self):
        """All particles, in physical units: pc, km/s, Msun, Myr; plus the grid each is in."""
        cols = {k: [] for k in ("id", "type", "pos", "vel", "mass", "grid") + ATTRIBUTES}
        for g in self.grids:
            if g.n_particles == 0:
                continue
            with h5py.File(self.file_of(g), "r") as f:
                d = f[f"Grid{g.id:08d}"]
                cols["id"].append(d["particle_index"][()].astype(np.int64))
                cols["type"].append(d["particle_type"][()].astype(np.int64))
                cols["pos"].append(np.stack([d[f"particle_position_{a}"][()] for a in "xyz"], 1))
                cols["vel"].append(np.stack([d[f"particle_velocity_{a}"][()] for a in "xyz"], 1))
                cols["mass"].append(d["particle_mass"][()] * self.density * (self.length * g.dx) ** 3 / MSUN)
                for a in ATTRIBUTES:
                    cols[a].append(d[a][()])
                cols["grid"].append(np.full(g.n_particles, g.id))
        if not cols["id"]:
            empty = {"pos": np.zeros((0, 3)), "vel": np.zeros((0, 3)), "id": np.zeros(0, np.int64),
                     "type": np.zeros(0, np.int64), "grid": np.zeros(0, int)}
            return {k: empty.get(k, np.zeros(0)) for k in cols}
        out = {k: np.concatenate(v) for k, v in cols.items()}
        out["pos"] = out["pos"] * self.length / PC
        out["vel"] = out["vel"] * self.velocity / KMS
        for a in ("creation_time", "dynamical_time"):
            out[a] = out[a] * self.time_unit / MYR
        return out

    def host_grid(self, pos_code):
        """Index into self.grids of the finest grid containing each position (code units)."""
        best = np.full(len(pos_code), -1)
        best_dx = np.full(len(pos_code), np.inf)
        for i, g in enumerate(self.grids):
            inside = g.contains(pos_code) & (g.dx < best_dx)
            best[inside] = i
            best_dx[inside] = g.dx
        if (best < 0).any():
            raise ValueError(f"{(best < 0).sum()} particles lie outside every grid")
        return best


def _read_hierarchy(path):
    text = Path(path).read_text().splitlines(keepends=True)
    starts = [i for i, l in enumerate(text) if re.match(r"^Grid = \d+$", l.strip())]
    grids = []
    for a, b in zip(starts, starts[1:] + [len(text)]):
        block = text[a:b]

        def get(key, block=block):
            for l in block:
                m = re.match(rf"^{key}\s*=\s*(.*)$", l.strip())
                if m:
                    return m.group(1).strip()
            return None
        start = np.array(get("GridStartIndex").split(), int)
        end = np.array(get("GridEndIndex").split(), int)
        grids.append(Grid(id=int(get("Grid")),
                          left=np.array(get("GridLeftEdge").split(), float),
                          right=np.array(get("GridRightEdge").split(), float),
                          cells=end - start + 1,
                          data_file=get("BaryonFileName"),
                          n_particles=int(get("NumberOfParticles")),
                          lines=block))
    return grids, text[:starts[0]]


def _set_particle_lines(block, n, data_file):
    """The grid's hierarchy block with its particle lines set for n particles."""
    out, i = [], 0
    while i < len(block):
        line = block[i]
        s = line.strip()
        if s.startswith("NumberOfParticles"):
            out.append(f"NumberOfParticles   = {n}\n")
        elif s.startswith("PresentParticleTypes"):
            out.append("PresentParticleTypes = " + ("DarkMatter " if n else "") + "\n")
        elif s.startswith("ParticleTypeCounts"):
            out.append("ParticleTypeCounts = " + (f"{n} " if n else "") + "\n")
            if n:
                out.append(f"ParticleFileName = {data_file}\n")
        elif s.startswith("ParticleFileName"):
            pass   # rewritten above
        else:
            out.append(line)
        i += 1
    if n and not any(l.startswith("ParticleFileName") for l in out):
        raise ValueError("hierarchy block has no ParticleTypeCounts line to anchor ParticleFileName")
    active = [l for l in out if l.strip().startswith("NumberOfActiveParticles")]
    if active and int(active[0].split("=")[1]) != 0:
        raise NotImplementedError("grids with active particles are not handled")
    return out


def write_output(src, dst_dir, particles):
    """Copy output ``src`` to folder ``dst_dir`` with its particles replaced by ``particles``.

    ``particles`` holds physical units, as returned by ``Output.read_particles``: ``id`` (int),
    ``pos`` (pc, N x 3), ``vel`` (km/s), ``mass`` (Msun), and optionally ``type`` (default star),
    ``creation_time`` and ``dynamical_time`` (Myr), ``metallicity_fraction``.
    ``dst_dir`` is a sibling of the source folder (e.g. ``RS0001`` next to ``DD0036``); paths
    inside the output are rewritten to it. Returns the new Output.
    """
    src = src if isinstance(src, Output) else Output(src)
    old_dir, new_dir = src.path.parent, Path(dst_dir)
    if new_dir.exists():
        raise FileExistsError(new_dir)
    if new_dir.resolve().parent != old_dir.resolve().parent:
        raise ValueError("the new folder must sit next to the source folder (paths are relative to the run folder)")
    old_tag, new_tag = f"./{old_dir.name}/", f"./{new_dir.name}/"

    n = len(particles["id"])
    ids = np.asarray(particles["id"], np.int64)
    if len(np.unique(ids)) != n:
        raise ValueError("particle ids must be unique")
    pos = np.asarray(particles["pos"], float).reshape(n, 3) * PC / src.length
    vel = np.asarray(particles["vel"], float).reshape(n, 3) * KMS / src.velocity
    mass = np.asarray(particles["mass"], float)
    ptype = np.asarray(particles.get("type", np.full(n, STAR)), np.int64)
    attr = {"creation_time": np.asarray(particles.get("creation_time", np.full(n, src.time_myr)), float) * MYR / src.time_unit,
            "dynamical_time": np.asarray(particles.get("dynamical_time", np.zeros(n)), float) * MYR / src.time_unit,
            "metallicity_fraction": np.asarray(particles.get("metallicity_fraction", np.zeros(n)), float)}
    if src.n_attributes != len(ATTRIBUTES):
        raise NotImplementedError(f"expected {len(ATTRIBUTES)} particle attributes, found {src.n_attributes}")
    if ((pos < 0) | (pos >= 1)).any():
        raise ValueError("particles outside the box")
    host = src.host_grid(pos) if n else np.zeros(0, int)

    # grids whose particles change: had some, or get some
    counts = np.bincount(host, minlength=len(src.grids))
    touched = {i for i, g in enumerate(src.grids) if g.n_particles or counts[i]}
    touched_files = {Path(src.grids[i].data_file).name for i in touched}

    new_dir.mkdir()
    for f in sorted(old_dir.iterdir()):
        target = new_dir / f.name
        if f.name in touched_files:
            shutil.copy2(f, target)               # rewritten below: must be its own copy
        elif f.suffix in ("", ".hierarchy", ".boundary"):
            continue                              # text files, rewritten below
        else:
            try:
                os.link(f, target)                # unchanged and never written by Enzo
            except OSError:
                shutil.copy2(f, target)

    for i in sorted(touched):
        g = src.grids[i]
        sel = np.flatnonzero(host == i)
        with h5py.File(new_dir / Path(g.data_file).name, "r+") as f:
            d = f[f"Grid{g.id:08d}"]
            for k in [k for k in d.keys() if k.startswith("particle_") or k in ATTRIBUTES]:
                del d[k]
            if len(sel) == 0:
                continue
            d["particle_index"] = ids[sel]
            d["particle_type"] = ptype[sel]
            for j, a in enumerate("xyz"):
                d[f"particle_position_{a}"] = pos[sel, j]
                d[f"particle_velocity_{a}"] = vel[sel, j]
            d["particle_mass"] = src.mass_code(mass[sel], g.dx)
            for a in ATTRIBUTES:
                d[a] = attr[a][sel]

    # hierarchy
    lines = list(src._head)
    for i, g in enumerate(src.grids):
        block = _set_particle_lines(g.lines, int(counts[i]), g.data_file) if i in touched else g.lines
        lines += block
    hname = src.path.name + ".hierarchy"
    (new_dir / hname).write_text("".join(lines).replace(old_tag, new_tag))

    # boundary text file and parameter file
    for name in (src.path.name + ".boundary",):
        p = old_dir / name
        if p.exists():
            (new_dir / name).write_text(p.read_text().replace(old_tag, new_tag))
    params = []
    for line in src.params:
        if re.match(r"^NumberOfParticles\s*=", line):
            line = f"NumberOfParticles      = {n} (do not modify)"
        params.append(line.replace(old_tag, new_tag))
    (new_dir / src.path.name).write_text("\n".join(params) + "\n")
    return Output(new_dir / src.path.name)


def gas_at(out, pos_pc):
    """Density (g/cm^3) and velocity (km/s) of the finest cell holding each position (pc)."""
    pos = np.atleast_2d(np.asarray(pos_pc, float)) * PC / out.length
    host = out.host_grid(pos)
    rho, vel = np.zeros(len(pos)), np.zeros((len(pos), 3))
    for n, (p, i) in enumerate(zip(pos, host)):
        g = out.grids[i]
        ijk = np.minimum(((p - g.left) / g.dx).astype(int), g.cells - 1)
        with h5py.File(out.file_of(g), "r") as f:
            d = f[f"Grid{g.id:08d}"]
            idx = (ijk[2], ijk[1], ijk[0])          # stored (z, y, x)
            rho[n] = d["Density"][idx] * out.density
            vel[n] = [d[f"{a}-velocity"][idx] * out.velocity / KMS for a in "xyz"]
    return rho, vel
