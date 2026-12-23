"""Gas-only gravity of Enzo outputs on a uniform box, as a GridGas for the stars' gas kicks.

Like ``enzopetar.gas_grid`` (same solver, same file format, same GridGas), but without yt: the
leaf cells of the AMR hierarchy are put onto the box directly, so the box mass is exactly the
gas mass inside it. A leaf cell finer than the box cell adds its mass to the box cell holding
its centre; a coarser one spreads its mass evenly over the box cells it covers. Star particles
are not included (the N-body stars carry their own mass).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from enzopetar.gas_grid import SCHEMA, GridGas, acceleration, solve

from .check import gas_cells
from .restart import Output, PC


def box(centre_pc, half_pc, cell_pc):
    """Left edge (pc, aligned to the cell size from the domain origin) and cells per side."""
    left = np.floor((np.asarray(centre_pc, float) - half_pc) / cell_pc) * cell_pc
    return left, int(math.ceil(2 * half_pc / cell_pc))


def deposit(cells, left, dx, n):
    """Mass (Msun) of leaf cells on an n^3 box of cell dx with corner ``left``; index (x, y, z)."""
    grid = np.zeros((n, n, n))
    pos, mass, h = cells["pos"], cells["mass"], cells["dx"]
    fine = h <= dx * (1 + 1e-9)
    idx = np.floor((pos[fine] - left) / dx).astype(int)
    ok = np.all((idx >= 0) & (idx < n), axis=1)
    np.add.at(grid, tuple(idx[ok].T), mass[fine][ok])
    for size in np.unique(np.round(h[~fine] / dx).astype(int)):
        sel = ~fine & (np.round(h / dx).astype(int) == size)
        start = np.round((pos[sel] - 0.5 * size * dx - left) / dx).astype(int)
        share = mass[sel] / size ** 3
        for off in np.ndindex(size, size, size):
            idx = start + np.array(off)
            ok = np.all((idx >= 0) & (idx < n), axis=1)
            np.add.at(grid, tuple(idx[ok].T), share[ok])
    return grid


def enzo_cell(out, cell_pc):
    """The Enzo cell size (pc) of the refinement level closest to ``cell_pc``."""
    top = out.length / PC / int(out.param("TopGridDimensions").split()[0])
    return top / 2 ** max(0, round(math.log2(top / cell_pc)))


def build(outputs, directory, centre_pc, half_pc, cell_pc=0.25):
    """Write one .npz per output and gas_grid.json into ``directory``; return the GridGas.

    The box cell is the Enzo cell size nearest ``cell_pc``, so box cells line up with Enzo's."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cell_pc = enzo_cell(Output(outputs[0]), cell_pc)
    left, n = box(centre_pc, half_pc, cell_pc)
    cells_xyz = left + (np.indices((n, n, n)).reshape(3, -1).T + 0.5) * cell_pc
    index = dict(schema=SCHEMA, centre_pc=list(map(float, centre_pc)), half_width_pc=float(half_pc),
                 cell_pc_requested=cell_pc, outputs=[], formation_mode=None,
                 limitations=["Gas only: star particles excluded (the N-body stars carry their mass)",
                              "Uniform box from AMR leaf cells; finer structure summed into box cells",
                              "Isolated boundaries; outside the box a point mass at the gas centre of mass",
                              "Linear in time between outputs"])
    for k, path in enumerate(outputs):
        out = Output(path)
        mass = deposit(gas_cells(out), left, cell_pc, n)
        phi = solve(mass, cell_pc)
        m_box = float(mass.sum())
        cm = (mass.reshape(-1)[:, None] * cells_xyz).sum(0) / m_box if m_box > 0 else left + n * cell_pc / 2
        name = f"gas_{k:02d}.npz"
        np.savez_compressed(directory / name, time_Myr=out.time_myr, origin_pc=left, dx_pc=cell_pc,
                            phi=phi.astype(np.float32), acc=acceleration(phi, cell_pc).astype(np.float32),
                            mass_Msun=m_box, cm_pc=cm)
        index["outputs"].append(dict(file=name, source=str(Path(path).resolve()), time_Myr=out.time_myr,
                                     dx_pc=cell_pc, dims=[n, n, n], origin_pc=left.tolist(),
                                     gas_mass_Msun=m_box))
    index["outputs"].sort(key=lambda o: o["time_Myr"])
    (directory / "gas_grid.json").write_text(json.dumps(index, indent=2) + "\n")
    return GridGas.from_json(directory / "gas_grid.json")
