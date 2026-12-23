"""New Enzo parents each round, and their stars from the replays' sampler.

Parents come from the part of Enzo's ``star_births_rank_*.csv`` logs written during the round
(the logs append across restarts; the byte offset of each log at the round's start is kept).
Enzo numbers a new particle from the current particle count, which can repeat across restarts
once parents are replaced by stars, so parents are renumbered here in birth order: ``Parent.id``
is the loop's own parent number and seeds the sampler; Enzo's id is kept alongside.

Stars come from ``enzopetar.groups.sample`` with the replays' default settings (Gaussian groups,
pooled within 0.5 pc and 0.1 Myr, progressive). A pool stays open longer than a round, so each
round samples all parents so far and takes the stars of the new ones. With progressive pools a
parent's stars depend only on itself and earlier parents; ``Sampler.add`` checks that the earlier
parents' stars are unchanged and fails otherwise.

Mass not yet in stars stays in the pool's reservoir (``Sampler.reservoirs``): the loop keeps it
in Enzo as one particle per pool, so mass is conserved.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from enzopetar import groups
from enzopetar.enzo_births import read_parents
from enzopetar.sampling import EVENT_COLUMNS


def log_sizes(run_dir):
    """Current byte size of each birth log in the Enzo run folder."""
    return {p.name: p.stat().st_size for p in sorted(Path(run_dir).glob("star_births_rank_*.csv"))}


def truncate_logs(run_dir, sizes):
    """Cut every birth log back to ``sizes`` (undo a failed or repeated round); drop newer logs."""
    for p in Path(run_dir).glob("star_births_rank_*.csv"):
        keep = sizes.get(p.name, 0)
        if keep == 0:
            p.unlink()
        elif p.stat().st_size > keep:
            with p.open("r+b") as f:
                f.truncate(keep)


def new_parents(run_dir, sizes, units, first_number):
    """Parents logged since ``sizes``, in birth order, renumbered from ``first_number``."""
    rows, header = [], None
    for p in sorted(Path(run_dir).glob("star_births_rank_*.csv")):
        with p.open("rb") as f:
            head = f.readline().decode()
            f.seek(max(sizes.get(p.name, 0), len(head.encode())))
            tail = f.read().decode()
        if header is None:
            header = head
        elif head != header:
            raise ValueError(f"{p.name}: unexpected header")
        rows += [line for line in tail.splitlines() if line.strip()]
    if not rows:
        return []
    tmp = io.StringIO(header + "\n".join(rows) + "\n")
    parents = _read(tmp, units)
    for k, p in enumerate(parents):
        p.enzo_id, p.id = p.id, first_number + k
    return parents


def _read(stream, units):
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(stream.getvalue())
    try:
        return read_parents([f.name], units)
    finally:
        Path(f.name).unlink()


class Sampler:
    """Cumulative, checked sampling of parents into stars (the replays' default settings)."""

    def __init__(self, config=None):
        self.config = groups.with_defaults(config or {})
        groups.validate_config(self.config)
        self.parents, self.events, self.pool_rows, self.ledger = [], [], [], []

    def add(self, parents, units):
        """Add new parents (later than all earlier ones); return the new stars' event rows."""
        if self.parents and parents and parents[0].time < self.parents[-1].time:
            raise ValueError("new parents must be born after the earlier ones")
        everyone = self.parents + list(parents)
        events, ledger, _, pool_rows, _ = groups.sample(everyone, self.config, ".", units, EVENT_COLUMNS)
        old = {p.id for p in self.parents}
        before = [e for e in events if e["parent_id"] in old]
        if before != self.events:
            raise RuntimeError("re-sampling changed the stars of earlier parents; "
                               "incremental sampling needs progressive pools and parents in birth order")
        new = [e for e in events if e["parent_id"] not in old]
        self.parents, self.events, self.pool_rows, self.ledger = everyone, events, pool_rows, ledger
        return new

    def reservoirs(self):
        """{pool id: (mass Msun, centre pc, mean velocity km/s, last birth Myr)} of pools holding mass."""
        by_pool = {}
        for row in self.ledger:
            by_pool.setdefault(row["pool_id"], []).append(row["parent_id"])
        parents = {p.id: p for p in self.parents}
        out = {}
        for row in self.pool_rows:
            mass = row["residual_mass_Msun"]
            if mass <= 0:
                continue
            members = [parents[i] for i in by_pool[row["pool_id"]]]
            m = np.array([p.mass for p in members])
            centre = (m[:, None] * np.array([p.position for p in members])).sum(0) / m.sum()
            velocity = (m[:, None] * np.array([p.velocity for p in members])).sum(0) / m.sum()
            out[int(row["pool_id"])] = (float(mass), centre, velocity, float(row["last_birth_Myr"]))
        return out
