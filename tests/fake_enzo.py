"""A stand-in for Enzo in the loop tests: moves particles ballistically, forms scheduled parents.

Each run reads the restart, moves its particles in a straight line to StopTime, adds the parents
scheduled in (t0, t1] (moved from their birth), appends them to star_births_rank_000000.csv in
Enzo's format, and writes DD{DataDumpNumber} next to the restart. Like Enzo, a new parent's id is
the restart's particle count plus a counter, so ids repeat across rounds.
"""
from pathlib import Path

import numpy as np

from enzolive.check import set_param
from enzolive.restart import Output, write_output, MSUN, PC, MYR, KMS

HEADER = ("particle_id,formation_mode,creation_time_code,particle_mass_code_per_cell_volume,"
          "x_code,y_code,z_code,vx_code,vy_code,vz_code,dynamical_time_code,metallicity_fraction,cell_width_code\n")
CELL = 1 / 1024


class FakeEnzo:
    def __init__(self, schedule, fail_in_round=None, ids_from_zero=False):
        self.schedule = schedule            # [(t_Myr, pos_pc, vel_kms, mass_Msun)]
        self.fail_in_round = fail_in_round
        self.ids_from_zero = ids_from_zero  # worst case: every round numbers its parents from 0
        self.calls = 0

    def run(self, run_dir, restart, k):
        self.calls += 1
        o = Output(restart)
        t0, t1 = o.time_myr, float(o.param("StopTime")) * o.time_unit / MYR
        p = o.read_particles()
        p["pos"] = p["pos"] + p["vel"] * KMS * (t1 - t0) * MYR / PC
        born = [s for s in self.schedule if t0 < s[0] <= t1]
        log = Path(run_dir) / "star_births_rank_000000.csv"
        if not log.exists():
            log.write_text(HEADER)
        n0 = 0 if self.ids_from_zero else len(p["id"])
        with log.open("a") as f:
            for j, (tb, x, v, m) in enumerate(born):
                mc = m * MSUN / (o.density * (o.length * CELL) ** 3)
                xc, vc = np.asarray(x) * PC / o.length, np.asarray(v) * KMS / o.velocity
                f.write(",".join([str(int(n0 + j)), "15"] + [repr(float(v)) for v in
                                  (tb * MYR / o.time_unit, mc, *xc, *vc, 0.0, 0.0, CELL)]) + "\n")
        if self.fail_in_round == k:
            self.fail_in_round = None
            raise RuntimeError("simulated Enzo crash after logging births")
        for j, (tb, x, v, m) in enumerate(born):
            for key, val in (("id", n0 + j), ("pos", np.asarray(x) + np.asarray(v) * KMS * (t1 - tb) * MYR / PC),
                             ("vel", v), ("mass", m), ("type", 2), ("creation_time", tb), ("dynamical_time", 0.),
                             ("metallicity_fraction", 0.)):
                p[key] = np.concatenate([np.asarray(p[key]).reshape((-1, 3) if key in ("pos", "vel") else -1),
                                         np.asarray([val]).reshape((1, 3) if key in ("pos", "vel") else 1)])
        num = int(o.param("DataDumpNumber"))
        new = write_output(o, Path(run_dir) / f"DD{num:04d}", p)
        set_param(new.path, "InitialTime", repr(t1 * MYR / o.time_unit))
        set_param(new.path, "DataDumpNumber", num)   # as Enzo's final output: not incremented
        return new.path
