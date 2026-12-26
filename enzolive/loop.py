"""Stage A round driver: Enzo and PeTar take turns through restart files.

    python -m enzolive.loop CONFIG.json OUT_DIR            # start, or resume after the last round

One round, t0 -> t1 = t0 + round_Myr:
1. Enzo restarts from the round's restart and runs to t1 (it feels the stars as particles and
   forms new parents);
2. the parents born in the round are read from the new part of the birth logs and numbered;
3. the sampler turns them into stars (all parents so far, checked to leave earlier stars as they were);
4. the gas-only gravity is computed at t0 and t1 from Enzo's cells (gasbox), linear in time between;
5. the stars (PeTar) evolve from t0 to t1 in that gas, each new star joining at its birth;
6. Enzo's t1 output, with its particles replaced by the stars plus one reservoir particle per pool
   holding unsampled mass, becomes the next round's restart.
Enzo's own motion of the stars within a round is discarded; how far it took them from where PeTar
put them is logged each round (enzo_drift_*).

With ``"control": true`` the same rounds run without coupling: Enzo restarts from its own output
each round (its parents kept as Enzo particles, nothing written back) and steps 3-5 are skipped
except the sampling (events.csv: the stars those parents would give). With the same seed and the
same round boundaries as a coupled run, the two differ only through the coupling.

OUT_DIR holds config.json, state.json (where to resume), rounds.csv (one line per round),
events.csv (every star), parents.csv, stars.npz (the stars at the last round's end), gas/ and run/
(the Enzo run folder: outputs, birth logs, Enzo logs). Outputs of every ``keep_every``-th round are
kept; others are deleted once the next round has its restart.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import os
import shutil
import subprocess
import time as wallclock
from dataclasses import asdict
from pathlib import Path

import numpy as np

from enzopetar.enzo_births import Parent, read_units
from enzopetar.sampling import EVENT_COLUMNS

from . import births, gasbox
from .check import set_param
from .restart import Output, write_output, PC
from .stars import STAR_ID0, events_from_rows
from enzopetar.units import KMS_PC_MYR

RESERVOIR_ID0 = 2 * 10**12
DEFAULTS = dict(round_Myr=2.0 ** -6, end_Myr=4.2, bridge_dt_Myr=2.0 ** -8, dt_soft_Myr=2.0 ** -14,
                epsilon_pc=0.0, r_out_pc=0.005, number_of_workers=1, channel_type="sockets",
                gas_box=dict(centre_pc=None, half_pc=None, catalogue=None, cell_pc=0.25),
                sampling={}, keep_every=8, stars="petar", sf_seed=None, control=False,
                enzo_env="module purge; module load gcc/14.2.0 openmpi/5.0.7 hdf5/1.14.6; export OMP_NUM_THREADS=1 PMIX_MCA_gds=hash",
                enzo_command="srun --mpi=pmix -n 12 {exe} -r {restart}")
ROUND_COLUMNS = ["round", "t0_Myr", "t1_Myr", "enzo_s", "gas_s", "stars_s", "parents_new", "parent_mass_new",
                 "stars_new", "star_mass_new", "stars", "star_mass", "reservoirs", "reservoir_mass",
                 "parent_mass_total", "outside_domain", "gas_box_mass_t1", "enzo_drift_median_pc",
                 "enzo_drift_max_pc", "restart"]
PARENT_COLUMNS = ["id", "enzo_id", "mode", "time", "mass", "x", "y", "z", "vx", "vy", "vz", "cell_width", "metallicity"]


def plain(value):
    """Text for a table cell that reads back exactly: NumPy numbers through Python's repr (NumPy's
    str gives only 12 digits when a package has set its legacy printing, as on Rivanna)."""
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def expand(config):
    """$VARS and ~ in the config's paths."""
    out = dict(config)
    for k in ("enzo_run", "enzo_exe"):
        if out.get(k):
            out[k] = os.path.expanduser(os.path.expandvars(out[k]))
    if out["gas_box"].get("catalogue"):
        out["gas_box"] = {**out["gas_box"], "catalogue": os.path.expanduser(os.path.expandvars(out["gas_box"]["catalogue"]))}
    return out


def outputs_in(run_dir):
    """Parameter files of all outputs in the run folder (any folder with a .hierarchy)."""
    return sorted(h.with_suffix("") for h in Path(run_dir).glob("*/*.hierarchy"))


class ShellEnzo:
    """Runs Enzo for one round with ``enzo_command`` in the run folder, in its own module set."""

    def __init__(self, exe, command, env):
        self.exe, self.command, self.env = exe, command, env

    def run(self, run_dir, restart, k):
        cmd = self.command.format(exe=self.exe, restart=Path(restart).relative_to(run_dir))
        script = f"{self.env}\ncd {run_dir} && {cmd} > enzo_{k:04d}.out 2> enzo_{k:04d}.err"
        r = subprocess.run(["bash", "-lc", script])
        if r.returncode:
            raise RuntimeError(f"Enzo failed in round {k} (exit {r.returncode}); see {run_dir}/enzo_{k:04d}.err")


class Loop:
    def __init__(self, config, out, enzo=None, stars_factory=None, log=print):
        self.config = expand({**DEFAULTS, **config, "gas_box": {**DEFAULTS["gas_box"], **config.get("gas_box", {})}})
        self.out, self.run_dir, self.log = Path(out), Path(out) / "run", log
        self.enzo = enzo or ShellEnzo(self.config["enzo_exe"], self.config["enzo_command"], self.config["enzo_env"])
        self.stars_factory = stars_factory
        self.sampler = births.Sampler(self.config["sampling"])
        n = self.config["round_Myr"] / self.config["bridge_dt_Myr"]
        if abs(n - round(n)) > 1e-9 or n < 1:
            raise ValueError("round_Myr must be a whole number of bridge steps")

    # ------------------------------------------------------------------ setup and state
    def setup(self):
        c = self.config
        src = Path(c["enzo_run"])
        start = sorted(h.with_suffix("") for h in (src / f"DD{int(c['start_dd']):04d}").glob("*.hierarchy"))
        if len(start) != 1:
            raise FileNotFoundError(f"no output DD{int(c['start_dd']):04d} in {src}")
        self.run_dir.mkdir(parents=True)
        shutil.copytree(start[0].parent, self.run_dir / start[0].parent.name)
        for f in c.get("run_files", ["CollidingClouds.enzo", "bw_heatcool_no_scale_fixed.h5"]):
            shutil.copy2(src / f, self.run_dir / f)
        restart = self.run_dir / start[0].parent.name / start[0].name
        o = Output(restart)
        if len(o.read_particles()["id"]):
            raise ValueError("the start output already has particles; start before the first birth")
        if c["sf_seed"] is not None:
            # the patched Enzo (patches/enzo-sf-seed.patch) draws mode 15's random numbers from this
            # seed; it writes the parameter into every output, so later restarts keep it
            set_param(restart, "StarMakerRandomSeed", int(c["sf_seed"]), add=True)
        (self.out / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
        (self.out / "stars").mkdir()
        self.state = dict(round=0, step=0, time=o.time_myr, t_start=o.time_myr,
                          restart=str(restart.relative_to(self.out)), log_sizes={}, next_parent=0)
        self.save_state()
        for name, cols in (("rounds.csv", ROUND_COLUMNS), ("events.csv", EVENT_COLUMNS),
                           ("parents.csv", PARENT_COLUMNS)):
            with (self.out / name).open("w", newline="") as f:
                csv.writer(f).writerow(cols)

    def save_state(self):
        tmp = self.out / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=2) + "\n")
        tmp.replace(self.out / "state.json")

    def write_csv(self, name, rows, cols):
        """Rewrite a whole table (atomically): only the state decides which rows count."""
        tmp = self.out / (name + ".tmp")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows({k: plain(v) for k, v in r.items()} for r in rows)
        tmp.replace(self.out / name)

    def read_csv(self, name):
        with (self.out / name).open() as f:
            return list(csv.DictReader(f))

    def resume(self):
        self.state = json.loads((self.out / "state.json").read_text())
        # tables may run one round ahead of the state if a round died while saving: trim them
        n = self.state["next_parent"]
        parents = [self.parent_from(r) for r in self.read_csv("parents.csv") if int(r["id"]) < n]
        rows = [r for r in self.read_csv("events.csv") if int(r["parent_id"]) < n]
        self.rounds = [r for r in self.read_csv("rounds.csv") if int(r["round"]) < self.state["round"]]
        if parents:
            new = self.sampler.add(parents, self.units)
            if [r["star_id"] for r in new] != [r["star_id"] for r in rows]:
                raise RuntimeError("events.csv does not match re-sampling parents.csv")
        self.stars = self.new_stars()
        if self.stars is None:
            self.log(f"resumed control run at round {self.state['round']}, t = {self.state['time']:.5f} Myr")
            return
        f = self.out / "stars" / f"round_{self.state['round']:04d}.npz"
        saved = dict(np.load(f)) if f.exists() else dict(id=np.zeros(0, np.int64))
        if self.state["round"] and not f.exists():
            raise FileNotFoundError(f)
        self.stars.restore(saved, events_from_rows(rows), self.state["step"])
        self.log(f"resumed at round {self.state['round']}, t = {self.state['time']:.5f} Myr, "
                 f"{len(saved['id'])} stars (PeTar restarted from the saved state)")

    @staticmethod
    def parent_from(r):
        p = Parent(int(r["id"]), int(r["mode"]), float(r["time"]), float(r["mass"]),
                   np.array([float(r[k]) for k in "xyz"]), np.array([float(r[k]) for k in ("vx", "vy", "vz")]),
                   float(r["cell_width"]), float(r["metallicity"]))
        p.enzo_id = int(r["enzo_id"])
        return p

    def new_stars(self):
        if self.config["control"]:
            return None
        t0 = self.state["t_start"]
        if self.stars_factory:
            return self.stars_factory(self.config, t0)
        from .stars import PeTarStars
        logs = self.out / "petar"
        logs.mkdir(exist_ok=True)
        return PeTarStars(self.config, t0, log_dir=logs)

    @property
    def units(self):
        return read_units(self.run_dir / "CollidingClouds.enzo")

    def box(self):
        b = self.config["gas_box"]
        if b.get("catalogue"):
            from enzopetar.gas_grid import box_from_catalogue
            centre, half, _ = box_from_catalogue(b["catalogue"], b["cell_pc"])
            return centre, half, b["cell_pc"]
        if b.get("centre_pc") is None or b.get("half_pc") is None:
            raise ValueError("gas_box needs centre_pc and half_pc, or a catalogue")
        return np.asarray(b["centre_pc"], float), float(b["half_pc"]), b["cell_pc"]

    # ------------------------------------------------------------------ one round
    def round(self):
        st, c = self.state, self.config
        k, t0 = st["round"], st["time"]
        t1 = t0 + c["round_Myr"]
        restart = self.out / st["restart"]
        o0 = Output(restart)
        # undo anything a failed attempt at this round left behind
        births.truncate_logs(self.run_dir, st["log_sizes"])
        for p in outputs_in(self.run_dir):
            if p != restart and Output(p).time_myr > t0 + 1e-9:
                shutil.rmtree(p.parent)
        set_param(restart, "StopTime", repr(t1 * 3.15576e13 / o0.time_unit))
        set_param(restart, "dtDataDump", "1000.0")   # only the final output at StopTime
        # Enzo names its final output DataDumpNumber without incrementing it (EvolveHierarchy.C), so
        # an output restarted as is would be written over its own source, and over the restart's
        # data files hard-linked to it: number past every output in the run folder.
        dump = 1 + max([int(m.group(1)) for d in self.run_dir.iterdir()
                        if (m := re.fullmatch(r"DD(\d{4})", d.name))] + [int(o0.param("DataDumpNumber")) - 1])
        if (self.run_dir / f"DD{dump:04d}").exists():
            raise RuntimeError(f"DD{dump:04d} already exists")
        set_param(restart, "DataDumpNumber", dump)

        tic = wallclock.time()
        self.enzo.run(self.run_dir, restart, k)
        enzo_s = wallclock.time() - tic
        later = [p for p in outputs_in(self.run_dir) if Output(p).time_myr > t0 + 1e-9]
        if not later:
            raise RuntimeError(f"Enzo wrote no output after t = {t0} Myr")
        out1 = max(later, key=lambda p: Output(p).time_myr)
        if out1.parent.name != f"DD{dump:04d}":
            raise RuntimeError(f"Enzo's last output is {out1.parent.name}, expected DD{dump:04d}")
        o1 = Output(out1)
        if abs(o1.time_myr - t1) > 1e-6 * max(1., t1):
            raise RuntimeError(f"Enzo's last output is at {o1.time_myr} Myr, not {t1}")
        if self.config["sf_seed"] is not None:
            try:
                seed = int(o1.param("StarMakerRandomSeed"))
            except KeyError:
                seed = None
            if seed != int(self.config["sf_seed"]):
                raise RuntimeError(f"Enzo's output has StarMakerRandomSeed {seed}, not {self.config['sf_seed']}: "
                                   "is enzo_exe the patched build (bin/enzo_seed.exe)?")

        parents = births.new_parents(self.run_dir, st["log_sizes"], self.units, st["next_parent"])
        if self.config["control"]:
            return self.control_round(k, t0, t1, restart, o0, out1, o1, parents, enzo_s)
        p1 = o1.read_particles()
        n_enzo_parents = int((p1["id"] < STAR_ID0).sum())
        if n_enzo_parents != len(parents):
            raise RuntimeError(f"{n_enzo_parents} new parents in the output but {len(parents)} in the birth logs")
        rows = self.sampler.add(parents, self.units) if parents else []

        tic = wallclock.time()
        centre, half, cell = self.box()
        gas_dir = self.out / "gas" / f"round_{k:04d}"
        gas = gasbox.build([restart, out1], gas_dir, centre, half, cell)
        gas_s = wallclock.time() - tic

        tic = wallclock.time()
        self.stars.add_events(events_from_rows(rows))
        self.stars.evolve_to(t1, gas)
        s = self.stars.state()
        stars_s = wallclock.time() - tic

        # how far Enzo moved the stars from where PeTar has them (stars present at t0)
        drift = np.zeros(0)
        if len(s["id"]):
            enzo_pos = {i: x for i, x in zip(p1["id"], p1["pos"])}
            drift = np.array([np.linalg.norm(enzo_pos[i] - x) for i, x in zip(s["id"], s["pos"]) if i in enzo_pos])

        res = self.sampler.reservoirs()
        old = {i: (x, v) for i, x, v in zip(p1["id"], p1["pos"], p1["vel"]) if i >= RESERVOIR_ID0}
        r_id, r_m, r_x, r_v, r_t = [], [], [], [], []
        for pool, (m, centre_p, vel, last) in sorted(res.items()):
            i = RESERVOIR_ID0 + pool
            x, v = old.get(i, (centre_p + vel * KMS_PC_MYR * (t1 - last), vel))
            r_id.append(i); r_m.append(m); r_x.append(x); r_v.append(v); r_t.append(last)
        ids = np.concatenate([s["id"], np.array(r_id, np.int64)])
        pos = np.concatenate([s["pos"], np.array(r_x).reshape(-1, 3)])
        vel = np.concatenate([s["vel"], np.array(r_v).reshape(-1, 3)])
        mass = np.concatenate([s["mass"], np.array(r_m)])
        ctime = np.concatenate([s["creation_time"], np.array(r_t)])
        box_pc = o1.length / PC
        inside = np.all((pos >= 0) & (pos < box_pc), axis=1)
        nxt = self.run_dir / f"RW{k + 1:04d}"
        if nxt.exists():
            shutil.rmtree(nxt)
        new = write_output(o1, nxt, dict(id=ids[inside], pos=pos[inside], vel=vel[inside], mass=mass[inside],
                                         creation_time=ctime[inside]))

        # record, then move the state on
        self.write_csv("events.csv", self.sampler.events, EVENT_COLUMNS)
        self.write_csv("parents.csv", [dict(zip(PARENT_COLUMNS, [p.id, p.enzo_id, p.mode, p.time, p.mass,
                                                                 *p.position, *p.velocity, p.cell_width,
                                                                 p.metallicity])) for p in self.sampler.parents],
                       PARENT_COLUMNS)
        np.savez(self.out / "stars" / f"round_{k + 1:04d}.npz", **s)
        row = dict(zip(ROUND_COLUMNS, [k, t0, t1, round(enzo_s, 1), round(gas_s, 1), round(stars_s, 1), len(parents),
                   sum(p.mass for p in parents), len(rows), sum(float(r["mass_Msun"]) for r in rows),
                   len(s["id"]), float(s["mass"].sum()), len(r_id), float(sum(r_m)),
                   sum(p.mass for p in self.sampler.parents), int((~inside).sum()),
                   gas.mass(t1), float(np.median(drift)) if len(drift) else 0., float(drift.max()) if len(drift) else 0.,
                   str(new.path.relative_to(self.out))]))
        self.rounds.append(row)
        self.write_csv("rounds.csv", self.rounds, ROUND_COLUMNS)
        st.update(round=k + 1, step=self.stars.step, time=t1, restart=str(new.path.relative_to(self.out)),
                  log_sizes=births.log_sizes(self.run_dir), next_parent=st["next_parent"] + len(parents))
        self.save_state()
        self.prune(k, restart, out1, gas_dir)
        self.log(f"round {k}: t = {t1:.5f} Myr, +{len(parents)} parents, +{len(rows)} stars, "
                 f"{len(s['id'])} stars ({s['mass'].sum():.1f} Msun), reservoirs {sum(r_m):.1f} Msun, "
                 f"Enzo drift median {row['enzo_drift_median_pc']:.2e} pc; "
                 f"Enzo {enzo_s:.0f} s, gas {gas_s:.0f} s, stars {stars_s:.0f} s")
        return row

    def control_round(self, k, t0, t1, restart, o0, out1, o1, parents, enzo_s):
        """The rest of a control round: Enzo's output is the next restart as it is."""
        st = self.state
        n0, n1 = len(o0.read_particles()["id"]), len(o1.read_particles()["id"])
        if n1 - n0 != len(parents):
            raise RuntimeError(f"{n1 - n0} more particles in the output than in the restart, but "
                               f"{len(parents)} new parents in the birth logs (did a parent leave the domain?)")
        rows = self.sampler.add(parents, self.units) if parents else []
        self.write_csv("events.csv", self.sampler.events, EVENT_COLUMNS)
        self.write_csv("parents.csv", [dict(zip(PARENT_COLUMNS, [p.id, p.enzo_id, p.mode, p.time, p.mass,
                                                                 *p.position, *p.velocity, p.cell_width,
                                                                 p.metallicity])) for p in self.sampler.parents],
                       PARENT_COLUMNS)
        row = dict(zip(ROUND_COLUMNS, [k, t0, t1, round(enzo_s, 1), 0., 0., len(parents),
                   sum(p.mass for p in parents), len(rows), sum(float(r["mass_Msun"]) for r in rows),
                   0, 0., 0, 0., sum(p.mass for p in self.sampler.parents), 0, float("nan"), 0., 0.,
                   str(out1.relative_to(self.out))]))
        self.rounds.append(row)
        self.write_csv("rounds.csv", self.rounds, ROUND_COLUMNS)
        st.update(round=k + 1, time=t1, restart=str(out1.relative_to(self.out)),
                  log_sizes=births.log_sizes(self.run_dir), next_parent=st["next_parent"] + len(parents))
        self.save_state()
        # keep the start, and the output of every keep_every-th round; the restart just used goes
        # unless it is one of those (it is the output of round k - 1)
        if k > 0 and not self.kept(k - 1):
            shutil.rmtree(restart.parent, ignore_errors=True)
        self.log(f"round {k} (control): t = {t1:.5f} Myr, +{len(parents)} parents "
                 f"({n1} Enzo particles); Enzo {enzo_s:.0f} s")
        return row

    def kept(self, k):
        keep = self.config["keep_every"]
        return bool(keep) and k % keep == 0

    def prune(self, k, restart, out1, gas_dir):
        """Keep round k's gas grids, Enzo output and restart only every keep_every rounds (and the
        start output). The next restart shares unchanged files with out1 as hard links."""
        if self.kept(k):
            return
        if k:
            (self.out / "stars" / f"round_{k:04d}.npz").unlink(missing_ok=True)
        shutil.rmtree(gas_dir, ignore_errors=True)
        shutil.rmtree(out1.parent, ignore_errors=True)
        if k > 0:
            shutil.rmtree(restart.parent, ignore_errors=True)

    # ------------------------------------------------------------------ the loop
    def run(self, max_rounds=None, max_wall_hours=None):
        if (self.out / "state.json").exists():
            self.resume()
        else:
            self.out.mkdir(parents=True, exist_ok=True)
            self.setup()
            self.rounds = []
            self.stars = self.new_stars()
        start, done = wallclock.time(), 0
        try:
            while self.state["time"] < self.config["end_Myr"] - 1e-9:
                if max_rounds is not None and done >= max_rounds:
                    break
                if max_wall_hours and wallclock.time() - start > 3600 * max_wall_hours:
                    self.log("wall-time limit: stopping after a complete round")
                    return 3
                self.round()
                done += 1
        finally:
            if getattr(self, "stars", None) is not None and hasattr(self.stars, "stop") \
                    and getattr(self.stars, "started", False):
                self.stars.stop()
        return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, help="stop after this many rounds")
    ap.add_argument("--max-wall-hours", type=float)
    a = ap.parse_args(argv)
    config = json.loads(Path(a.config).read_text())
    out = Path(a.out)
    if (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text())
        merged = expand({**DEFAULTS, **config, "gas_box": {**DEFAULTS["gas_box"], **config.get("gas_box", {})}})
        if saved != json.loads(json.dumps(merged)):
            raise SystemExit(f"{a.config} differs from {out}/config.json; resume with the same config")
    return Loop(config, out).run(a.rounds, a.max_wall_hours)


if __name__ == "__main__":
    raise SystemExit(main())
