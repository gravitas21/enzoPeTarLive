"""The stars between Enzo rounds: PeTar in the gas of the round (or a ballistic stand-in for tests).

Both keep the replays' bridge: kick-drift-kick steps of ``bridge_dt_Myr``, a star born in
(t - dt, t] joining at bridge time t, carried ballistically from its birth. Times are absolute
Enzo times in Myr; ``t0`` (the loop's start) is step 0. Each round sets the gas (a GridGas over
the round) and calls ``evolve_to``.

``PeTarStars`` reuses ``enzopetar.driver.Replay`` (kicks, PeTar drift, insertion, energy ledger);
PeTar is started at the first birth, since it cannot evolve an empty system. Star ids in Enzo are
STAR_ID0 + the star's event index.
"""
from __future__ import annotations

import math

import numpy as np

from enzopetar.driver import Replay, validate_config
from enzopetar.units import KMS_PC_MYR

STAR_ID0 = 10**12

EMPTY = dict(time=np.zeros(0), mass=np.zeros(0), position=np.zeros((0, 3)), velocity=np.zeros((0, 3)),
             parent_id=np.zeros(0, int), metallicity=np.zeros(0), star_id=[])


def events_from_rows(rows):
    """Replay-style event arrays (velocity in pc/Myr) from sampler event rows."""
    if not rows:
        return {k: v.copy() if hasattr(v, "copy") else [] for k, v in EMPTY.items()}
    get = lambda keys: np.array([[float(r[k]) for k in keys] for r in rows])
    return dict(time=get(["birth_time_Myr"])[:, 0], mass=get(["mass_Msun"])[:, 0],
                position=get(["x_pc", "y_pc", "z_pc"]),
                velocity=get(["vx_kms", "vy_kms", "vz_kms"]) * KMS_PC_MYR,
                parent_id=np.array([int(r["parent_id"]) for r in rows]),
                metallicity=get(["metallicity_fraction"])[:, 0], star_id=[r["star_id"] for r in rows])


def append_events(events, new):
    if len(new["time"]) and len(events["time"]) and new["time"].min() < events["time"].max() - 1e-12:
        raise ValueError("new stars must be born after the earlier ones")
    out = {k: (events[k] + new[k]) if k == "star_id" else np.concatenate([events[k], new[k]]) for k in events}
    order = np.argsort(out["time"], kind="stable")
    if not np.array_equal(order, np.arange(len(order))):
        raise ValueError("events out of birth order")
    return out


class _Bridge:
    """Bridge stepping shared by both: subclasses provide start(), advance(), insert_births()."""

    def due(self):
        """Some star is born by the current bridge time and not yet inserted."""
        t = self.events["time"]
        return self.next_event < len(t) and t[self.next_event] <= self.time + 1e-12 * max(1., abs(self.time))

    def evolve_to(self, t1, gas):
        self.gas = gas
        n = (t1 - self.time) / self.dt
        if n < -1e-9 or not math.isclose(n, round(n), abs_tol=1e-6):
            raise ValueError(f"{t1} Myr is not a whole number of bridge steps after {self.time} Myr")
        for _ in range(round(n)):
            if not self.started and self.due():
                self.start()
                self.insert_births()
            if self.started:
                self.advance()
                self.insert_births()
            else:
                self.step += 1
        if not self.started and self.due():
            self.start()
            self.insert_births()

    def add_events(self, new):
        self.events = append_events(self.events, new)


class PeTarStars(_Bridge, Replay):
    def __init__(self, config, t0, log_dir=None):
        from amuse.datamodel import Particles
        from amuse.units import nbody_system, units
        config = {"duration_Myr": 1.0, "output_every_steps": 1, **config}
        self.u, self.Particles = units, Particles
        self.dt, self.dt_soft = validate_config(config)
        self.config, self.gas, self.t0, self.log_dir = config, None, float(t0), log_dir
        self.converter = nbody_system.nbody_to_si(1 | units.parsec, 1 | units.Myr)
        self.epsilon = float(config.get("epsilon_pc", 0.))
        self.events = events_from_rows([])
        self.stars, self.code = Particles(), None
        self.next_event, self.step, self.code_step0 = 0, 0, 0
        self.W_gas, self.E_insert, self.max_lag = 0., 0., 0.

    @property
    def started(self):
        return self.code is not None

    def start(self, particles=None):
        u = self.u
        self.code = self.new_petar(self.converter)
        self.code.parameters.epsilon_squared = (self.epsilon | u.parsec) ** 2
        self.code.parameters.dt_soft = self.dt_soft | u.Myr
        self.code.parameters.dt_output = self.dt * self.config["output_every_steps"] | u.Myr
        if self.config.get("r_out_pc"):
            self.code.parameters.r_out = float(self.config["r_out_pc"]) | u.parsec
        self.code_step0 = self.step
        if particles is not None:
            self.code.particles.add_particles(particles)

    def state(self):
        """Stars now: Enzo id, mass (Msun), position (pc), velocity (km/s), birth time (Myr)."""
        if not self.started:
            return dict(id=np.zeros(0, np.int64), mass=np.zeros(0), pos=np.zeros((0, 3)),
                        vel=np.zeros((0, 3)), creation_time=np.zeros(0))
        self.code.particles.new_channel_to(self.stars).copy_attributes(["mass", "x", "y", "z", "vx", "vy", "vz"])
        u, s = self.u, self.stars
        return dict(id=STAR_ID0 + np.asarray(s.event_index, np.int64), mass=s.mass.value_in(u.MSun),
                    pos=s.position.value_in(u.parsec), vel=s.velocity.value_in(u.parsec / u.Myr) / KMS_PC_MYR,
                    creation_time=s.birth_time.value_in(u.Myr))

    def restore(self, saved, events, step):
        """Resume from a saved state (stars at bridge step ``step``): a new PeTar instance."""
        u = self.u
        self.events, self.step = events, int(step)
        n = len(saved["id"])
        self.next_event = n
        if n == 0:
            return
        p = self.Particles(n)
        p.mass = saved["mass"] | u.MSun
        p.position = saved["pos"] | u.parsec
        p.velocity = saved["vel"] * KMS_PC_MYR | u.parsec / u.Myr
        p.radius = 0 | u.parsec
        p.event_index = np.asarray(saved["id"]) - STAR_ID0
        p.parent_id = events["parent_id"][:n]
        p.birth_time = saved["creation_time"] | u.Myr
        p.metallicity = events["metallicity"][:n]
        self.stars.add_particles(p)
        self.start(p)


class BallisticStars(_Bridge):
    """Stand-in for tests: the same bridge and insertion, stars feel only the gas (no N-body)."""

    def __init__(self, config, t0, log_dir=None):
        self.dt = float(config["bridge_dt_Myr"])
        self.t0, self.step, self.next_event, self.gas = float(t0), 0, 0, None
        self.events = events_from_rows([])
        self.m, self.x, self.v = np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
        self.index, self.birth = np.zeros(0, np.int64), np.zeros(0)
        self.started = False

    @property
    def time(self):
        return self.t0 + self.step * self.dt

    def start(self, particles=None):
        self.started = True

    def kick(self, t, dt):
        if self.gas is not None and len(self.m):
            self.v = self.v + self.gas.acceleration(self.x, t) * dt

    def advance(self):
        self.kick(self.time, self.dt / 2)
        self.x = self.x + self.v * self.dt
        self.step += 1
        self.kick(self.time, self.dt / 2)

    def insert_births(self):
        t = self.events["time"]
        stop = int(np.searchsorted(t, self.time + 1e-12 * max(1., abs(self.time)), side="right"))
        sl = slice(self.next_event, stop)
        lag = self.time - t[sl]
        e = self.events
        self.m = np.concatenate([self.m, e["mass"][sl]])
        self.x = np.concatenate([self.x, e["position"][sl] + e["velocity"][sl] * lag[:, None]])
        self.v = np.concatenate([self.v, e["velocity"][sl]])
        self.index = np.concatenate([self.index, np.arange(self.next_event, stop)])
        self.birth = np.concatenate([self.birth, t[sl]])
        self.next_event = stop

    def state(self):
        return dict(id=STAR_ID0 + self.index, mass=self.m.copy(), pos=self.x.copy(),
                    vel=self.v / KMS_PC_MYR, creation_time=self.birth.copy())

    def restore(self, saved, events, step):
        self.events, self.step = events, int(step)
        n = len(saved["id"])
        self.next_event = n
        self.m, self.x = np.asarray(saved["mass"], float), np.asarray(saved["pos"], float)
        self.v = np.asarray(saved["vel"], float) * KMS_PC_MYR
        self.index = np.asarray(saved["id"], np.int64) - STAR_ID0
        self.birth = np.asarray(saved["creation_time"], float)
        self.started = n > 0

    def stop(self):
        pass
