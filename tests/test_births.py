import numpy as np
import pytest

from enzopetar import groups
from enzopetar.enzo_births import Parent
from enzopetar.sampling import EVENT_COLUMNS

from enzolive.births import Sampler, truncate_logs, log_sizes

UNITS = dict(DensityUnits=3.8911e-24, LengthUnits=3.95e20, TimeUnits=1.714e15, StarParticleCreation=32768)


def parents(n=60, seed=1):
    rng = np.random.default_rng(seed)
    t = np.sort(3.17 + rng.uniform(0, 0.4, n))
    return [Parent(k, 15, float(t[k]), 10.0, rng.normal(65, 0.4, 3), rng.normal(0, 1, 3), 0.125, 0.0)
            for k in range(n)]


def chunks(ps, width=2.0 ** -6):
    out, t = [], ps[0].time
    while ps:
        out.append([p for p in ps if p.time < t + width])
        ps = [p for p in ps if p.time >= t + width]
        t += width
    return out


def test_rounds_give_the_one_pass_stars_and_conserve_mass():
    ps = parents()
    s = Sampler()
    got = []
    for chunk in chunks(ps):
        got += s.add(chunk, UNITS)
        stars = sum(float(e["mass_Msun"]) for e in s.events)
        assert stars + sum(r[0] for r in s.reservoirs().values()) == pytest.approx(10.0 * len(s.parents))
    once = groups.sample(ps, groups.with_defaults({}), ".", UNITS, EVENT_COLUMNS)[0]
    assert got == once and len(got) > 50


def test_a_pool_rule_that_rewrites_earlier_stars_is_refused():
    s = Sampler({"pooling": dict(dx_pc=0.5, dt_Myr=0.1, spawn="at_close")})
    with pytest.raises(RuntimeError, match="changed the stars of earlier parents"):
        for chunk in chunks(parents()):
            s.add(chunk, UNITS)


def test_truncate_logs(tmp_path):
    a, b = tmp_path / "star_births_rank_000000.csv", tmp_path / "star_births_rank_000001.csv"
    a.write_text("h\n1\n")
    sizes = log_sizes(tmp_path)
    a.write_text("h\n1\n2\n")
    b.write_text("h\n3\n")
    truncate_logs(tmp_path, sizes)
    assert a.read_text() == "h\n1\n" and not b.exists()
