import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from enzopetar import groups
from enzopetar.sampling import EVENT_COLUMNS

from enzolive.loop import Loop, outputs_in, RESERVOIR_ID0
from enzolive.restart import Output
from enzolive.stars import BallisticStars, STAR_ID0
from tests.fake_enzo import FakeEnzo
from tests.test_check import add_fields
from tests.test_restart import make_output

R = 2.0 ** -6
CC = """UsePhysicalUnit = 1
ComovingCoordinates = 0
LengthUnits = 3.95e+20
DensityUnits = 3.8911e-24
TimeUnits = 1.714e+15
TopGridDimensions = 8 8 8
StarParticleCreation = 32768
"""


def enzo_run(tmp_path):
    """A made-up origins2 run folder with a start output DD0001 (no particles)."""
    run = tmp_path / "origins"
    run.mkdir()
    o = make_output(run, "DD0001")
    add_fields(o)
    (run / "CollidingClouds.enzo").write_text(CC)
    (run / "bw_heatcool_no_scale_fixed.h5").write_text("table")
    return run, o.time_myr


def schedule(t0):
    """Eight 10 Msun parents in one place over ~4 rounds: pooled, with stars and reservoirs."""
    rng = np.random.default_rng(3)
    out = []
    for j in range(8):
        tb = t0 + R * (0.3 + 0.45 * j)
        out.append((tb, np.array([64., 64., 64.]) + rng.normal(0, 0.1, 3), np.array([1., -0.5, 0.2]), 10.0))
    return out


def config(run, **kw):
    return dict(enzo_run=str(run), start_dd=1, end_Myr=99., round_Myr=R, bridge_dt_Myr=R / 4,
                gas_box=dict(centre_pc=[64, 64, 64], half_pc=24, cell_pc=4), keep_every=2, **kw)


def run_loop(tmp_path, name, rounds, enzo, out=None):
    run, t0 = enzo_run(tmp_path) if not (tmp_path / "origins").exists() else (tmp_path / "origins", None)
    loop = Loop(config(run), out or tmp_path / name, enzo=enzo, stars_factory=BallisticStars, log=lambda *_: None)
    loop.run(max_rounds=rounds)
    return loop


def final_particles(loop):
    return Output(loop.out / loop.state["restart"]).read_particles()


def test_rounds_conserve_mass_and_replace_parents(tmp_path):
    run, t0 = enzo_run(tmp_path)
    sched = schedule(t0)
    loop = run_loop(tmp_path, "out", 5, FakeEnzo(sched, ids_from_zero=True))
    assert loop.state["round"] == 5 and loop.state["time"] == pytest.approx(t0 + 5 * R)
    p = final_particles(loop)
    assert (p["id"] >= STAR_ID0).all()                                    # no Enzo parents left
    stars, res = p["id"] < RESERVOIR_ID0, p["id"] >= RESERVOIR_ID0
    assert stars.sum() > 0 and res.sum() >= 1
    assert p["mass"].sum() == pytest.approx(80.0, rel=1e-10)              # 8 x 10 Msun, all kept
    s = loop.stars.state()
    order = np.argsort(p["id"][stars])
    np.testing.assert_array_equal(p["id"][stars][order], np.sort(s["id"]))
    np.testing.assert_allclose(p["pos"][stars][order], s["pos"][np.argsort(s["id"])], atol=1e-9)
    # Enzo's ids repeat across rounds; the loop's own parent numbers do not
    parents = loop.read_csv("parents.csv")
    assert [int(r["id"]) for r in parents] == list(range(8))
    assert len({r["enzo_id"] for r in parents}) < 8


def test_incremental_sampling_equals_one_pass(tmp_path):
    run, t0 = enzo_run(tmp_path)
    loop = run_loop(tmp_path, "out", 5, FakeEnzo(schedule(t0)))
    parents = [Loop.parent_from(r) for r in loop.read_csv("parents.csv")]
    events = groups.sample(parents, groups.with_defaults({}), ".", loop.units, EVENT_COLUMNS)[0]
    assert [e["star_id"] for e in events] == [r["star_id"] for r in loop.read_csv("events.csv")]


def test_resume_matches_one_go(tmp_path):
    run, t0 = enzo_run(tmp_path)
    one = run_loop(tmp_path, "one", 5, FakeEnzo(schedule(t0)))
    two = run_loop(tmp_path, "two", 2, FakeEnzo(schedule(t0)))
    two = run_loop(tmp_path, "two", 3, FakeEnzo(schedule(t0)))
    assert two.state["round"] == 5
    a, b = final_particles(one), final_particles(two)
    ia, ib = np.argsort(a["id"]), np.argsort(b["id"])
    np.testing.assert_array_equal(a["id"][ia], b["id"][ib])
    np.testing.assert_allclose(a["pos"][ia], b["pos"][ib], atol=1e-9)
    np.testing.assert_allclose(a["mass"][ia], b["mass"][ib])
    assert one.read_csv("events.csv") == two.read_csv("events.csv")
    assert [r["round"] for r in two.read_csv("rounds.csv")] == [str(k) for k in range(5)]


def test_resume_exact_under_legacy_numpy_printing(tmp_path):
    """Some package on Rivanna sets NumPy's legacy printing (str of a float64 = 12 digits); tables
    must still read back exactly, or resuming re-samples from rounded parent positions."""
    old = np.get_printoptions()
    np.set_printoptions(legacy="1.13")
    try:
        test_resume_matches_one_go(tmp_path)
    finally:
        np.set_printoptions(**old)


def test_failed_round_is_redone_cleanly(tmp_path):
    run, t0 = enzo_run(tmp_path)
    one = run_loop(tmp_path, "one", 5, FakeEnzo(schedule(t0)))
    crashing = FakeEnzo(schedule(t0), fail_in_round=2)
    with pytest.raises(RuntimeError, match="simulated"):
        run_loop(tmp_path, "two", 5, crashing)
    two = run_loop(tmp_path, "two", 3, crashing)          # resumes at round 2, logs cut back first
    assert two.state["round"] == 5
    a, b = final_particles(one), final_particles(two)
    np.testing.assert_allclose(np.sort(a["mass"]), np.sort(b["mass"]))
    assert one.read_csv("parents.csv") == two.read_csv("parents.csv")


def test_pruning_keeps_every_other_round(tmp_path):
    run, t0 = enzo_run(tmp_path)
    loop = run_loop(tmp_path, "out", 5, FakeEnzo(schedule(t0)))
    times = sorted(round((Output(p).time_myr - t0) / R) for p in outputs_in(loop.out / "run"))
    # kept rounds 0, 2, 4 keep their restart (times 0, 2, 4) and Enzo's output at their end (1, 3, 5),
    # so each can be re-run; plus the latest restart (5)
    assert times == [0, 1, 2, 3, 4, 5, 5]
    assert sorted(d.name for d in (loop.out / "gas").iterdir()) == ["round_0000", "round_0002", "round_0004"]
    # star states at the start of kept rounds (0 has none: no stars yet) and the latest
    assert sorted(f.name for f in (loop.out / "stars").iterdir()) == ["round_0002.npz", "round_0004.npz", "round_0005.npz"]


def test_seed_written_and_checked(tmp_path):
    """sf_seed goes into the start restart (and so into every output); an Enzo that drops it
    (the unpatched build) stops the loop."""
    run, t0 = enzo_run(tmp_path)
    loop = Loop(config(run, sf_seed=7), tmp_path / "out", enzo=FakeEnzo(schedule(t0)),
                stars_factory=BallisticStars, log=lambda *_: None)
    loop.run(max_rounds=2)
    assert Output(loop.out / loop.state["restart"]).param("StarMakerRandomSeed") == "7"

    class Unpatched(FakeEnzo):
        def run(self, run_dir, restart, k):
            new = super().run(run_dir, restart, k)
            pf = Path(new)
            pf.write_text("".join(l for l in pf.read_text().splitlines(True) if not l.startswith("StarMakerRandomSeed")))
            return new
    bad = Loop(config(run, sf_seed=7), tmp_path / "bad", enzo=Unpatched(schedule(t0)),
               stars_factory=BallisticStars, log=lambda *_: None)
    with pytest.raises(RuntimeError, match="StarMakerRandomSeed"):
        bad.run(max_rounds=1)


def test_start_output_must_be_empty(tmp_path):
    run, t0 = enzo_run(tmp_path)
    from enzolive.restart import write_output
    o = Output(run / "DD0001" / "out")
    write_output(o, run / "DD0002", dict(id=np.array([1]), pos=np.array([[10., 10, 10]]), vel=np.zeros((1, 3)),
                                         mass=np.array([1.])))
    loop = Loop({**config(run), "start_dd": 2}, tmp_path / "out", enzo=FakeEnzo([]), stars_factory=BallisticStars)
    with pytest.raises(ValueError, match="already has particles"):
        loop.run(max_rounds=1)


def test_control_run_keeps_enzo_parents(tmp_path):
    """control: the same rounds, Enzo's own output as the next restart (parents stay Enzo particles),
    the same parents and sampled events as the coupled run, resumable, pruned like the coupled run."""
    run, t0 = enzo_run(tmp_path)
    coupled = run_loop(tmp_path, "coupled", 5, FakeEnzo(schedule(t0)))
    mk = lambda out: Loop(config(run, control=True), out, enzo=FakeEnzo(schedule(t0)),
                          stars_factory=BallisticStars, log=lambda *_: None)
    ctl = mk(tmp_path / "control")
    ctl.run(max_rounds=5)
    assert ctl.state["round"] == 5 and Path(ctl.state["restart"]).parts[1].startswith("DD")
    p = final_particles(ctl)
    assert len(p["id"]) == 8 and (p["id"] < STAR_ID0).all()
    np.testing.assert_allclose(np.sort(p["mass"]), 10.0)
    no_enzo_id = lambda rows: [{k: v for k, v in r.items() if k != "enzo_id"} for r in rows]
    assert no_enzo_id(ctl.read_csv("parents.csv")) == no_enzo_id(coupled.read_csv("parents.csv"))
    assert ctl.read_csv("events.csv") == coupled.read_csv("events.csv")
    assert [r["parents_new"] for r in ctl.read_csv("rounds.csv")] == \
           [r["parents_new"] for r in coupled.read_csv("rounds.csv")]
    times = sorted(round((Output(q).time_myr - t0) / R) for q in outputs_in(ctl.out / "run"))
    assert times == [0, 1, 3, 5]          # start, outputs of kept rounds 0, 2, 4 (at 1, 3, 5)
    # in two goes
    two = mk(tmp_path / "two")
    two.run(max_rounds=2)
    two = mk(tmp_path / "two")
    two.run(max_rounds=3)
    assert two.read_csv("parents.csv") == ctl.read_csv("parents.csv")
    np.testing.assert_allclose(np.sort(final_particles(two)["mass"]), np.sort(p["mass"]))
