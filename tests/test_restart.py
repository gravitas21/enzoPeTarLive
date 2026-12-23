import hashlib
from pathlib import Path

import h5py
import numpy as np
import pytest

from enzolive.restart import Output, write_output, MSUN, PC

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "mode15"

PARAMS = """InitialTime         = 0.05
StopTime            = 0.096
TopGridDimensions   = 8 8 8
DataDumpNumber      = 2
dtDataDump          = 0.0016
LengthUnits  = 3.95e+20
DensityUnits    = 3.8911e-24
TimeUnits    = 1.714e+15
NumberOfParticles      = {n} (do not modify)
NumberOfParticleAttributes            = 3
BoundaryConditionName      = ./{d}/out.boundary
"""

BLOCK = """
Grid = {gid}
Task              = 0
GridRank          = 3
GridDimension     = {dim} {dim} {dim}
GridStartIndex    = 3 3 3
GridEndIndex      = {end} {end} {end}
GridLeftEdge      = {l} {l} {l}
GridRightEdge     = {r} {r} {r}
Time              = 0.05
SubgridsAreStatic = 0
NumberOfBaryonFields = 1
FieldType = 0
BaryonFileName = ./{d}/out.cpu000{cpu}
CourantSafetyNumber    = 0.400000
PPMFlatteningParameter = 0
PPMDiffusionParameter  = 0
PPMSteepeningParameter = 0
NumberOfParticles   = 0
NumberOfActiveParticles = 0
PresentParticleTypes =
ParticleTypeCounts =
GravityBoundaryType = {gb}
Pointer: Grid[{gid}]->NextGridThisLevel = 0
"""


def make_output(tmp, d="DD0000"):
    """A root grid of 8^3 cells and one level-1 subgrid of 4^3 cells covering [0.5, 0.75)^3."""
    (tmp / d).mkdir()
    (tmp / d / "out").write_text(PARAMS.format(n=0, d=d))
    blocks = [BLOCK.format(gid=1, dim=14, end=10, l=0, r=1, d=d, cpu=0, gb=0),
              BLOCK.format(gid=2, dim=10, end=6, l=0.5, r=0.75, d=d, cpu=1, gb=2)]
    (tmp / d / "out.hierarchy").write_text("".join(blocks).lstrip("\n"))
    (tmp / d / "out.boundary").write_text(f"BaryonFileName       = ./{d}/out.boundary.hdf\n")
    (tmp / d / "out.boundary.hdf").write_bytes(b"x")
    for gid, cpu, n in ((1, 0, 14), (2, 1, 10)):
        with h5py.File(tmp / d / f"out.cpu000{cpu}", "w") as f:
            f.create_dataset(f"Grid{gid:08d}/Density", data=np.ones((n, n, n)))
    return Output(tmp / d / "out")


def stars(o):
    pc = o.length / PC
    pos = np.array([[0.6, 0.6, 0.6], [0.2, 0.3, 0.4], [0.9, 0.1, 0.5]]) * pc
    return {"id": np.array([7, 10**12 + 1, 10**12 + 2]), "pos": pos,
            "vel": np.array([[1., -2., 3.], [0., 0., 0.5], [-4., 1., 0.]]),
            "mass": np.array([12.5, 0.3, 1.0]),
            "creation_time": np.array([2.5, 2.7, 2.7])}


def test_round_trip_and_placement(tmp_path):
    src = make_output(tmp_path)
    s = stars(src)
    new = write_output(src, tmp_path / "RS0001", s)
    p = new.read_particles()
    order = np.argsort(p["id"])
    np.testing.assert_array_equal(p["id"][order], s["id"])
    np.testing.assert_allclose(p["pos"][order], s["pos"], rtol=1e-12)
    np.testing.assert_allclose(p["vel"][order], s["vel"], rtol=1e-12)
    np.testing.assert_allclose(p["mass"][order], s["mass"], rtol=1e-12)
    np.testing.assert_allclose(p["creation_time"][order], s["creation_time"], rtol=1e-12)
    # the star inside the subgrid sits in it, the others in the root grid
    assert dict(zip(p["id"], p["grid"])) == {7: 2, 10**12 + 1: 1, 10**12 + 2: 1}
    # stored mass is a density on the host grid's cells: dx = 1/16 on the subgrid
    with h5py.File(tmp_path / "RS0001" / "out.cpu0001") as f:
        stored = f["Grid00000002/particle_mass"][0]
    assert stored == pytest.approx(12.5 * MSUN / (src.density * (src.length / 16) ** 3), rel=1e-12)
    assert new.param("NumberOfParticles") == "3"


def test_hierarchy_and_paths(tmp_path):
    src = make_output(tmp_path)
    write_output(src, tmp_path / "RS0001", stars(src))
    h = (tmp_path / "RS0001" / "out.hierarchy").read_text()
    assert "DD0000" not in h and "./RS0001/out.cpu0001" in h
    blocks = h.split("\nGrid = ")
    root, sub = blocks[0], blocks[1]
    # Enzo reads: NumberOfParticles, NumberOfActiveParticles + 2 lines, ParticleFileName, GravityBoundaryType
    for block, n, cpu in ((root, 2, 0), (sub, 1, 1)):
        lines = [l for l in block.splitlines()]
        i = next(k for k, l in enumerate(lines) if l.startswith("NumberOfParticles"))
        assert lines[i] == f"NumberOfParticles   = {n}"
        assert lines[i + 1].startswith("NumberOfActiveParticles = 0")
        assert lines[i + 3] == f"ParticleTypeCounts = {n} "
        assert lines[i + 4] == f"ParticleFileName = ./RS0001/out.cpu000{cpu}"
        assert lines[i + 5].startswith("GravityBoundaryType")
    assert "./RS0001/out.boundary" in (tmp_path / "RS0001" / "out").read_text()
    assert "./RS0001/out.boundary.hdf" in (tmp_path / "RS0001" / "out.boundary").read_text()


def test_replacing_and_removing(tmp_path):
    src = make_output(tmp_path)
    first = write_output(src, tmp_path / "RS0001", stars(src))
    # replace by a single star in the root grid: the subgrid must lose its particles and its file line
    one = {"id": np.array([5]), "pos": np.array([[10., 10., 10.]]), "vel": np.zeros((1, 3)), "mass": np.array([2.])}
    second = write_output(first, tmp_path / "RS0002", one)
    p = second.read_particles()
    assert list(p["id"]) == [5] and list(p["grid"]) == [1]
    sub = (tmp_path / "RS0002" / "out.hierarchy").read_text().split("\nGrid = ")[1]
    assert "NumberOfParticles   = 0" in sub and "ParticleFileName" not in sub
    with h5py.File(tmp_path / "RS0002" / "out.cpu0001") as f:
        assert not [k for k in f["Grid00000002"] if k.startswith("particle")]
    # and empty
    none = {"id": np.zeros(0, int), "pos": np.zeros((0, 3)), "vel": np.zeros((0, 3)), "mass": np.zeros(0)}
    assert len(write_output(second, tmp_path / "RS0003", none).read_particles()["id"]) == 0


def test_source_untouched(tmp_path):
    src = make_output(tmp_path)
    before = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in (tmp_path / "DD0000").iterdir()}
    write_output(src, tmp_path / "RS0001", stars(src))
    after = {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in (tmp_path / "DD0000").iterdir()}
    assert before == after
    assert len(Output(tmp_path / "DD0000" / "out").read_particles()["id"]) == 0


def test_refuses_bad_input(tmp_path):
    src = make_output(tmp_path)
    s = stars(src)
    s["id"][1] = s["id"][0]
    with pytest.raises(ValueError, match="unique"):
        write_output(src, tmp_path / "RS0001", s)
    s = stars(src)
    s["pos"][0, 0] = -1.
    with pytest.raises(ValueError, match="outside"):
        write_output(src, tmp_path / "RS0002", s)
    with pytest.raises(FileExistsError):
        write_output(src, tmp_path / "DD0000", stars(src))


@pytest.mark.skipif(not (REAL / "DD0037").exists(), reason="needs data/mode15/DD0036 and DD0037")
def test_real_dd0037_parents_into_dd0036():
    """Put DD0037's two parents into DD0036; they must land at the same refinement level."""
    import shutil
    d36, d37 = Output(REAL / "DD0036/v10_B10_th60_b05_0036"), Output(REAL / "DD0037/v10_B10_th60_b05_0037")
    p37 = d37.read_particles()
    assert len(p37["id"]) == 2 and np.allclose(p37["mass"], 10.0032, rtol=1e-4)
    target = REAL / "RS_test"
    shutil.rmtree(target, ignore_errors=True)
    try:
        new = write_output(d36, target, p37)
        p = new.read_particles()
        for k in ("id", "pos", "vel", "mass", "creation_time", "dynamical_time"):
            np.testing.assert_allclose(p[k], p37[k], rtol=1e-12)
        dx = {g.id: g.dx for g in new.grids}
        assert all(dx[g] == pytest.approx(1 / 1024) for g in p["grid"])
        assert len(new.grids) == len(d36.grids) and new.param("NumberOfParticles") == "2"
        assert len(d36.read_particles()["id"]) == 0
    finally:
        shutil.rmtree(target, ignore_errors=True)
