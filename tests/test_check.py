import h5py
import numpy as np
import pytest

from enzolive.check import leaf_masks, gas_cells, identical, set_param, prepare, TEST_STAR_ID
from enzolive.restart import Output, MSUN, PC
from tests.test_restart import make_output


def add_fields(out, rho=2.0, v=(1.0, 0.0, -1.0), b=(0.5, 0.0, 0.0)):
    """Uniform active-cell fields (stored z, y, x) on every grid of a made-up output."""
    for g in out.grids:
        with h5py.File(out.file_of(g), "r+") as f:
            d = f[f"Grid{g.id:08d}"]
            for k in list(d):
                del d[k]
            shape = tuple(g.cells[::-1])
            d["Density"] = np.full(shape, rho)
            for a, val in zip("xyz", v):
                d[f"{a}-velocity"] = np.full(shape, val)
            for a, val in zip("xyz", b):
                d[f"B{a}"] = np.full(shape, val)


def test_leaf_cells_cover_the_box_once(tmp_path):
    out = make_output(tmp_path)
    add_fields(out)
    root, sub = leaf_masks(out)
    assert (~root).sum() == 2 ** 3 and sub.all()      # the subgrid hides 2^3 root cells of 1/8
    c = gas_cells(out)
    box = 2.0 * out.density * out.length ** 3 / MSUN
    assert c["mass"].sum() == pytest.approx(box, rel=1e-12)
    assert len(c["mass"]) == 8 ** 3 - 8 + 4 ** 3
    assert np.allclose(c["v"], [1, 0, -1] * np.array(out.velocity / 1e5))
    # cell centres lie inside the box and not in the covered root cells
    assert ((c["pos"] > 0) & (c["pos"] < out.length / PC)).all()


def test_identical(tmp_path):
    a = make_output(tmp_path, "DD0000")
    add_fields(a)
    b = make_output(tmp_path, "DD0001")
    add_fields(b)
    assert identical(a, b)
    add_fields(b, rho=2.0 + 1e-15)
    assert not identical(a, b)


def test_set_param(tmp_path):
    p = tmp_path / "par"
    p.write_text("StopTime            = 0.096\nStopTimeX = 1\n")
    set_param(p, "StopTime", repr(0.0592))
    assert p.read_text().splitlines()[0] == "StopTime            = 0.0592"
    with pytest.raises(KeyError):
        set_param(p, "Missing", 1)
    set_param(p, "StopTime", np.float64(0.0592))       # NumPy numbers written as plain numbers
    assert p.read_text().splitlines()[0] == "StopTime            = 0.0592"
    set_param(p, "StopTime", np.int64(3))
    assert p.read_text().splitlines()[0] == "StopTime            = 3"


def test_prepare_star(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    o36 = make_output(run, "DD0036")
    add_fields(o36)
    o37 = make_output(run, "DD0037")
    add_fields(o37)
    # a parent in DD0037, which the star variant copies the place of
    from enzolive.restart import write_output
    parent = {"id": np.array([0]), "pos": np.array([[20., 20., 20.]]), "vel": np.zeros((1, 3)), "mass": np.array([10.])}
    import shutil
    w = write_output(o37, run / "DDtmp", parent)
    shutil.rmtree(run / "DD0037")
    (run / "DDtmp").rename(run / "DD0037")
    for f in (run / "DD0037").iterdir():
        f.write_bytes(f.read_bytes().replace(b"./DDtmp/", b"./DD0037/")) if f.suffix in ("", ".hierarchy", ".boundary") else None
    (run / "DD0037" / "out").rename(run / "DD0037" / "out_0037")
    (run / "DD0037" / "out.hierarchy").rename(run / "DD0037" / "out_0037.hierarchy")
    (run / "DD0036" / "out").rename(run / "DD0036" / "out_0036")
    (run / "DD0036" / "out.hierarchy").rename(run / "DD0036" / "out_0036.hierarchy")
    (run / "bw_heatcool_no_scale_fixed.h5").write_text("table")
    r = prepare(run, 36, tmp_path / "chk", "star")
    p = Output(r).read_particles()
    assert list(p["id"]) == [TEST_STAR_ID] and p["mass"][0] == pytest.approx(100.)
    np.testing.assert_allclose(p["pos"][0], [20., 20., 20.])
    np.testing.assert_allclose(p["vel"][0], [1, 0, -1] * np.array(Output(r).velocity / 1e5))
    assert Output(r).param("StopTime") == repr(Output(run / "DD0037" / "out_0037").time)
    assert not (tmp_path / "chk" / "star" / "DD0036").exists()
