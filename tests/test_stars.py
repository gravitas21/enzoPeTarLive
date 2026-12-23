"""PeTarStars against the ballistic stand-in: one star in a gas field follows the same path (PeTar's
drift of a lone star is a straight line). Needs AMUSE with PeTar (Rivanna's enzopetar environment)."""
import numpy as np
import pytest

from enzolive.stars import BallisticStars, events_from_rows

amuse = pytest.importorskip("amuse.community.petar.interface")

CFG = dict(bridge_dt_Myr=2.0 ** -8, dt_soft_Myr=2.0 ** -14, epsilon_pc=0.0, r_out_pc=0.005,
           number_of_workers=1, channel_type="sockets")


class Gas:
    """A uniform-density sphere's interior: acceleration -k (x - c), potential k |x - c|^2 / 2."""
    k, c = 0.5, np.array([64., 64., 64.])

    def acceleration(self, x, t):
        return -self.k * (np.asarray(x) - self.c)

    def potential(self, x, t):
        d = np.asarray(x) - self.c
        return 0.5 * self.k * np.einsum("ij,ij->i", d, d)

    def mass(self, t):
        return 1.0


def row(i, t, x, v, m=1.0):
    return dict(star_id=f"{i}:0", parent_id=i, formation_mode=15, birth_time_Myr=t, mass_Msun=m,
                x_pc=x[0], y_pc=x[1], z_pc=x[2], vx_kms=v[0], vy_kms=v[1], vz_kms=v[2], metallicity_fraction=0.)


def test_lone_star_matches_ballistic():
    from enzolive.stars import PeTarStars
    t0 = 3.0
    ev = events_from_rows([row(0, t0 + 0.001, [65., 64., 64.], [0., 1., 0.])])
    a, b = PeTarStars(CFG, t0), BallisticStars(CFG, t0)
    try:
        for s in (a, b):
            s.add_events(ev)
            for k in range(1, 5):
                s.evolve_to(t0 + k * 2.0 ** -6, Gas())
        sa, sb = a.state(), b.state()
        assert list(sa["id"]) == list(sb["id"])
        np.testing.assert_allclose(sa["pos"], sb["pos"], atol=1e-8)
        np.testing.assert_allclose(sa["vel"], sb["vel"], atol=1e-8)
    finally:
        a.stop()


def test_restore_continues_the_same_path():
    from enzolive.stars import PeTarStars
    t0 = 3.0
    ev = events_from_rows([row(0, t0 + 0.001, [65., 64., 64.], [0., 1., 0.]),
                           row(1, t0 + 0.002, [64., 65., 64.], [1., 0., 0.], 5.0)])
    one = PeTarStars(CFG, t0)
    two = PeTarStars(CFG, t0)
    try:
        one.add_events(ev)
        two.add_events(ev)
        for k in range(1, 3):
            one.evolve_to(t0 + k * 2.0 ** -6, Gas())
            two.evolve_to(t0 + k * 2.0 ** -6, Gas())
        saved, step = two.state(), two.step
        two.stop()
        two = PeTarStars(CFG, t0)
        two.restore(saved, ev, step)
        for k in range(3, 5):
            one.evolve_to(t0 + k * 2.0 ** -6, Gas())
            two.evolve_to(t0 + k * 2.0 ** -6, Gas())
        np.testing.assert_allclose(two.state()["pos"], one.state()["pos"], atol=1e-6)
    finally:
        one.stop()
        two.stop()
