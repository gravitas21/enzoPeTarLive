"""The patched Enzo's mode 15 draws (enzolive.sfseed is the reference for sf_uniform.F)."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from enzolive import sfseed

LIVE = Path(__file__).resolve().parents[1]
SEED_SRC = LIVE / "build" / "enzo-dev-seed" / "src" / "enzo"


def test_uniform_is_uniform_and_reproducible():
    u = np.array([sfseed.uniform(*c) for c in sfseed.cases(20000)])
    assert 0 < u.min() and u.max() < 1
    h, _ = np.histogram(u, 20, (0, 1))
    assert ((h - len(u) / 20) ** 2 / (len(u) / 20)).sum() / 19 < 2.0
    assert sfseed.uniform(1, 3, 5, 6, 7, 33103) == sfseed.uniform(1, 3, 5, 6, 7, 33103)
    # every input matters
    base = (1, 3, 5, 6, 7, 33103)
    for k in range(6):
        c = list(base)
        c[k] = c[k] + 1
        assert sfseed.uniform(*c) != sfseed.uniform(*base)


def test_patch_adds_sf_uniform_and_the_parameter():
    p = (LIVE / "patches" / "enzo-sf-seed.patch").read_text()
    for s in ("+++ b/src/enzo/sf_uniform.F", "StarMakerRandomSeed = %\"ISYM", "&StarMakerRandomSeed",
              "sf_uniform(sfseed, level", "sf_uniform.o", "call random_number(random)",
              "+ k - 1, sfstep)", "StarMakerTopCycle = MetaData.CycleNumber;",
              "int sfstep = (StarMakerTopCycle << 32) + LevelCycleCount[level];", "&sfstep );"):
        assert s in p


def test_rounds_do_not_share_draws():
    """LevelCycleCount restarts from 0 in each Enzo run of the loop; the top-grid cycle goes on.
    Round 0 of loop trial 2 ran top cycles 5159-5192 (level 3: 268 steps), round 1 from 5193."""
    r0 = {sfseed.step(5159 + c, n) for c in range(34) for n in range(268) if n // 8 == c}
    r1 = {sfseed.step(5193 + c, n) for c in range(30) for n in range(240) if n // 8 == c}
    assert len(r0) == 268 and not r0 & r1
    assert sfseed.uniform(1, 3, 5, 6, 7, sfseed.step(5159, 0)) != sfseed.uniform(1, 3, 5, 6, 7, sfseed.step(5193, 0))


@pytest.mark.skipif(not (shutil.which("gfortran") and (SEED_SRC / "sf_uniform.F").exists()),
                    reason="needs gfortran and the patched tree build/enzo-dev-seed")
def test_fortran_matches_reference():
    sfseed.check(str(SEED_SRC))
