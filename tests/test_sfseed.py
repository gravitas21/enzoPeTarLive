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
              "&LevelCycleCount[level]", "+ k - 1, sfstep)"):
        assert s in p


@pytest.mark.skipif(not (shutil.which("gfortran") and (SEED_SRC / "sf_uniform.F").exists()),
                    reason="needs gfortran and the patched tree build/enzo-dev-seed")
def test_fortran_matches_reference():
    sfseed.check(str(SEED_SRC))
