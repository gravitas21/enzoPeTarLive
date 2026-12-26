"""Reference for the patched Enzo's mode 15 draws (patches/enzo-sf-seed.patch, sf_uniform.F).

With StarMakerRandomSeed = s != 0, a cell that would form less than StarMakerMinimumMass in one step
forms a parent if  uniform(s, level, ix, iy, iz, step) <= (its expected mass) / StarMakerMinimumMass,
where (ix, iy, iz) is the cell's global index on its level and step = step(CycleNumber,
LevelCycleCount[level]). The same cell at the same step draws the same number in every run with
the same seed. Not the time: it drifts at round-off between runs (first version, 2026-12-24, keyed
on the time's bits, and two seed-1 runs formed different parents). Not LevelCycleCount alone
(second version): Enzo reads it back only on a checkpoint restart, so it restarts from 0 in every
round of the loop and each round would repeat the draws of the last; the top-grid cycle number
continues across restarts (InitialCycleNumber).

    python3 -m enzolive.sfseed check ENZO_SRC   # compile sf_uniform.F there with gfortran, compare

Pure Python (no NumPy), so it runs with the system python3 in the build job.
"""
import os
import random
import subprocess
import sys
import tempfile

M32 = 0xFFFFFFFF
GOLDEN = 2654435769


def fmix32(h):
    h &= M32
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    h ^= h >> 16
    return h


def step(top_cycle, level_count):
    """The patched Enzo's draw key: (StarMakerTopCycle << 32) + LevelCycleCount[level]."""
    return (top_cycle << 32) + level_count


def uniform(seed, level, ix, iy, iz, step):
    words = (seed, level, ix, iy, iz, step & M32, (step >> 32) & M32)
    h = 2166136261
    for k, w in enumerate(words, start=1):
        h = fmix32(h ^ fmix32(((w & M32) + k * GOLDEN) & M32))
    return (h + 0.5) / 4294967296.0


def cases(n=2000, rng_seed=12345):
    r = random.Random(rng_seed)
    out = [(1, 3, 0, 0, 0, 0), (1, 3, 1023, 1023, 1023, 33103), (-5, 0, -1, -2, 7, 2**40 + 3)]
    for _ in range(n):
        out.append((r.randrange(-2**31, 2**31), r.randrange(0, 8), r.randrange(-8, 1100), r.randrange(-8, 1100),
                    r.randrange(-8, 1100), r.randrange(0, 10**6)))
    return out


DRIVER = """      program sfcheck
      implicit none
      real*8 sf_uniform, u
      external sf_uniform
      integer*8 s, l, ix, iy, iz, n
      integer ios
      do
         read(*, *, iostat=ios) s, l, ix, iy, iz, n
         if (ios .ne. 0) exit
         u = sf_uniform(s, l, ix, iy, iz, n)
         write(*, '(ES26.17E3)') u
      enddo
      end
"""


def check(src):
    """Compile src/sf_uniform.F (Enzo's 64-bit options) with a driver and compare with uniform()."""
    src = os.path.abspath(src)
    with tempfile.TemporaryDirectory() as d:
        drv = os.path.join(d, "sfcheck.f")
        with open(drv, "w") as f:
            f.write(DRIVER)
        exe = os.path.join(d, "sfcheck")
        subprocess.run(["gfortran", "-O2", "-cpp", "-std=legacy", "-ffixed-line-length-132",
                        "-DCONFIG_PFLOAT_8", "-DCONFIG_BFLOAT_8", "-DLARGE_INTS", "-I" + src,
                        drv, os.path.join(src, "sf_uniform.F"), "-o", exe], check=True)
        cs = cases()
        text = "\n".join("%d %d %d %d %d %d" % c for c in cs) + "\n"
        got = subprocess.run([exe], input=text, stdout=subprocess.PIPE, universal_newlines=True,
                             check=True).stdout.split()
    if len(got) != len(cs):
        raise SystemExit("sfcheck printed %d values for %d cases" % (len(got), len(cs)))
    bad = [(c, float(g), uniform(*c)) for c, g in zip(cs, got) if float(g) != uniform(*c)]
    us = [uniform(*c) for c in cs]
    mean = sum(us) / len(us)
    print("sf_uniform: %d cases, %d differ from the Python reference; mean %.4f" % (len(cs), len(bad), mean))
    for b in bad[:5]:
        print("   ", b)
    if bad or not 0.48 < mean < 0.52:
        raise SystemExit("sf_uniform check FAILED")
    print("sf_uniform check OK")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        raise SystemExit(__doc__)
