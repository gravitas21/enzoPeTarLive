# enzoPeTarLive

Two-way coupling of Enzo (magnetised gas, self-gravity, adaptive refinement, mode-15 star
formation) with PeTar (direct N-body for the individual stars). This is the main thread of the
project; the one-way replays in `enzoPeTar` (Stage 1: stars in frozen Enzo gas, Stage 2: to
24 Myr with stellar evolution) are the reference every coupled run is compared with.

A second route, Torch (FLASH + AMUSE + PeTar), follows later.

## Plan

| stage | what | Enzo source changes | gives |
|---|---|---|---|
| A. file loop | Enzo and PeTar take turns through restarts: Enzo runs dt and writes a restart; PeTar moves the stars in that gas (the `enzopetar.gas_grid` method); the stars go back into the restart as Enzo particles, replacing their parents (no mass counted twice); new mode-15 parents become stars through the `enzopetar` sampler. Starts at the output just before the first births; dt = 2^-6 Myr is about 70-80 rounds to 4.2 Myr, and it can run on past Enzo's end. | none | gravity both ways and star formation, no feedback: does the gas respond to the N-body stars, and does that move later star formation? |
| B. stepped Enzo | Enzo's main loop as callable steps: advance to t, hand over new parents and the gas-only gravity at the stars, take the stars back | C++ / MPI | stage A without restart overhead; only if A shows the coupling matters or is too slow |
| C. feedback | supernovae, winds and radiation from the individual PeTar/SeBa massive stars into the Enzo gas (Enzo's own feedback is for population particles) | yes | the full coupling |

## Code

- `enzolive/restart.py`: read every particle of an Enzo output in physical units
  (`Output(...).read_particles()`), and write a copy of an output with its particles replaced
  (`write_output(src, dst_dir, particles)`): each particle goes into the finest grid containing
  it, with its mass converted to that grid's cells; hierarchy, parameter-file count and paths are
  rewritten; the source output is never changed (unchanged files are hard links, changed ones copies).
  Tests: `python -m pytest -q tests/` (one uses `data/mode15/DD0036` and `DD0037` if present).
- `scripts/build_enzo.slurm`: rebuilds the origins2 Enzo on Rivanna (fbc6550, the origins2
  options, Grackle 3.3.0 built from source, gcc 14.2 / OpenMPI 5.0.7 / HDF5 1.14.6) into
  `bin/enzo.exe`, and lists any option that differs from origins2's `Enzo_Build`.

- `enzolive/loop.py` (`python -m enzolive.loop CONFIG OUT`, `scripts/loop.slurm`): the stage A
  round driver; `births.py` (new parents from the birth logs, renumbered; cumulative sampling with
  the replays' sampler, checked to leave earlier stars unchanged; pool reservoirs kept in Enzo so
  mass is conserved), `gasbox.py` (gas-only gravity from Enzo's leaf cells on a box aligned with
  Enzo's cells, no yt), `stars.py` (PeTar through `enzopetar.driver.Replay`, or a ballistic
  stand-in for tests). Tests run the loop end to end with a stand-in Enzo (`tests/fake_enzo.py`);
  `tests/test_stars.py` (PeTar) runs only where AMUSE is installed. Config: `configs/loop_mode15.json`.
- `patches/enzo-sf-seed.patch`, `enzolive/sfseed.py`: seeded mode 15 draws (step 2b).
- `enzolive/check.py` and `scripts/restart_check.slurm`: the step 2 restart checks (prepare the
  plain / rewritten / star restarts of DD0036; compare gas and particle statistics and test two
  outputs for bit-identity).

## Stage A steps

1. Build (`scripts/build_enzo.slurm`). Gate: `BUILD OK`, only machine lines differ from origins2.
   **Done 2026-12-23**: `~/coupling/enzoPeTarLive/bin/enzo.exe`, fbc6550, every option as origins2.
2. Restart checks, 12 ranks like origins2, DD0036 -> DD0037's time (0.087 Myr):
   a. plain restart of DD0036; compare with the original DD0037 (density PDF, mass above the
      star-formation threshold, velocity and B statistics, number/time/place of the first parents);
   b. the same from `write_output(DD0036, ...)` with no change: must equal (a) exactly, which proves
      Enzo accepts rewritten outputs;
   c. the same from DD0036 with a test star written in: Enzo must keep it, move it and pull gas to it.
   **Done 2026-12-24** (job 24932542, ~8.5 h each, 166 cycles, 5159 -> 5324):
   - (a) gas as origins2 to 1e-4..1e-3 (total mass, sigma3d, B), but no parent formed where origins2
     formed 2: its extra dense gas (924 vs 904 Msun above 1e-19) is exactly their 20 Msun. Mode 15
     forms stars at random (below).
   - (b) the restart files equal (a)'s except the boundary file's folder name; the time steps agree
     to every printed digit, and the run differs from (a) only at round-off (1e-15 in Time from
     cycle 5164, ~1e-6 in the gas at the end): Enzo with MPI is not bit-reproducible run to run.
     So the writer is exact, and "same restart files" is the test, not "same run".
   - (c) the 100 Msun test star kept, moved (~1.2 km/s); 2 parents formed by chance, which hides any
     extra gas it pulled in (833 Msun within 1 pc against 832 in origins2).
   - Cost: 0.087 Myr took 8.5 h on 12 ranks at dt ~ 450 yr, so a 0.0156 Myr round is ~1.5 h and
     3.13 -> 4.2 Myr is >~ 100 h of Enzo, more as dt falls (origins2 ended at ~115 yr).
   - Loop trial 1 (2026-12-24, 3 rounds): round 0 fine (Enzo 6629 s for 0.0156 Myr, gas grid 188 s,
     no parents yet); round 1 wrote its output over round 0's. Enzo names the final output at
     StopTime `DataDumpNumber` without incrementing it (`EvolveHierarchy.C:759`; regular dumps do,
     `CheckForOutput.C`), so a restart of that output writes the same DDnnnn again, and the files
     RW0001 hard-linked from it were overwritten under its hierarchy. Fixed (c.f. commit after
     c731a95): each round sets DataDumpNumber past every DDnnnn in the run folder and checks Enzo
     wrote exactly that one; the test stand-in now numbers outputs like Enzo.
2b. Seeded star formation (**decided 2026-12-24**, only in enzoPeTarLive's build, never origins2):
   `patches/enzo-sf-seed.patch` adds `StarMakerRandomSeed` (default 0 = the clock, as origins2).
   With a seed s != 0, mode 15's draw for a cell is `sf_uniform(s, level, global cell index,
   step)`, step = CycleNumber * 2^32 + LevelCycleCount[level], a hash (`sf_uniform.F`; Python reference and checks in
   `enzolive/sfseed.py`). Star formation stays stochastic with the same rule and probabilities; only
   the numbers are reproducible: the same cell at the same step draws the same number in any run with
   the same seed, whatever the other cells, ranks or grid layout, and no two steps of a run made of
   restarts share draws. The top-grid CycleNumber continues across restarts (InitialCycleNumber);
   LevelCycleCount is saved in every output but read back only on a checkpoint restart
   (`Group_ReadAllData.C`), so after a plain `-r` restart it starts from 0 (DD0036 from the
   continuous origins2 run has 5159/13583/27535/33103; loop trial 2's DD0037 has 34/102/199/268,
   round 0 alone). Not restored instead: the hydro uses LevelCycleCount too.
   First version (2026-12-24) hashed the time's bits instead: two seed-1 runs then formed their
   parent in different cells at different times (0.058722 vs 0.058467), because Enzo's time drifts
   at round-off between runs (1e-15 within 5 cycles, 1e-10 by DD0037). Both found the same two
   candidate cells as seed 2, so the gas itself agreed; only the draws did not pair.
   **Checked 2026-12-26** (LevelCycleCount version, SEEDCHECK=1): both seed-1 runs formed the same
   single parent: same cell (0.51416, 0.61768, 0.43896), same mass to 15 digits, one draw won each;
   creation times 0.0584609 vs 0.0584602 (7e-7 code ~ 40 yr, under one finest step: Enzo's time
   drift, which no longer matters). Seed 2: one parent in the same cell later (0.05863) and one in a
   neighbouring cell (0.05911). So compare parents by cell and step, not by exact time.
   **Second fix 2026-12-26** (after loop trial 2): that version keyed on LevelCycleCount alone, which
   restarts from 0 each round, so every round of the loop drew the same numbers in a cell (a cell
   with unlucky draws would never form a star). Now keyed on (CycleNumber, LevelCycleCount): rebuild
   and rerun the seed check (single runs, so the same result is expected, with new numbers). So coupled and control runs with one seed differ only where the
   coupling changed the gas (or the time steps), and other seeds give independent realisations to
   measure the scatter from chance alone. Built as `bin/enzo_seed.exe`
   (`sbatch --export=ALL,VARIANT=seed scripts/build_enzo.slurm`, which first checks the Fortran
   against the Python reference); `bin/enzo.exe` stays unpatched. Check: `SEEDCHECK=1` restart
   checks, seed 1 twice (same parents) and seed 2 (different).
   The loop sets the seed with `sf_seed` (mode 15 config: 1) and stops if an output lacks it.
3. Control run: DD0036 to 4.2 Myr with `enzo_seed.exe`, the same seed, and Enzo stopping at the
   same round boundaries as the coupled run (draws depend on the steps, and Enzo shortens steps to
   hit StopTime), but Enzo's own parents left in Enzo. This, not origins2, is the reference; (2a)
   says how far the rebuild alone drifts from origins2. More seeds for the scatter.
   **Built 2026-12-26**: `"control": true` in the loop config (`configs/loop_mode15_control.json`):
   each round restarts from Enzo's own output (no rewrite, no gas box, no PeTar); parents.csv,
   events.csv (the stars they would give) and rounds.csv as in the coupled run.
   `sbatch scripts/loop.slurm configs/loop_mode15_control.json /scratch/$USER/enzoPeTarLive/control15`
4. The round driver (`enzolive/loop.py`), one round = dt:
   a. run Enzo from the last output to t + dt (StopTime edited in a copy of the parameter file);
   b. new parents from the birth logs (rows with creation_time in the round), removed from the output;
   c. parents -> stars with the `enzopetar` sampler (same pooling and IMF as the replays);
   d. PeTar moves all stars over the round in the gas of that output (`enzopetar.gas_grid`);
   e. `write_output` puts the stars back as Enzo particles; Enzo's own drift of them is discarded.
   Tests: mass and momentum kept across a round; a round with nothing born changes nothing but
   positions; dt vs dt/2 on a short stretch.
5. First coupled stretch: DD0036 -> DD0037 time, then to ~3.5 Myr, checking cost per round and
   that stars stay where PeTar puts them.
6. Coupled run to 4.2 Myr, compared with the control (and the Stage 1 replay): gas around the
   clusters, star-formation history and where later stars form, cluster structure and bound mass.
7. Then: mode 14; whether to continue past 4.2 Myr (Enzo's step had fallen to ~115 yr there); and
   whether the difference justifies stage B.

Open choices for step 4: dt (2^-6 Myr = 15.6 kyr to start); gas seen by PeTar fixed at the
round's start, or interpolated to its end; new parents placed where Enzo moved them by the
round's end, or rewound to their birth (the replays rewind).

## Needed before stage A

1. ~~The origins2 Enzo source~~: https://github.com/gravitas21/enzo-dev, branch
   `klu_cloud_new` at `fbc6550` (built on Rivanna in `~/mcsim-enzo/enzo-dev`, 16 Oct). A reading
   copy goes in `enzo/` here (`git clone --branch klu_cloud_new https://github.com/gravitas21/enzo-dev.git enzo`;
   ignored by git). Outputs carry no git stamp (only `VersionNumber = 2.6`), so the restart test
   below is what confirms it. Build settings on Rivanna (`Make.config.machine` / `override`):
   `CONFIG_MACHINE = virginia` (`Make.mach.virginia` is in the branch), `PARAMETER_MAX_BARYONS = 145`,
   `CONFIG_GRACKLE = yes`, `CONFIG_NAUNET = no`, `CONFIG_OPT = high`, `CONFIG_FFTW = no`.
2. The Enzo output just before the first births, copied here, to develop the restart particle
   reader/writer.
3. A rebuild of that Enzo on Rivanna that can restart from edited outputs.

## Separate from Stage 2

Own repository (`~/coupling/enzoPeTarLive` on Rivanna), environment, Enzo build and data
(`/scratch/$USER/enzoPeTarLive`). It may import `enzopetar` read-only; it never changes
`~/enzopetar_env.sh`, the `enzopetar` environment or the `~/coupling/enzoPeTar` checkout that
Stage 2 jobs reload on every resubmission.

## What the Enzo source says (fbc6550)

- Mode 15 (`BREG_STAR`) is `star_maker12.F`: magnetically supercritical, T < 3000 K, a
  density threshold. A new parent sits at its cell's centre, takes `starfraction` of the cell's
  mass at once, and gets exactly the cell's gas velocity (lines 262-276). Feedback is off in
  origins2 (`StarParticleFeedback = 0`), and nothing accretes onto a parent afterwards. Parents
  are ordinary star particles (`PARTICLE_TYPE_STAR`) that Enzo's own particle-mesh gravity moves.
- Mode 15 is stochastic: `star_maker12.F` defines `STOCHASTIC_STAR_FORMATION` itself (line 136) and
  each rank seeds Fortran's `random_number` from `system_clock` on its first call. A cell that
  passes the B, T and density tests but would make less than `StarMakerMinimumMass` (10 Msun) in
  one step makes a 10 Msun parent with probability (that mass)/10 Msun ("I have beaten the
  probability" in stdout). Every run and every restart draws differently, so which cells form
  parents is not reproducible.
- `Grid_SetNewParticleIndex.C` appends each new parent to `star_births_rank_NNNNNN.csv` (code
  units), and `enzo.C` rewrites `star_births_units.md` on every start or restart. The logs
  append across restarts, so each stage A round can read the parents born during it.
- For stage A: a parent's mass is stored per cell volume of the grid holding it, so stars
  written back must be converted with their own grid's cell width; and Enzo must not move the
  PeTar stars by itself in a way that matters between rounds (to check: how far Enzo's softened
  gravity moves them in one round).

## The origins2 build

- Each run folder has its own `enzo.exe` (`/scratch/nyd2jp/origins2/new_mode1{4,5}/enzo.exe`,
  identical, md5 `f999c66a8cd9a316b7c1ed5870f7e6a1`; the run README records SHA256
  `82a567ab...5658`). Stamped `klu_cloud_new` at `b63c8bf`, machine file `origins2`
  (in `~/mcsim-enzo/enzo-merge` and `~/mcsim-enzo/enzo-hpc`, both with uncommitted changes);
  the run README says it includes the birth logging, so it is b63c8bf plus the changes later
  committed as `fbc6550`. Stage A changes no Enzo code, so it runs this executable as is: no rebuild.
- Recorded compiler: GCC 12.3.0 + OpenMPI 4.1.5 (`/apps/ebinst`), `-O2 -march=native`;
  `TRANSFER`/photon on; 64-bit floats, integers and particle ids; 145 baryon fields.
- It cannot run on Rivanna: `standard` compute nodes also have glibc 2.28 (it needs 2.33/2.34,
  GLIBCXX_3.4.29, GFORTRAN_10), and no module can replace the system C library. Its libraries
  (GCC 12.3 + OpenMPI 4.1.5 + HDF5 1.14 `.so.310`, EasyBuild under `/apps/ebinst`) look like an
  EasyBuild foss-2023a stack on a RHEL 9-type machine named `origins2`, run with 12 ranks.
  `~/slurm.enzo` (gcc 11.4, OpenMPI 4.1.4, HDF5 1.12.2, 250 ranks) is from older runs.
- Consequence: either run Stage A on the origins2 machine, or rebuild fbc6550 on Rivanna
  (gcc/14.2.0, openmpi/5.0.7, hdf5/1.14.6, grackle 3.3.1-dev) and use a no-coupling control run
  from the same build as the reference, so that build differences cancel.
- The mode 15 run ended at code time 0.07736 (4.20 Myr), cycle 8824, with "Successful run",
  well before StopTime 0.096 and StopCycle 100000; the top-grid step had fallen to 2.1e-6
  (115 yr). Any Stage A continuation past 4.2 Myr inherits that cost.

## Particles in an Enzo restart (checked on DD0037, the first output with parents)

- Units: LengthUnits 3.95e20 cm (128 pc box), DensityUnits 3.8911e-24 g/cm^3, TimeUnits
  1.714e15 s (54.31 Myr); top grid 128^3, 3 refinement levels (finest cell 0.125 pc).
- Parameter file: `NumberOfParticles = N (do not modify)` holds the total;
  `NumberOfParticleAttributes = 3`; `ParticleTypeInFile = 1`.
- Hierarchy, per grid: `NumberOfParticles`, and a `ParticleFileName` line only for grids that
  hold particles (DD0036 has none at all). Particles sit in the finest grid containing them.
- HDF5 (`.cpuNNNN`, group `GridNNNNNNNN`): `particle_index` (int64), `particle_type` (int64,
  2 = star), `particle_position_{x,y,z}`, `particle_velocity_{x,y,z}`, `particle_mass`,
  `creation_time`, `dynamical_time`, `metallicity_fraction` (float64).
- `particle_mass` is a density: mass = value x DensityUnits x (LengthUnits x dx)^3. The two
  DD0037 parents (level 3, dx = 1/1024) are 10.003 Msun each, the `StarMakerMinimumMass`.
