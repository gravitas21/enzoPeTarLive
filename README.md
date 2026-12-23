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
- `Grid_SetNewParticleIndex.C` appends each new parent to `star_births_rank_NNNNNN.csv` (code
  units), and `enzo.C` rewrites `star_births_units.md` on every start or restart. The logs
  append across restarts, so each stage A round can read the parents born during it.
- For stage A: a parent's mass is stored per cell volume of the grid holding it, so stars
  written back must be converted with their own grid's cell width; and Enzo must not move the
  PeTar stars by itself in a way that matters between rounds (to check: how far Enzo's softened
  gravity moves them in one round).
