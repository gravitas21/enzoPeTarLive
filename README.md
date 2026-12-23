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

1. The origins2 Enzo source (modes 14/15 and the `star_births_rank_*.csv` logging); it is not
   in the local `enzo-dev` copies (`klu_cloud` branch and `main`).
2. The Enzo output just before the first births, copied here, to develop the restart particle
   reader/writer.
3. A rebuild of that Enzo on Rivanna that can restart from edited outputs.

## Separate from Stage 2

Own repository (`~/coupling/enzoPeTarLive` on Rivanna), environment, Enzo build and data
(`/scratch/$USER/enzoPeTarLive`). It may import `enzopetar` read-only; it never changes
`~/enzopetar_env.sh`, the `enzopetar` environment or the `~/coupling/enzoPeTar` checkout that
Stage 2 jobs reload on every resubmission.
