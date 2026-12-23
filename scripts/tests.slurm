#!/bin/bash
#SBATCH -J live_tests
#SBATCH -A tan_jc
#SBATCH -p standard
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o tests.%j.log
# The enzoPeTarLive tests on a compute node, PeTar ones included. Submit from the enzopetar
# environment:   cd ~/coupling/enzoPeTarLive && sbatch scripts/tests.slurm
set -uo pipefail
LIVE=${LIVE:-$HOME/coupling/enzoPeTarLive}
cd "$LIVE"
export PYTHONPATH="$LIVE:$HOME/coupling/enzoPeTar${PYTHONPATH:+:$PYTHONPATH}"
echo "tests on $(hostname), $(date), git $(git rev-parse --short HEAD), $(command -v python3)"
python3 -c "import h5py, numpy, scipy, amuse; print('h5py', h5py.__version__, 'amuse', amuse.__version__)" \
  || { echo "missing packages: submit from the enzopetar environment"; exit 1; }
echo "== without PeTar"
timeout 600 python3 -m pytest -q tests/ -k "not test_stars" 2>&1 | tail -15
echo "== PeTar (each test printed as it runs; 10 min limit)"
timeout 600 python3 -m pytest -v -s tests/test_stars.py 2>&1 | tail -40
echo "pytest exit ${PIPESTATUS[0]} (124 = timed out), $(date)"
