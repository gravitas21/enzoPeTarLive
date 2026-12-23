#!/bin/bash
#SBATCH -J loop15
#SBATCH -A tan_jc
#SBATCH -p standard
#SBATCH -N 1
#SBATCH --ntasks=12
#SBATCH --mem=96G
#SBATCH -t 3-00:00:00
#SBATCH -o loop.%j.log
# Stage A loop: Enzo (12 ranks, via srun each round) and PeTar take turns (enzolive/loop.py).
# Submit from the enzopetar environment (AMUSE + PeTar):
#
#   cd ~/coupling/enzoPeTarLive && sbatch scripts/loop.slurm CONFIG OUT [--rounds N]
#
# Stops cleanly after a complete round past 68 h and resubmits itself; resumes from OUT/state.json.
set -euo pipefail
LIVE=${LIVE:-$HOME/coupling/enzoPeTarLive}
CONFIG=$1; OUT=$2; shift 2
export PYTHONPATH="$LIVE:$HOME/coupling/enzoPeTar${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_NTASKS:-12}     # PeTar's threads; Enzo runs with 1 per rank
cd "$LIVE"
echo "loop $CONFIG -> $OUT on $(hostname), $(date), git $(git rev-parse --short HEAD)"
set +e
python3 -m enzolive.loop "$CONFIG" "$OUT" --max-wall-hours 68 "$@"
STATUS=$?
set -e
echo "exit $STATUS, $(date)"
if [[ $STATUS -eq 3 ]]; then
  sbatch "$LIVE/scripts/loop.slurm" "$CONFIG" "$OUT" "$@"
fi
exit $STATUS
