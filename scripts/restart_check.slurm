#!/bin/bash
#SBATCH -J restart_check
#SBATCH -A tan_jc
#SBATCH -p standard
#SBATCH -N 1
#SBATCH --ntasks=12
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --array=0-2
#SBATCH -o restart_check.%A_%a.log
# Stage A step 2: restart mode 15 DD0036 with the rebuilt Enzo and run to DD0037's time, as
#   0 plain      the output as it is
#   1 rewritten  passed through enzolive.restart.write_output unchanged (must equal plain)
#   2 star       with one 100 Msun test star at DD0037's first birth site
# 12 ranks, as origins2. Submit from the enzopetar environment (preparing needs h5py):
#
#   cd ~/coupling/enzoPeTarLive && sbatch scripts/restart_check.slurm
#
# Reads /scratch/$USER/origins2/new_mode15 (never writes there); everything else goes in
# /scratch/$USER/enzoPeTarLive/restart_check/{plain,rewritten,star}.
set -euo pipefail
LIVE=${LIVE:-$HOME/coupling/enzoPeTarLive}
RUN=${RUN:-/scratch/$USER/origins2/new_mode15}
OUT=${OUT:-/scratch/$USER/enzoPeTarLive/restart_check}
DD=${DD:-36}
VARIANTS=(plain rewritten star)
V=${VARIANTS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "variant $V on $(hostname), $(date)"

if [[ -e $OUT/$V ]]; then
  echo "$OUT/$V exists: remove it to run this variant again"; exit 1
fi
python3 -c "import h5py, numpy" || { echo "no h5py: submit from the enzopetar environment"; exit 1; }
mkdir -p "$OUT"
RESTART=$(cd "$LIVE" && PYTHONPATH="$LIVE" python3 -m enzolive.check prepare "$RUN" "$DD" "$OUT" "$V" | tail -1)
echo "restart from $RESTART"

# the Enzo run itself, in the environment it was built with
if [[ -n ${VIRTUAL_ENV:-} ]]; then PATH=$(tr ':' '\n' <<<"$PATH" | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd:); fi
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME CONDA_PREFIX
module purge
module load gcc/14.2.0 openmpi/5.0.7 hdf5/1.14.6
# PMIx's shared-memory store fails to open its file on Rivanna (PMIX_ERR_FILE_OPEN_FAILURE, gds_shmem2)
export PMIX_MCA_gds=hash
cd "$OUT/$V"
sha256sum "$LIVE/bin/enzo.exe" > enzo.exe.sha256
START=$(date +%s)
set +e
srun --mpi=pmix -n 12 "$LIVE/bin/enzo.exe" -r "$RESTART" > output.txt 2> errors.txt
STATUS=$?
set -e
echo "enzo exit $STATUS after $(( ($(date +%s) - START) / 60 )) min"
tail -3 errors.txt || true
ls -d DD* RW* 2>/dev/null
exit $STATUS
