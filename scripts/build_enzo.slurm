#!/bin/bash
#SBATCH -J build_enzo
#SBATCH -A tan_jc
#SBATCH -p standard
#SBATCH -N 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o build_enzo.%j.log
# Build the origins2 Enzo (klu_cloud_new at fbc6550: b63c8bf + the birth logging) on Rivanna, for
# stage A. The executable that made origins2 cannot run here (it needs glibc 2.34), so this is a
# rebuild with the same source and options; a no-coupling control run from the same build is the
# reference for the coupled runs.
#
#   cd ~/coupling/enzoPeTarLive && sbatch scripts/build_enzo.slurm                    # bin/enzo.exe
#   cd ~/coupling/enzoPeTarLive && sbatch --export=ALL,VARIANT=seed scripts/build_enzo.slurm  # bin/enzo_seed.exe
#
# VARIANT=seed builds the same source plus patches/enzo-sf-seed.patch (mode 15's random draws from
# StarMakerRandomSeed instead of the clock; 0 keeps the clock) in its own tree, build/enzo-dev-seed.
# Everything goes under ~/coupling/enzoPeTarLive/{build,opt,bin} (git-ignored); nothing else is touched.
set -euo pipefail
LIVE=${LIVE:-$HOME/coupling/enzoPeTarLive}
ENZO_COMMIT=fbc65507a910dc9f401a59797a674b553d632804
GRACKLE_TAG=grackle-3.3.0
ORIGINS2_BUILD=/scratch/$USER/origins2/new_mode15/Enzo_Build
JOBS=${SLURM_CPUS_PER_TASK:-8}
VARIANT=${VARIANT:-plain}
case $VARIANT in
  plain) TREE=build/enzo-dev;      EXE=enzo.exe;      BUILDINFO=Enzo_Build ;;
  seed)  TREE=build/enzo-dev-seed; EXE=enzo_seed.exe; BUILDINFO=Enzo_Build_seed ;;
  *) echo "VARIANT must be plain or seed"; exit 1 ;;
esac
echo "variant $VARIANT -> bin/$EXE"
cd "$LIVE"; mkdir -p build opt

# drop any Python environment inherited from the submitting shell (sbatch passes it on): the
# build scripts call python3, and a venv's python breaks once its modules are purged
if [[ -n ${VIRTUAL_ENV:-} ]]; then PATH=$(tr ':' '\n' <<<"$PATH" | grep -vxF "$VIRTUAL_ENV/bin" | paste -sd:); fi
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME CONDA_PREFIX
module purge
module load gcc/14.2.0 openmpi/5.0.7 hdf5/1.14.6
module list 2>&1
echo "python3: $(command -v python3) $(python3 --version 2>&1)"
python3 -c "print(1)" >/dev/null || { echo "python3 does not run"; exit 1; }
H5=$(dirname "$(dirname "$(command -v h5pcc || command -v h5cc)")")
echo "HDF5 at $H5"; ls "$H5"/lib/libhdf5.so* | head -2
# FFTW: myProblem/TurbulenceGenerator.C needs it at link time; origins2 used the system library
FFTW=$( [[ -e /usr/lib64/libfftw3.so ]] && echo "-lfftw3" || echo "/usr/lib64/libfftw3.so.3" )
ls -la /usr/lib64/libfftw3.so* /usr/include/fftw3.h | head -3
CWARN="-Wno-error=implicit-function-declaration -Wno-error=incompatible-pointer-types -Wno-error=int-conversion"

# --- Grackle 3.3.0, the version origins2 linked ----------------------------------------------
GR=$LIVE/opt/grackle-3.3.0
if [[ ! -f $GR/lib/libgrackle.so ]]; then
  rm -rf build/grackle
  git clone -q --depth 1 --branch $GRACKLE_TAG https://github.com/grackle-project/grackle.git build/grackle
  cd build/grackle && ./configure && cd src/clib
  command -v libtool >/dev/null || { echo "libtool not found: try 'module load libtool'"; exit 1; }
  # the linux-gnu machine file points at Ubuntu's HDF5; Rivanna's hdf5/1.14.6 is the MPI build,
  # so compile with mpicc to find mpi.h
  GRMAKE=(MACH_INSTALL_PREFIX="$GR" MACH_CC_NOMPI=mpicc MACH_LD_NOMPI=mpicc MACH_FC_NOMPI=gfortran
          MACH_F90_NOMPI=gfortran MACH_CFLAGS="$CWARN"
          LOCAL_INCLUDES_HDF5="-I$H5/include" LOCAL_LIBS_HDF5="-L$H5/lib -lhdf5 -lz")
  make machine-linux-gnu
  make opt-high
  make -j"$JOBS" "${GRMAKE[@]}"
  mkdir -p "$GR"   # grackle's install makes include/ and lib/ but not their parent
  make install "${GRMAKE[@]}"
  cd "$LIVE"
fi
ls -la "$GR"/lib/libgrackle*

# --- Enzo ---------------------------------------------------------------------------------------
if [[ ! -d $TREE ]]; then
  git clone -q --branch klu_cloud_new https://github.com/gravitas21/enzo-dev.git $TREE
fi
cd $TREE
git fetch -q origin klu_cloud_new
if [[ $VARIANT == seed ]]; then
  # this tree is only ever built patched: reset it to the commit, then apply the patch
  git checkout -q -f $ENZO_COMMIT
  rm -f src/enzo/sf_uniform.F
  git apply --index "$LIVE/patches/enzo-sf-seed.patch"
  git diff --cached --stat
  python3 -c "import sys; sys.path.insert(0, '$LIVE'); from enzolive import sfseed; sfseed.check('src/enzo')"
else
  git checkout -q $ENZO_COMMIT
  [[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "source tree is not clean"; git status -s; exit 1; }
fi
./configure
cd src/enzo
sed -e "s#^MACH_TEXT .*#MACH_TEXT  = Rivanna, enzoPeTarLive rebuild of origins2#" \
    -e "s#^MACH_FILE .*#MACH_FILE  = Make.mach.rivanna-live#" \
    -e "s#^LOCAL_HDF5_INSTALL .*#LOCAL_HDF5_INSTALL        = $H5#" \
    -e "s#^LOCAL_GRACKLE_INSTALL .*#LOCAL_GRACKLE_INSTALL     = $GR#" \
    -e "s#^MACH_CFLAGS .*#MACH_CFLAGS   = -mcmodel=medium $CWARN#" \
    -e "s#^MACH_CXXFLAGS.*#MACH_CXXFLAGS = -mcmodel=medium#" \
    -e "s#^MACH_FFLAGS .*#MACH_FFLAGS   = -std=legacy -fno-second-underscore -ffixed-line-length-132 -fallow-argument-mismatch -mcmodel=medium#" \
    -e "s#^MACH_F90FLAGS .*#MACH_F90FLAGS = -std=legacy -fno-second-underscore -fallow-argument-mismatch -mcmodel=medium#" \
    -e "s#^MACH_LDFLAGS .*#MACH_LDFLAGS  = -mcmodel=medium -Wl,-rpath,$GR/lib -Wl,-rpath,$H5/lib -lm#" \
    -e "s#^LOCAL_LIBS_MACH .*#LOCAL_LIBS_MACH   = $FFTW -lgfortran#" \
    Make.mach.virginia > Make.mach.rivanna-live
make machine-rivanna-live
# the origins2 options (from its Enzo_Build / DDxxxx.configure)
make max-subgrids-100000 max-baryons-145 max-tasks-per-node-8 memory-pool-100000 \
     precision-64 particles-64 integers-64 particle-id-64 inits-64 io-32 use-mpi-yes \
     taskmap-no packed-amr-yes packed-mem-no lcaperf-no papi-no python-no new-problem-types-no \
     cuda-no ooc-boundary-no acceleration-boundary-yes opt-high testing-no photon-yes hypre-no \
     grackle-yes
make clean >/dev/null
make -j"$JOBS" 2>&1 | tail -20
ls -la enzo.exe
mkdir -p "$LIVE/bin" && cp enzo.exe "$LIVE/bin/$EXE"

# --- record and compare with origins2 ------------------------------------------------------------
{ make show-version; make show-config; make show-flags; } > "$LIVE/bin/$BUILDINFO" 2>&1
sha256sum "$LIVE/bin/$EXE" | tee "$LIVE/bin/$EXE.sha256"
if [[ $VARIANT == seed ]]; then
  git -C "$LIVE/$TREE" diff --cached > "$LIVE/bin/enzo_seed.patch"
  grep -qa "StarMakerRandomSeed" "$LIVE/bin/$EXE" || { echo "StarMakerRandomSeed not in $EXE"; exit 1; }
  echo "StarMakerRandomSeed is in $EXE"
fi
echo "== options that differ from origins2 (only MACHINE lines expected)"
opts() { grep -E "^\s+(CONFIG|PARAMETER|MACHINE)" "$1" | sed 's/ *$//'; }
diff <(opts "$ORIGINS2_BUILD") <(opts "$LIVE/bin/$BUILDINFO") || true
echo "== libraries"
ldd "$LIVE/bin/$EXE" | grep -E "hdf5|grackle|mpi|fftw|not found" || true
echo "BUILD OK"
