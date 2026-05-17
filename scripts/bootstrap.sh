#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# distmesh3d bootstrap
#
# One command to get a working environment from a fresh clone:
#   1. fetch git submodules (MPICH + mpi4py, recursively)
#   2. compile MPICH from source into ./.local/mpich   (idempotent / cacheable)
#   3. create a Python 3.14 uv virtual environment (.venv, with --seed)
#   4. build mpi4py from the submodule against the freshly built MPICH
#   5. install distmesh3d (editable) + dev tools
#
# Environment variables:
#   DISTMESH3D_SKIP_MPICH_BUILD=1   skip step 2 (e.g. CI cache hit)
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MPICH_PREFIX="$REPO_ROOT/.local/mpich"
MPICH_SRC="$REPO_ROOT/extern/mpich"
MPI4PY_SRC="$REPO_ROOT/extern/mpi4py"

# Parallel build width (portable across macOS / Linux).
if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
else
  JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

echo "==> [1/5] Fetching git submodules (recursive)"
git submodule update --init --recursive

# ---------------------------------------------------------------------------
echo "==> [2/5] Building MPICH from source"
if [[ "${DISTMESH3D_SKIP_MPICH_BUILD:-0}" == "1" && -x "$MPICH_PREFIX/bin/mpicc" ]]; then
  echo "    DISTMESH3D_SKIP_MPICH_BUILD=1 and mpicc present -> skipping build"
elif [[ -x "$MPICH_PREFIX/bin/mpicc" ]]; then
  echo "    $MPICH_PREFIX/bin/mpicc already exists -> skipping build"
else
  pushd "$MPICH_SRC" >/dev/null

  # A git checkout (unlike a release tarball) is not pre-bootstrapped, so
  # the autotools build files must be generated first.  On macOS GNU
  # libtoolize is installed as `glibtoolize`.
  if command -v glibtoolize >/dev/null 2>&1; then
    export LIBTOOLIZE=glibtoolize
  fi
  if [[ ! -x ./configure ]]; then
    echo "    running ./autogen.sh (this is the slow part)"
    ./autogen.sh
  fi

  # ch4:ofi is the portable default device; fall back if the platform
  # rejects it.
  if ! ./configure --prefix="$MPICH_PREFIX" --disable-fortran \
        --with-device=ch4:ofi; then
    echo "    ch4:ofi configure failed -> retrying with default device"
    ./configure --prefix="$MPICH_PREFIX" --disable-fortran
  fi
  make -j "$JOBS"
  make install
  popd >/dev/null
fi

export PATH="$MPICH_PREFIX/bin:$PATH"
echo "    using mpicc: $(command -v mpicc)"
mpichversion | head -1 || true

# ---------------------------------------------------------------------------
echo "==> [3/5] Creating Python 3.14 virtual environment (uv, --seed)"
if [[ ! -d "$REPO_ROOT/.venv" ]]; then
  uv venv --python 3.14 --seed "$REPO_ROOT/.venv"
fi
# shellcheck disable=SC1091
source "$REPO_ROOT/.venv/bin/activate"
python --version

# ---------------------------------------------------------------------------
echo "==> [4/5] Building mpi4py from submodule against built MPICH"
export MPICC="$MPICH_PREFIX/bin/mpicc"
# mpi4py's setup.py needs setuptools at build time; with --no-build-isolation
# the build uses this venv, and `uv venv --seed` only seeds pip.  A *git*
# checkout (unlike a release sdist) also needs Cython to generate the C
# sources, plus a recent pip for the build.
uv pip install --upgrade pip setuptools wheel "cython>=3.0.1"
uv pip install --no-build-isolation --reinstall "$MPI4PY_SRC"
python -c "from mpi4py import MPI; print('mpi4py ->', MPI.Get_library_version().splitlines()[0])"

# ---------------------------------------------------------------------------
echo "==> [5/5] Installing distmesh3d (editable) + dev tools"
uv pip install -e ".[dev]"

echo
echo "Bootstrap complete.  Activate with:  source .venv/bin/activate"
echo "Then:   export PATH=\"$MPICH_PREFIX/bin:\$PATH\""
echo "Demo:   mpiexec -n 8 python examples/demo_cartesian.py"
