#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# distmesh3d bootstrap
#
# One command to get a working environment from a fresh clone:
#   1. fetch the git submodule(s) needed for the chosen MPI mode
#   2. provide an MPI implementation (see "MPI selection" below)
#   3. create a Python 3.14 uv virtual environment (.venv, with --seed)
#   4. build mpi4py *from the submodule* against the chosen MPI
#   5. install distmesh3d (editable) + dev tools
#
# MPI selection -- environment variable DISTMESH3D_MPI:
#   auto       (default) use a pre-available system MPI if an `mpicc` is
#              found on PATH (or via $MPICC); otherwise build the bundled
#              MPICH submodule from source.
#   system     require a pre-available system MPI; fail if none is found.
#              (Set $MPICC to point at a specific compiler wrapper.)
#   submodule  always build the bundled MPICH submodule from source,
#              ignoring any system MPI.
#
# mpi4py is ALWAYS built from the extern/mpi4py submodule, regardless of
# which MPI is selected, so the Python bindings are always source-built.
#
# Other environment variables:
#   MPICC                          explicit C MPI compiler wrapper to use
#                                  (honoured in `auto`/`system` modes).
#   DISTMESH3D_SKIP_MPICH_BUILD=1  skip the submodule MPICH compile when a
#                                  prior build is present (e.g. CI cache hit).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MPICH_PREFIX="$REPO_ROOT/.local/mpich"
MPICH_SRC="$REPO_ROOT/extern/mpich"
MPI4PY_SRC="$REPO_ROOT/extern/mpi4py"

MPI_MODE="${DISTMESH3D_MPI:-auto}"

# Parallel build width (portable across macOS / Linux).
if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
else
  JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

# ---------------------------------------------------------------------------
# Decide which MPI to use.
# ---------------------------------------------------------------------------
SYS_MPICC="${MPICC:-$(command -v mpicc 2>/dev/null || true)}"

case "$MPI_MODE" in
  auto)
    if [[ -n "$SYS_MPICC" ]]; then
      USE_SUBMODULE=0
    else
      USE_SUBMODULE=1
    fi
    ;;
  system)
    if [[ -z "$SYS_MPICC" ]]; then
      echo "ERROR: DISTMESH3D_MPI=system but no system MPI found." >&2
      echo "       Put an 'mpicc' on PATH or set \$MPICC, or use" >&2
      echo "       DISTMESH3D_MPI=auto / submodule." >&2
      exit 1
    fi
    USE_SUBMODULE=0
    ;;
  submodule)
    USE_SUBMODULE=1
    ;;
  *)
    echo "ERROR: invalid DISTMESH3D_MPI='$MPI_MODE'" >&2
    echo "       expected one of: auto | system | submodule" >&2
    exit 1
    ;;
esac

if [[ "$USE_SUBMODULE" == "1" ]]; then
  echo "==> MPI mode: '$MPI_MODE' -> building bundled MPICH submodule"
else
  echo "==> MPI mode: '$MPI_MODE' -> using pre-available MPI: $SYS_MPICC"
fi

# ---------------------------------------------------------------------------
echo "==> [1/5] Fetching git submodule(s)"
# mpi4py is always needed (Python bindings are always source-built).
git submodule update --init "$MPI4PY_SRC"
if [[ "$USE_SUBMODULE" == "1" ]]; then
  # MPICH has nested submodules (hwloc, libfabric, ucx, ...): recurse.
  git submodule update --init --recursive "$MPICH_SRC"
fi

# ---------------------------------------------------------------------------
if [[ "$USE_SUBMODULE" == "1" ]]; then
  echo "==> [2/5] Building MPICH from source (submodule)"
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
  CHOSEN_MPICC="$MPICH_PREFIX/bin/mpicc"
  MPI_BINDIR="$MPICH_PREFIX/bin"
else
  echo "==> [2/5] Using pre-available MPI (no compile)"
  CHOSEN_MPICC="$SYS_MPICC"
  MPI_BINDIR="$(cd "$(dirname "$CHOSEN_MPICC")" && pwd)"
fi

echo "    mpicc: $CHOSEN_MPICC"
"$CHOSEN_MPICC" -show >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
echo "==> [3/5] Creating Python 3.14 virtual environment (uv, --seed)"
if [[ ! -d "$REPO_ROOT/.venv" ]]; then
  uv venv --python 3.14 --seed "$REPO_ROOT/.venv"
fi
# shellcheck disable=SC1091
source "$REPO_ROOT/.venv/bin/activate"
python --version

# ---------------------------------------------------------------------------
echo "==> [4/5] Building mpi4py from submodule against the chosen MPI"
export MPICC="$CHOSEN_MPICC"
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
echo "Bootstrap complete (MPI mode: '$MPI_MODE')."
echo "Activate with:  source .venv/bin/activate"
if [[ "$USE_SUBMODULE" == "1" ]]; then
  echo "Then:           export PATH=\"$MPI_BINDIR:\$PATH\"   # bundled MPICH"
else
  echo "(System MPI '$MPI_BINDIR' is already on your PATH.)"
fi
echo "Demo:           mpiexec -n 8 python examples/demo_cartesian.py"
