# distmesh3d

**MPI Cartesian-communicator distributed 3D arrays with ghost halos.**

`distmesh3d` is a small, heavily-commented, object-oriented teaching/reference
library that shows how to use an **MPI Cartesian communicator** to spread a 3D
NumPy array across many processes. Each rank owns a contiguous sub-block of
the global array padded by a configurable **ghost (halo) region**, and the
library provides:

- **Block decomposition** of a global `(NX, NY, NZ)` array over an
  automatically-balanced Cartesian process grid.
- **Global ↔ local index translation**, and `fetch(gi, gj, gk)` to read *any*
  element of the global array by its global index. If the element lives on
  another rank it is pulled with **one-sided RMA** (`MPI_Win` / `MPI_Get`),
  with an optional warning so hidden communication is never silent.
- **`update_ghosts()`** — halo synchronisation with the six face neighbours
  over the Cartesian communicator.
- **Per-direction physical boundaries**: `PERIODIC` or `ZERO_GRADIENT` for
  each axis, **defaulting to periodic**. Periodic axes are wrapped by the
  communicator itself; zero-gradient axes get edge-replicated ghosts.

By default the build uses **whatever MPI the system already provides**
(MPICH, Open MPI, MVAPICH, Intel MPI, …); a bundled MPICH submodule is
compiled from source only as a fallback or on explicit request.
**mpi4py is always built from its submodule** against the selected MPI, so
the bindings stay reproducible and ABI-matched. See
[Choosing the MPI implementation](#choosing-the-mpi-implementation).

## Layout

```
src/distmesh3d/
  decomposition.py   pure block-partition math (no MPI; unit-tested serially)
  boundary.py        BoundaryCondition / BoundarySpec (default: periodic)
  topology.py        CartesianTopology — wraps MPI_Cart_create/shift
  distarray.py       DistributedArray3D — halo exchange + RMA fetch
examples/demo_cartesian.py   end-to-end demo (run under mpiexec)
tests/                       serial + MPI test suites
extern/mpich, extern/mpi4py  git submodules, compiled from source
scripts/bootstrap.sh         one-shot environment setup
```

## Setup

**Prerequisites**

- `git`, `uv`, a C toolchain, Python 3.14 (fetched by `uv` if absent).
- Only when MPICH is built from source: autotools
  (`autoconf`/`automake`/`libtool`; on macOS GNU libtoolize is
  `glibtoolize`, which the bootstrap detects).

**Quick start** (uses whatever MPI your system already provides):

```bash
git clone --recurse-submodules <repo-url> distmesh3d
cd distmesh3d
bash scripts/bootstrap.sh        # auto-detects the system MPI
```

`bootstrap.sh` then: fetches the needed submodule(s), selects an MPI
(see below), creates a Python **3.14** `uv` venv
(`uv venv --python 3.14 --seed`), builds **mpi4py from the
`extern/mpi4py` submodule** against the selected MPI, and installs
`distmesh3d` with its dev tools. It is idempotent (re-running skips an
already-built MPICH; CI caches `./.local/mpich`).

### Choosing the MPI implementation

**By default the build uses whatever MPI the system already provides** —
MPICH, **Open MPI**, **MVAPICH**, **Intel MPI**, Cray MPICH, etc. Any of
these is detected through its `mpicc` wrapper (on `PATH` or via `$MPICC`);
the bundled MPICH submodule is compiled **only as a fallback** when no
system MPI exists, or when you explicitly ask for the local from-source
build. The vendor that was found is printed during bootstrap.

**mpi4py is always built from the `extern/mpi4py` submodule** against the
selected MPI, so the bindings are ABI-matched and pip never pulls a wheel
linked to a different MPI.

Selection is controlled by the `DISTMESH3D_MPI` environment variable:

| `DISTMESH3D_MPI` | Behaviour |
|---|---|
| `auto` *(default)* | Use the **system MPI of any vendor** if an `mpicc` is on `PATH` (or `$MPICC`). **Only if none is found** is the bundled MPICH submodule built from source. |
| `system` | **Require** a system MPI (any vendor); fail with a clear error if none is found. Set `$MPICC` to pick a specific wrapper. |
| `submodule` *(alias: `local`)* | Ignore any system MPI and **always build the bundled MPICH** (`extern/mpich`, pinned `v4.3.2`) from source — the reproducible, self-contained build. |

```bash
# Default: use the installed MPI (MPICH/Open MPI/MVAPICH/Intel/...),
# fall back to building the submodule only if there is none:
bash scripts/bootstrap.sh

# Require a system MPI, choosing a specific wrapper (e.g. Open MPI):
DISTMESH3D_MPI=system MPICC=/usr/bin/mpicc bash scripts/bootstrap.sh

# Force the reproducible from-source MPICH build (ignore system MPI):
DISTMESH3D_MPI=submodule bash scripts/bootstrap.sh   # or DISTMESH3D_MPI=local
```

Extra knobs:

- `MPICC` — explicit MPI C-compiler wrapper for `auto`/`system` modes
  (works with any vendor's wrapper, e.g. Open MPI's `mpicc`,
  Intel's `mpiicc`/`mpicc`).
- `DISTMESH3D_SKIP_MPICH_BUILD=1` — skip the submodule MPICH compile when
  a prior `./.local/mpich` build is present (used by the CI cache).

> ⚠️ The bundled-MPICH path (fallback, or `submodule`/`local`) runs
> autotools on a git checkout and pulls MPICH's nested submodules; the
> **first** build takes ~15–30 minutes (cached afterwards). Using an
> already-installed system MPI skips this entirely.

CI (`.github/workflows/ci.yml`) on every push/PR uses a **pre-built MPICH
binary** (apt) for fast feedback (`DISTMESH3D_MPI=system`); the
reproducible **from-source MPICH submodule build**
(`DISTMESH3D_MPI=submodule`, cached) runs **only when a GitHub release is
published**. mpi4py is built from its submodule in both cases.

**After bootstrap**, in each new shell:

```bash
source .venv/bin/activate
# Only needed if the bundled MPICH was built (submodule mode);
# a system MPI is already on PATH:
export PATH="$PWD/.local/mpich/bin:$PATH"
```

## Usage

```python
from mpi4py import MPI
from distmesh3d import DistributedArray3D, BoundarySpec, BoundaryCondition

# Periodic x & z, zero-gradient y; 2-cell halo; default dtype float64.
bc = BoundarySpec(y=BoundaryCondition.ZERO_GRADIENT)

with DistributedArray3D((64, 64, 64), ghost=2, boundary=bc) as arr:
    # Fill this rank's interior using its global offsets.
    arr.local[...] = 0.0

    arr.update_ghosts()          # exchange halos + apply physical BCs

    # Read any global element; pulled via MPI_Get if remote (warns).
    value = arr.fetch(63, 63, 63)
    owner = arr.owner_rank(63, 63, 63)
```

Run the demo (verifies a distributed 7-point Laplacian against a serial
reference and shows a remote fetch warning):

```bash
mpiexec -n 8 python examples/demo_cartesian.py
```

## Testing & linting

```bash
make test-serial   # pure-math unit tests (no MPI)
make test-mpi      # mpiexec -n 8 python -m pytest tests/test_mpi.py
make demo          # the end-to-end demo
make lint          # pre-commit (black + hygiene hooks)
```

CI (`.github/workflows/ci.yml`) has three jobs: a fast **lint** job
(`pre-commit` / `black`, always); a **test** job on every push/PR that
uses a pre-built apt MPICH binary (mpi4py from submodule) and runs the
serial + MPI suites and the demo; and a **release-build** job that, only
when a GitHub release is published, compiles the MPICH submodule from
source (cached) and reruns the full suite against it.

## Design notes

- **Cartesian topology** (`topology.py`): `MPI.Compute_dims` balances the
  process grid; `Create_cart` is given the per-axis periodicity from the
  `BoundarySpec`, so periodic wrap-around is handled by MPI itself and the
  same `Sendrecv` halo exchange works for periodic and interior faces alike.
- **Halo exchange** (`update_ghosts`): per axis, interior face slabs are
  copied into contiguous scratch buffers and traded with the `+`/`-` face
  neighbours via `MPI_Sendrecv`. At a non-periodic global edge `Cart_shift`
  yields `MPI_PROC_NULL` (a no-op), after which `ZERO_GRADIENT` replicates
  the nearest interior plane into the ghost cells.
- **Remote fetch** (`fetch`): an `MPI.Win` exposes each rank's padded
  buffer; the owner of a global index is found from the pure decomposition
  math, the value is read with a shared-lock `MPI_Get`, and a `UserWarning`
  is raised when (and only when) the access is remote.

## License

MIT — see [LICENSE](LICENSE). © 2026 Alankar Dutta
(`dutta.alankar@gmail.com`).
