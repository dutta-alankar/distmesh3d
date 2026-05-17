# Plan: `distmesh3d` — MPI Cartesian-communicator distributed 3D array

## Context

The user wants a well-documented, OOP Python demonstration of MPI Cartesian
communicators operating on a 3D NumPy array that is block-decomposed across
ranks, each rank holding a local sub-block plus a configurable ghost halo.
It must support: global→local index translation with transparent remote
fetch (with an optional "communication happened" warning), neighbour ghost
synchronisation, and per-direction physical boundaries (periodic or
zero-gradient, default periodic). The build must be fully reproducible from
source: a Python 3.14 `uv` venv, with MPICH and mpi4py compiled locally and
tracked as git submodules. Project ships as a git repo (author
`dutta-alankar` / `dutta.alankar@gmail.com`) with README, MIT license,
unit tests, pre-commit/black, and GitHub Actions CI.

Decisions confirmed with the user:
- Package/repo name: **`distmesh3d`**
- Remote fetch: **one-sided RMA** (`MPI.Win` + `Win.Get`)
- CI: **build the MPICH submodule from source, cached**
- MPICH submodule pinned to **latest 4.3.x release tag** (`v4.3.1`, adjust
  to newest 4.3.x at implementation time)

Environment already verified: empty non-git dir; `uv` 0.9.18; Python 3.14.3
available locally (no download); `autoconf`/`automake`/`glibtoolize`/clang/
`make`/`gfortran`/`cmake`/`pkg-config` all present; GitHub reachable.

## Repository layout

```
distmesh3d/
├── .git/                         # git init, author dutta-alankar
├── .gitmodules
├── extern/
│   ├── mpich/                    # submodule → github.com/pmodels/mpich @ v4.3.1
│   └── mpi4py/                   # submodule → github.com/mpi4py/mpi4py @ latest 4.x tag
├── .local/                       # build prefix for MPICH (gitignored)
├── scripts/
│   └── bootstrap.sh              # one-shot: submodules → build MPICH → venv → build mpi4py
├── src/distmesh3d/
│   ├── __init__.py               # public API exports + version
│   ├── decomposition.py          # pure block-decomposition math (no MPI import)
│   ├── boundary.py               # BoundaryCondition enum + per-axis config
│   ├── topology.py               # CartesianTopology: wraps MPI Cartesian comm
│   └── distarray.py              # DistributedArray3D: the main class + RMA window
├── examples/
│   └── demo_cartesian.py         # end-to-end demo (run under mpiexec)
├── tests/
│   ├── test_decomposition.py     # serial pytest (pure math)
│   ├── test_boundary.py          # serial pytest
│   └── test_mpi.py               # MPI integration test, launched via mpiexec
├── .pre-commit-config.yaml       # black (+ basic hygiene hooks)
├── .github/workflows/ci.yml      # lint job + cached MPICH-build test job
├── pyproject.toml                # project metadata, build config, deps, black/pytest
├── .gitignore
├── plan.md                       # in-repo copy of this plan
├── README.md
└── LICENSE                       # MIT, (c) 2026 Alankar Dutta
```

## Submodules & build chain

- `git submodule add https://github.com/pmodels/mpich extern/mpich`,
  checkout tag `v4.3.1`; `git submodule add https://github.com/mpi4py/mpi4py
  extern/mpi4py`, checkout latest stable 4.x tag.
- MPICH from a git **tag** is not pre-bootstrapped: `scripts/bootstrap.sh`
  runs `git submodule update --init --recursive` (MPICH has nested
  submodules), then in `extern/mpich`: `LIBTOOLIZE=glibtoolize ./autogen.sh`
  → `./configure --prefix=$REPO/.local/mpich --disable-fortran
  --with-device=ch4:ofi` → `make -j` → `make install`. (`--disable-fortran`
  speeds the build; mpi4py needs only C.)
- Create venv: `uv venv --python 3.14 --seed .venv`.
- Build mpi4py against the freshly built MPICH: with
  `PATH=$REPO/.local/mpich/bin:$PATH` and `MPICC=$REPO/.local/mpich/bin/mpicc`,
  run `uv pip install --no-build-isolation ./extern/mpi4py`.
- Then `uv pip install -e ".[dev]"` (numpy, pytest, pre-commit, black).
- `scripts/bootstrap.sh` is idempotent (skips MPICH rebuild if
  `.local/mpich/bin/mpicc` exists) so CI caching works.

## Library design (OOP, heavily commented)

`decomposition.py`
- `block_extent(global_n, nprocs, coord) -> (start, count)`: even split with
  remainder spread over the first `global_n % nprocs` blocks. Pure function,
  no MPI — directly unit-testable. Used both for the local block and to
  locate the owner of any global index.
- `owner_coord(global_idx, global_n, nprocs) -> coord` and inverse.

`boundary.py`
- `class BoundaryCondition(enum.Enum)`: `PERIODIC`, `ZERO_GRADIENT`.
- `class BoundarySpec`: per-axis low/high BC; constructor defaults every
  axis to `PERIODIC`; helper `periods_tuple()` → bool triple feeding the
  Cartesian communicator (periodic axes are wrapped by MPI itself).

`topology.py`
- `class CartesianTopology`: takes a base comm + `dims` (auto via
  `MPI.Compute_dims` when unspecified) + periods from `BoundarySpec`.
  Creates `comm.Create_cart(...)`. Exposes `rank`, `size`, `coords`,
  `dims`, and `neighbor(axis, disp)` via `Cart_shift` (returns
  `MPI.PROC_NULL` at non-periodic global edges). `free()`.

`distarray.py`
- `class DistributedArray3D`:
  - `__init__(global_shape, ghost=1, boundary=BoundarySpec(), comm=MPI.COMM_WORLD, dtype=np.float64, dims=None)`.
  - Builds `CartesianTopology`; computes local interior extent via
    `block_extent` per axis; allocates `self._buf` of shape
    `interior + 2*ghost` per axis; `interior` view = `self.local`.
  - Index helpers: `global_to_local(gi, gj, gk) -> (owner_rank,
    local_index_with_ghost_offset)`; `is_local(...)`.
  - `__getitem__/__setitem__` operate on the **interior** in local coords.
  - `update_ghosts()`: for each of the 3 axes, `Sendrecv` the boundary
    interior slab to the negative neighbour and the positive slab to the
    positive neighbour using `Cart_shift` (periodic wrap handled by the
    communicator). After the exchange, for axes whose neighbour is
    `PROC_NULL` (non-periodic global edge) apply the physical BC:
    `ZERO_GRADIENT` → copy nearest interior plane into the ghost layers.
    Periodic axes need no extra work (comm wrapped them).
  - RMA: an `MPI.Win` is created over the **whole local buffer** at
    construction. `fetch(gi, gj, gk, warn_on_comm=True) -> scalar`:
    compute owner via `block_extent`; if owner == self return the local
    value directly; else `Win.Lock(owner)` → `Win.Get(...)` → `Win.Unlock`,
    and `warnings.warn(...)` when `warn_on_comm` (states a remote
    communication occurred). A `fetch_block` convenience may be added if
    time permits; single-point is the required demo.
  - Context-manager support; `free()` releases the window and Cartesian
    communicator. `gather_global()` test/debug helper to reconstruct the
    full array on rank 0 for assertions.

`examples/demo_cartesian.py`: builds a `(16,16,16)` array, ghost=2, mixed
boundaries (e.g. periodic x, zero-gradient y, periodic z), fills the
interior from global coordinates, calls `update_ghosts()`, applies a 7-point
stencil using the halo, demonstrates `fetch()` of a deliberately remote
global index (showing the warning), and verifies against a serial reference
on rank 0. Run: `mpiexec -n 8 python examples/demo_cartesian.py`.

## Tests

- `test_decomposition.py`, `test_boundary.py`: pure pytest, no MPI — exhaust
  `block_extent` partitioning (coverage of remainder), owner lookup,
  `BoundarySpec` defaults (all periodic) and `periods_tuple()`.
- `test_mpi.py`: assertions on a real run, executed via
  `mpiexec -n 8 python -m pytest -q tests/test_mpi.py` — checks ghost
  contents after `update_ghosts()` for both periodic and zero-gradient
  axes, and that `fetch()` of a remote index returns the owner's value and
  raises the warning while a local index does not.
- A `Makefile`/script target `make test` runs both serial and MPI suites.

## Tooling

- `.pre-commit-config.yaml`: `black` (primary, as requested) plus
  `trailing-whitespace`/`end-of-file-fixer`. `pyproject.toml` configures
  `[tool.black]` and `[tool.pytest.ini_options]`.
- `.github/workflows/ci.yml`, two jobs:
  1. **lint**: ubuntu, `pip install pre-commit`, `pre-commit run --all-files`
     (fast, no MPI).
  2. **test**: ubuntu, `actions/checkout` with `submodules: recursive`;
     `actions/cache` keyed on the MPICH submodule SHA + OS for
     `.local/mpich`; on cache miss build MPICH from the submodule; install
     `uv`, create the 3.14 venv, build mpi4py against the built MPICH,
     install dev deps, run serial pytest + `mpiexec -n 4 ... pytest` on the
     MPI suite.
- Git: `git init`; set repo-local `user.name=dutta-alankar` and
  `user.email=dutta.alankar@gmail.com`; submodules added; an initial commit
  authored accordingly.

## Verification (end-to-end)

1. `bash scripts/bootstrap.sh` → succeeds; `.venv` exists,
   `.local/mpich/bin/mpicc` exists, `python -c "import mpi4py; import
   distmesh3d"` works inside the venv.
2. `mpiexec -n 8 python examples/demo_cartesian.py` → prints the remote-fetch
   warning, reports stencil/halo verification PASSED, exits 0.
3. `python -m pytest -q` → serial suites green.
4. `mpiexec -n 8 python -m pytest -q tests/test_mpi.py` → MPI suite green.
5. `pre-commit run --all-files` → black clean.
6. Push to GitHub → both CI jobs green (MPICH build cached after first run).

## Notes / risks

- Building MPICH from a git tag pulls nested submodules and runs autotools;
  first build is ~15–30 min (cached thereafter in CI). Documented in README.
- macOS autogen requires `LIBTOOLIZE=glibtoolize` (present); CI is Ubuntu.
- `--with-device=ch4:ofi` chosen for portability; falls back to default if
  configure rejects it on the runner.
