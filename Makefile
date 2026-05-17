# Convenience targets.  Assumes `bash scripts/bootstrap.sh` has been run and
# the venv is active (or run `make` from a shell where it is).
MPI_RANKS ?= 8

# If the bundled MPICH was built (submodule mode), put it first on PATH.
# When a system MPI is used it is already on PATH and this dir is absent,
# so we only prepend it when it actually exists.
MPICH_BIN := $(CURDIR)/.local/mpich/bin
ifneq ($(wildcard $(MPICH_BIN)/mpiexec),)
export PATH := $(MPICH_BIN):$(PATH)
endif

.PHONY: bootstrap test test-serial test-mpi demo lint format clean

bootstrap:
	bash scripts/bootstrap.sh

test-serial:
	python -m pytest -q tests/test_decomposition.py tests/test_boundary.py

test-mpi:
	mpiexec -n $(MPI_RANKS) python -m pytest -q -p no:cacheprovider tests/test_mpi.py

test: test-serial test-mpi

demo:
	mpiexec -n $(MPI_RANKS) python examples/demo_cartesian.py

lint:
	pre-commit run --all-files

format:
	black src tests examples

clean:
	rm -rf build *.egg-info src/*.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
