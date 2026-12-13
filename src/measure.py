import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .parallel import parallel
from .ros import Grid, sequential

CASES = {
    "main": (20000, 5000, False),
    "small_n": (2000, 5000, False),
    "mid_n": (10000, 5000, False),
    "short": (20000, 1000, False),
    "mid_m": (20000, 2500, False),
    "implicit": (800, 5000, False),
    "explicit": (800, 100000, True),
}
OUT = Path("report")


def run(comm):
    p = comm.size
    cases = CASES if p in (1, 4) else {"main": CASES["main"]}
    rows = []
    for case, (n, m, explicit) in cases.items():
        grid = Grid(n, m)
        warm = Grid(n, 40, end=40*grid.tau)
        if p == 1:
            sequential(warm, explicit)
        else:
            parallel(comm, warm, explicit)
        path = OUT / (case + ".npy")
        reference = np.load(path) if not comm.rank and p > 1 else None
        for trial in range(1, 4):
            comm.Barrier()
            start = MPI.Wtime()
            solution = sequential(grid, explicit) if p == 1 else parallel(comm, grid, explicit)
            duration = MPI.Wtime() - start
            seconds = comm.reduce(duration, op=MPI.MAX)
            if not comm.rank:
                assert np.isfinite(solution).all()
                assert np.all(solution[:, 0] == -1) and np.all(solution[:, -1] == 1)
                np.testing.assert_array_equal(solution[0], grid.initial())
                if reference is None:
                    reference = solution
                    np.save(path, solution)
                error = np.max(abs(solution-reference))
                if error > 1e-8:
                    raise ArithmeticError((case, p, error))
                rows.append([case, n, m, p, trial, seconds, error])
                print(case, p, trial, round(seconds, 4), error, flush=True)
    if not comm.rank:
        with (OUT / f"p{p}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("case n m p trial seconds max_diff".split())
            writer.writerows(rows)


if __name__ == "__main__":
    run(MPI.COMM_WORLD)
