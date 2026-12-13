import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .parallel import parallel
from .ros import Grid


class Profile:
    def __init__(self, comm, counters):
        self.comm = comm
        self.counters = counters

    def Create_cart(self, *args, **kwargs):
        return Profile(self.comm.Create_cart(*args, **kwargs), self.counters)

    def __getattr__(self, name):
        method = getattr(self.comm, name)
        if name not in ("Sendrecv", "Gather", "Scatter", "Scatterv", "Gatherv"):
            return method

        def timed(*args, **kwargs):
            if name == "Sendrecv":
                index = 1 if kwargs["sendtag"] == 3 else 0
            elif name in ("Gather", "Scatter"):
                index = 1
            else:
                index = 2
            start = MPI.Wtime()
            result = method(*args, **kwargs)
            self.counters[index] += MPI.Wtime()-start
            return result
        return timed


def run(comm):
    grid = Grid()
    parallel(comm, Grid(grid.n, 40, end=40*grid.tau))
    rows = []
    for trial in range(1, 4):
        counters = [0., 0., 0.]
        wrapper = Profile(comm, counters)
        comm.Barrier()
        start = MPI.Wtime()
        result = parallel(wrapper, grid)
        duration = MPI.Wtime()-start
        times = comm.gather((duration, *counters))
        if not comm.rank:
            np.testing.assert_allclose(result, np.load("report/main.npy"),
                                       atol=1e-8, rtol=0)
            rows.append([comm.size, trial, *max(times)])
    if not comm.rank:
        with Path(f"report/profile{comm.size}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow("p trial seconds halo interface distribution".split())
            writer.writerows(rows)
        print(rows, flush=True)


if __name__ == "__main__":
    run(MPI.COMM_WORLD)
