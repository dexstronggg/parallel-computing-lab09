import numpy as np
from mpi4py import MPI

from .parallel import parallel
from .ros import (Grid, consecutive_tridiagonal_matrix_algorithm,
                  diagonal_preparation, f, sequential, u_left, u_right)


def direct(y, grid):
    u = np.concatenate(([-1.], y, [1.]))
    return (grid.eps*np.diff(u, n=2)/grid.h**2
            + y*(u[2:]-u[:-2])/(2*grid.h) + y**3)


def dense_check(grid):
    y = grid.initial()[1:-1]
    eye = np.eye(len(y))
    traj = [y.copy()]
    for m in range(grid.m):
        t = m*grid.tau
        right = direct(y, grid)
        supplied = f(y, t+grid.tau/2, grid.h, grid.n, u_left, u_right, grid.eps)
        np.testing.assert_allclose(supplied, right, atol=1e-11, rtol=1e-12)
        jac = np.column_stack([direct(y+1j*1e-20*v, grid).imag/1e-20 for v in eye])
        system = eye-grid.alpha*grid.tau*jac
        a, b, c = diagonal_preparation(y, t, grid.h, grid.n, u_left, u_right,
                                       grid.eps, grid.tau, grid.alpha)
        actual = np.diag(a[1:], -1)+np.diag(b)+np.diag(c[:-1], 1)
        np.testing.assert_allclose(actual, system, atol=1e-12, rtol=1e-12)
        direction = np.linalg.solve(system, right)
        computed = consecutive_tridiagonal_matrix_algorithm(a, b, c, supplied)
        np.testing.assert_allclose(computed, direction, atol=1e-11, rtol=1e-12)
        y = y+grid.tau*direction
        traj.append(y.copy())
    return np.array(traj)


def check(comm):
    for n in (comm.size+1, 23, 200):
        grid = Grid(n, 300, frames=300) if n == 200 else Grid(n, 12, 0.02, 12)
        result = parallel(comm, grid)
        if not comm.rank:
            ref = sequential(grid)
            if n < 200:
                np.testing.assert_allclose(ref[:, 1:-1], dense_check(grid),
                                           atol=1e-11, rtol=0)
            np.testing.assert_allclose(result, ref, atol=1e-9, rtol=0)
            print(f"p={comm.size} n={n} max={np.max(abs(result-ref)):.3e}")
    grid = Grid(800, 100, end=0.002, frames=100)
    result = parallel(comm, grid, True)
    if not comm.rank:
        np.testing.assert_allclose(result, sequential(grid, True), rtol=0, atol=1e-12)


if __name__ == "__main__":
    check(MPI.COMM_WORLD)
