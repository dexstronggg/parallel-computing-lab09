import numpy as np
from mpi4py import MPI
from numba import njit

from .ros import matrix, rhs, sweep, update, u_left, u_right


@njit(cache=True)
def eliminate(a, b, c, d):
    for i in range(1, len(b)):
        factor = a[i]/b[i-1]
        a[i] = -factor*a[i-1]
        b[i] -= factor*c[i-1]
        d[i] -= factor*d[i-1]
    for i in range(len(b)-3, -1, -1):
        factor = c[i]/b[i+1]
        c[i] = -factor*c[i+1]
        a[i] -= factor*a[i+1]
        d[i] -= factor*d[i+1]


@njit(cache=True)
def recover(a, b, c, d, pair):
    for i in range(len(b)-1):
        d[i] = (d[i]-a[i]*pair[0]-c[i]*pair[1])/b[i]
    d[-1] = pair[1]


class Interface:
    def __init__(self, cart, counts):
        self.comm = cart
        self.left, self.right = cart.Shift(0, 1)
        self.adjust = self.right != MPI.PROC_NULL and counts[self.right] > 1
        self.edge = np.empty(4)
        self.pair = np.empty(2)
        self.rows = self.pairs = None
        if not cart.rank:
            self.rows = np.empty((cart.size, 4))
            self.pairs = np.empty((cart.size, 2))

    def solve(self, data):
        a, b, c, d = data
        eliminate(a, b, c, d)
        self.comm.Sendrecv(data[:, 0].copy(), dest=self.left, sendtag=3,
                           recvbuf=self.edge, source=self.right, recvtag=3)
        if self.adjust:
            factor = c[-1]/self.edge[1]
            b[-1] -= factor*self.edge[0]
            c[-1] = -factor*self.edge[2]
            d[-1] -= factor*self.edge[3]
        self.comm.Gather(data[:, -1].copy(), self.rows)
        if self.rows is not None:
            sweep(*self.rows.T)
            self.pairs[:, 1] = self.rows[:, 3]
            self.pairs[1:, 0] = self.rows[:-1, 3]
            self.pairs[0, 0] = 0.
        self.comm.Scatter(self.pairs, self.pair)
        recover(a, b, c, d, self.pair)


def parallel(comm, grid, explicit=False):
    if comm.size > grid.n-1:
        raise ValueError("More processes than interior points")
    if explicit and grid.eps*grid.tau/grid.h**2 > 0.5:
        raise ValueError("Excessive time step for explicit diffusion")
    cart = comm.Create_cart([comm.size], periods=[False], reorder=True)
    try:
        root = comm.bcast(cart.rank if comm.rank == 0 else None)
        left, right = cart.Shift(0, 1)
        base, extra = divmod(grid.n-1, cart.size)
        counts = np.full(cart.size, base, dtype=np.int32)
        counts[:extra] += 1
        offsets = np.cumsum(counts, dtype=np.int32)-counts
        length = int(counts[cart.rank])
        u = np.empty(length+2)
        u[0], u[-1] = u_left(0), u_right(0)
        result = source = None
        if cart.rank == root:
            result = np.empty((grid.frames+1, grid.n+1))
            result[0] = grid.initial()
            result[:, 0], result[:, -1] = u_left(0), u_right(0)
            source = [result[0, 1:-1], counts, offsets, MPI.DOUBLE]
        cart.Scatterv(source, u[1:-1], root=root)
        system = np.empty((4, length))
        a, b, c, d = system
        interface = None if explicit else Interface(cart, counts)
        stride = grid.m//grid.frames
        h, tau = grid.h, grid.tau
        for step in range(1, grid.m+1):
            cart.Sendrecv(u[1:2], dest=left, sendtag=1,
                          recvbuf=u[-1:], source=right, recvtag=1)
            cart.Sendrecv(u[-2:-1], dest=right, sendtag=2,
                          recvbuf=u[:1], source=left, recvtag=2)
            rhs(u, h, grid.eps, d)
            if not explicit:
                matrix(u, h, grid.eps, tau, grid.alpha, a, b, c,
                       cart.rank == 0, cart.rank == cart.size-1)
                interface.solve(system)
            update(u, d, tau)
            if step % stride == 0:
                target = None
                if cart.rank == root:
                    target = [result[step//stride, 1:-1], counts, offsets, MPI.DOUBLE]
                cart.Gatherv(u[1:-1], target, root=root)
        return result
    finally:
        cart.Free()
