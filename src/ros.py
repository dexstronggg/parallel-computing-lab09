from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass(frozen=True)
class Grid:
    n: int = 20000
    m: int = 5000
    end: float = 2.
    frames: int = 20
    eps: float = 10**(-1.5)
    alpha: float = 0.5

    def __post_init__(self):
        if min(self.n-1, self.m, self.frames, self.end) <= 0 or self.m % self.frames:
            raise ValueError("Invalid grid or snapshot interval")

    @property
    def h(self):
        return 1./self.n

    @property
    def tau(self):
        return self.end/self.m

    def initial(self):
        x = np.linspace(0, 1, self.n+1)
        u = np.sin(3*np.pi*(x-1/6))
        u[0], u[-1] = u_left(0), u_right(0)
        return u


def u_left(t):
    return -1.


def u_right(t):
    return 1.


@njit(cache=True)
def rhs(u, h, eps, d):
    diffusion = eps/(h*h)
    grad = 0.5/h
    for i in range(len(d)):
        l, v, r = u[i], u[i+1], u[i+2]
        d[i] = diffusion*(r-2*v+l) + v*(r-l)*grad + v*v*v


@njit(cache=True)
def matrix(u, h, eps, tau, alpha, a, b, c, first, last):
    diffusion = eps/(h*h)
    grad = 0.5/h
    scale = -alpha*tau
    for i in range(len(b)):
        l, v, r = u[i], u[i+1], u[i+2]
        a[i] = scale*(diffusion-v*grad)
        b[i] = 1 + scale*(-2*diffusion+(r-l)*grad+3*v*v)
        c[i] = scale*(diffusion+v*grad)
    if first:
        a[0] = 0.
    if last:
        c[-1] = 0.


def extended(y, t, N, left, right):
    if len(y) != N-1 or N < 2:
        raise ValueError("Expected N-1 interior values")
    u = np.empty(N+1)
    u[1:-1] = y
    u[0], u[-1] = left(t), right(t)
    return u


def f(y, t, h, N, u_left, u_right, eps):
    d = np.empty(N-1)
    rhs(extended(y, t, N, u_left, u_right), h, eps, d)
    return d


def diagonal_preparation(y, t, h, N, u_left, u_right, eps, tau, alpha):
    a, b, c = np.empty((3, N-1))
    u = extended(y, t, N, u_left, u_right)
    matrix(u, h, eps, tau, alpha, a, b, c, True, True)
    return a, b, c


@njit(cache=True)
def sweep(a, b, c, d):
    for i in range(1, len(b)):
        factor = a[i]/b[i-1]
        b[i] -= factor*c[i-1]
        d[i] -= factor*d[i-1]
    d[-1] /= b[-1]
    for i in range(len(b)-2, -1, -1):
        d[i] = (d[i]-c[i]*d[i+1])/b[i]


def consecutive_tridiagonal_matrix_algorithm(a, b, c, d):
    diag = np.array(b, dtype=float, copy=True)
    result = np.array(d, dtype=float, copy=True)
    sweep(np.asarray(a), diag, np.asarray(c), result)
    return result


@njit(cache=True)
def update(u, direction, tau):
    for i in range(len(direction)):
        u[i+1] += tau*direction[i]


def sequential(grid, explicit=False):
    if explicit and grid.eps*grid.tau/grid.h**2 > 0.5:
        raise ValueError("Excessive time step for explicit diffusion")
    u = grid.initial()
    a, b, c, d = np.empty((4, grid.n-1))
    result = np.empty((grid.frames+1, grid.n+1))
    result[0] = u
    stride = grid.m//grid.frames
    h, tau = grid.h, grid.tau
    for step in range(1, grid.m+1):
        rhs(u, h, grid.eps, d)
        if not explicit:
            matrix(u, h, grid.eps, tau, grid.alpha, a, b, c, True, True)
            sweep(a, b, c, d)
        update(u, d, tau)
        if step % stride == 0:
            result[step//stride] = u
    return result
