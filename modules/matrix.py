"""
Finite-difference matrices and right-hand sides for the heat equation.

This module builds the discrete Laplace operator on a uniform Cartesian
grid for both pure Dirichlet problems and mixed Dirichlet-Neumann
problems that arise in the Dirichlet-Neumann domain-decomposition
scheme.
"""

from scipy.sparse import lil_matrix
import numpy as np
from modules.constants import *


def build_A(nx, ny, neumann_sides=None):
    """
    ## Description

    Build discretization matrix A assuming Dirichlet boundary conditions for all but the
    sides specified by `neumann_sides` param.

    :param int nx:
        Room discretization number of columns.
    :param int ny:
        Room discretization number of rows.
    :param Set neumann_sides:
        Set of possible sides the Neumann boundary condition could be on. Allowed values are
        "left" | "right" | "bottom" | "top".

    :returns sparse:
        Returns a sparse matrix `A` (N, N) where `N = nx*ny`.
    """

    if neumann_sides is None:
        neumann_sides = set()
    else:
        neumann_sides = set(neumann_sides)

    N = nx * ny
    A = lil_matrix((N, N))

    def idx(i, j):
        return j * nx + i

    # Construct standard interior stencil
    for j in range(ny):
        for i in range(nx):
            row = idx(i, j)
            A[row, row] = -4

            if i > 0:
                A[row, idx(i - 1, j)] = 1
            if i < nx - 1:
                A[row, idx(i + 1, j)] = 1
            if j > 0:
                A[row, idx(i, j - 1)] = 1
            if j < ny - 1:
                A[row, idx(i, j + 1)] = 1

    # Left Neumann
    if "left" in neumann_sides:
        for j in range(ny):
            row = idx(0, j)

            A[row, row] = -3
            # Remove immediate neighbour
            A[row, idx(1, j)] = 0
            # Add second point inward
            A[row, idx(2, j)] = 1
    # Right Neumann
    if "right" in neumann_sides:
        for j in range(ny):
            row = idx(nx - 1, j)

            A[row, row] = -3
            # Remove immediate neighbour
            A[row, idx(nx - 2, j)] = 0
            # Add second point inward
            A[row, idx(nx - 3, j)] = 1
    # Bottom Neumann
    if "bottom" in neumann_sides:
        for i in range(nx):
            row = idx(i, 0)

            A[row, row] = -3
            A[row, idx(i, 1)] = 0
            A[row, idx(i, 2)] = 1
    # Top Neumann
    if "top" in neumann_sides:
        for i in range(nx):
            row = idx(i, ny - 1)

            A[row, row] = -3
            A[row, idx(i, ny - 2)] = 0
            A[row, idx(i, ny - 3)] = 1

    return A.tocsr()


def build_rhs(room, nx, ny, neumann_sides=None, flux=None):
    """
    ## Description

    Builds the right hand side vector `b` from the boundary conditions.
    Build discretization matrix A assuming Dirichlet boundary conditions for all but the
    sides specified by `neumann_sides` param.

    :param int nx:
        Room discretization number of columns.
    :param int ny:
        Room discretization number of rows.
    :param Set neumann_sides:
        Set of possible sides the Neumann boundary condition could be on. Allowed values are
        "left" | "right" | "bottom" | "top".
    :param Dict flux:
        Dict of boundary side and flux data. Allowed values are "left" | "right" | "bottom" | "top".

    :returns ndarray:
        Returns a vector `b` (N,) where `N = nx*ny`.
    """

    def idx(i, j):
        """Maps i (col), j (row) to a vector index for `b`."""
        return j * nx + i

    neumann_sides = set() if neumann_sides is None else set(neumann_sides)
    flux = {} if flux is None else flux

    # Empty RHS vector
    b = np.zeros(nx * ny)

    # Handle Dirichlet contributions
    for j in range(ny):
        for i in range(nx):
            k = idx(i, j)

            if j == 0 and "bottom" not in neumann_sides:
                b[k] -= room[0, i + 1]
            if j == ny - 1 and "top" not in neumann_sides:
                b[k] -= room[-1, i + 1]
            if i == 0 and "left" not in neumann_sides:
                b[k] -= room[j + 1, 0]
            if i == nx - 1 and "right" not in neumann_sides:
                b[k] -= room[j + 1, -1]

    # Handle Neumann contributions
    # TODO Are these manually indexing through what could be vector slice operations?
    if "left" in neumann_sides:
        q = np.asarray(flux.get("left", np.zeros(ny)))
        for j in range(ny):
            b[idx(0, j)] -= 2 * DX * q[j]
    if "right" in neumann_sides:
        q = np.asarray(flux.get("right", np.zeros(ny)))
        for j in range(ny):
            b[idx(nx - 1, j)] -= 2 * DX * q[j]
    if "bottom" in neumann_sides:
        q = np.asarray(flux.get("bottom", np.zeros(nx)))
        for i in range(nx):
            b[idx(i, 0)] -= 2 * DX * q[i]
    if "top" in neumann_sides:
        q = np.asarray(flux.get("top", np.zeros(nx)))
        for i in range(nx):
            b[idx(i, ny - 1)] -= 2 * DX * q[i]

    return b
