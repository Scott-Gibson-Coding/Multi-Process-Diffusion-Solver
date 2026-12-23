
"""
Dirichlet-Neumann iteration for the multi-room heat equation.

This module implements one step of the Dirichlet-Neumann scheme and the outer iteration loop 
with relaxation. Rank 1 (room 2) is treated with Dirichlet interface conditions; ranks 0, 2 
and (optionally) 3 are treated with Neumann interface conditions.
"""

import numpy as np

from .MPI import send_npdata, recv_npdata, MPI_BOOL
from .geometry import exchange_dirichlet, exchange_neumann
from .room_solver import solve_room1, solve_room2, solve_room3, solve_room4
from .constants import *


def check_exit_condition(rank, new_room, old_room, include_room4):
    """
    ## Description

    The new_room state and old_room state for the current rank to compare. Each thread
    should compute the matrix norm (Frobenius) of the difference. Then all of those norms 
    will be sent to Rank 0, which will check if each room is below a set threshold.

    ```
    * ranks send norm --> rank 0
    rank 0 send True/False --> * ranks
    ```

    :param int rank:
        The rank of the current running thread.
    :param ndarray new_room:
        New room state computed after applying smoothing parameter.
    :param ndarray old_room:
        Old room state to compare.
    :param bool include_room4:
        Set to true if room four is included.

    :returns bool:
        True if the exit condition has been reached. Iterating is safe to stop.
    """

    if rank == 0:
        # Compute and receive norms for all rooms
        norm0 = np.linalg.norm(new_room - old_room)
        norm1 = np.zeros(1)
        norm2 = np.zeros(1)
        norm3 = np.zeros(1)

        recv_npdata(norm1, 1)
        recv_npdata(norm2, 2)
        if include_room4:
            recv_npdata(norm3, 3)

        # Check thresholds
        floorplan_stable = max(norm0, norm1, norm2, norm3) < F_NORM_LIMIT
        result = np.array([floorplan_stable], dtype=bool)

        # Update threads with outcome
        send_npdata(result, 1, dtype=MPI_BOOL)
        send_npdata(result, 2, dtype=MPI_BOOL)
        if include_room4:
            send_npdata(result, 3, dtype=MPI_BOOL)

        return floorplan_stable
    elif rank == 1 or rank == 2 or rank == 3:
        # Compute and send norm
        f_norm = np.linalg.norm(new_room - old_room)
        send_npdata(f_norm, 0)

        # Receive result from rank 0 and return
        result = np.array([False], dtype=bool)
        recv_npdata(result, 0, dtype=MPI_BOOL)

        return result[0]


def dn_iteration(room, n, rank, include_room4=False):
    """
    ## Description

    Perform a single Dirichlet-Neumann iteration for the room belonging to the given MPI rank.

    The algorithm follows the classic ordering:
        1. Rank 1 (room 2) receives Dirichlet data on its interfaces, optionally exchanges data
           with room 4, then solves a pure Dirichlet problem.
        2. Ranks 0, 2 (and 3) receive the corresponding Neumann fluxes and solve Neumann problems
           on their interfaces.

    :param ndarray room:
        Current temperature field of the local room (including boundary values). Shape depends
        on the room:

        - room 1 / room 3 \\: (N+1, N+1)
        - room 2          \\: (2N+1, N+1)
        - room 4          \\: (N/2+1, N/2+1)   (when include_room4=True)
    :param float dx:
        Mesh width.
    :param int rank:
        MPI rank of the calling process (0, 1, 2 or 3).
    :param bool, optional include_room4:
        If True, also couple room 2 with the additional room 4 (requires four MPI ranks).
        Default is False.

    :returns ndarray:
        Updated temperature field of the local room after one iteration.
    """

    # Stores flux across a room side, keyed by {"left", "right"}
    flux = {}

    if rank == 1:
        # 1. Receive Dirichlet data from rooms 1 & 3 & 4*
        room = exchange_dirichlet(room, n, with_room4=include_room4)

        # 2. Solve room 2
        room = solve_room2(room)

        # 3. *Now* compute fluxes from the new solution and send them
        exchange_neumann(room, n, with_room4=include_room4)
        return room

    if rank == 0:
        # Send current interface temperatures
        exchange_dirichlet(room, n)
        # Receive flux that was computed *after* room 2 was solved
        flux["right"] = exchange_neumann(room, n)
        return solve_room1(room, flux)

    if rank == 2:
        exchange_dirichlet(room, n)
        flux["left"] = exchange_neumann(room, n)
        return solve_room3(room, flux)

    if rank == 3:
        exchange_dirichlet(room, n, with_room4=include_room4)
        flux["left"] = exchange_neumann(room, n, with_room4=include_room4)
        return solve_room4(room, flux)


def dirichlet_neumann(room, n, rank, iterations=10, omega=0.8, include_room4=False):
    """
    ## Description

    Run the full Dirichlet-Neumann iteration with relaxation.

    Starting from the supplied initial temperature field, the method loops through all
    iterations and applies relaxation after every step.  All necessary intermediate states
    are stored and returned.

    :param ndarray room:
        Initial temperature field of the local room (including boundaries).
    :param float dx:
        Mesh width.
    :param int rank:
        MPI rank of the calling process.
    :param int, optional iterations:
        Number of Dirichlet-Neumann iterations to perform.  Defaults to 10.
    :param float, optional omega:
        Relaxation parameter in (0, 1].  Smaller values increase stability at the cost of
        slower convergence.  Default is 0.8.
    :param bool, optional include_room4:
        Whether to include the optional fourth room.  Default is False.

    :returns tuple(ndarray, int):

    ndarray
        Array of shape ``(iterations + 1, *room.shape)`` containing the
        temperature field after every iteration (index 0 is the initial
        state).
    int
        Number of iterations used, could be less than the requested number if the room state
        stabilizes quickly.
    """

    states = []

    states.append(room.copy())

    for k in range(iterations):
        old_room = room.copy()
        new_room = dn_iteration(room, n, rank, include_room4)

        room = relax(new_room, old_room, omega)

        # Save a copy of this iteration
        if ANIMATE:
            states.append(room.copy())
        elif (k == iterations-1) or (k == 0):
            states.append(room.copy())

        # Only print once to console
        # TODO Create a custom print statement for logging/debug statements.
        # All printing should be handled by a single main thread in general to avoid double printing
        # to the console, however there may be niche cases, mainly in debugging, where it makes sense
        # for each rank to print alongside their id.
        if rank == 0:
            print(f"Iteration {k+1} finished", flush=True)

        # Check if the floorplan is stable, and if so break from loop
        if check_exit_condition(rank, room, old_room, include_room4):
            return np.array(states), k+1

    return np.array(states), iterations


def relax(u_new, u_old, omega):
    """
    ## Description

    Apply relaxation constant omega to the change in room state.

    _Computes:_ `u ← omega · u_new + (1 - omega) · u_old`

    This dampens high-frequency oscillations that can appear in the Dirichlet-Neumann iteration.

    :param ndarray u_new:
        Solution obtained from the most recent Dirichlet or Neumann solve.
    :param ndarray u_old:
        Solution from the previous iteration (same shape as `u_new`).
    :param float omega:
        Relaxation weight in (0, 1]. ``omega = 1`` recovers the pure Dirichlet-Neumann update.

    :returns ndarray:
        Relaxed temperature field.
    """

    return omega * u_new + (1 - omega) * u_old
