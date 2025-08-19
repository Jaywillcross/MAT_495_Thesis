"""
Program:   Functions for chain solver. Adapted from string/whip solver.

Author:     James Cross
Created:    07/16/2024
Edited:     07/20/2025
"""

# ----------
from parameters import delta_s, delta_t, N, nu

# Import libraries
import numpy as np
from numpy.linalg import norm
from scipy.sparse import lil_array
from scipy.sparse.linalg import spsolve
from scipy.signal import convolve
import matplotlib.pyplot as plt
import sympy as sp
import sympy.vector as vt

from time import perf_counter
from multiprocessing import Pool
import os

# Debug plot ------------------------------------------------------------------

debug_pre_movie = False  # whether or not to stop before the pre-movie calculations
debug_movie = False  # whether or not to stop before the movie making process
debug_plot = True
debug_time = 0

# Tests
tension_test = True  # test for nans and infs in tension
stretch_test = False  # check that the total length of the string didnt
# stretch too much

# Functions -------------------------------------------------------------------

# Initial condition functions -------------------------------------------------


def gen_fourier_series(odd_coefficients, even_coefficients):
    # The first coefficient is the first harmonic, not the offset.
    # Odd and even coefficients should be 1-d ndarrays
    difference = odd_coefficients.size - even_coefficients.size
    if difference > 0:
        even_coefficients = np.pad(
            even_coefficients, (0, difference), mode="constant", constant_values=0
        )
    if difference < 0:
        odd_coefficients = np.pad(
            odd_coefficients, (0, difference), mode="constant", constant_values=0
        )
    length = odd_coefficients.size

    def fourier_series(s, period):
        value = np.sum(
            np.array(
                [
                    odd_coefficients[j - 1] * np.cos(2 * np.pi * j / period * s)
                    + even_coefficients[j - 1] * np.sin(2 * np.pi * j / period * s)
                    for j in range(1, length)
                ]
            )
        )
        return value

    return fourier_series


def correct_velocity(state, grid_information):
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    tangent = get_tangent(state, grid_information)

    temp_vel_ccw_zero = vel.copy()
    temp_vel_cw_zero = vel.copy()
    temp_vel_ccw_half = vel.copy()
    temp_vel_cw_half = vel.copy()

    # Apply the correction successively through the string in both directions
    for j in range(0, M):
        # start at s = 0 (j=0) and advance CCW (in +s direction)
        temp_vel_ccw_zero[:, j] = temp_vel_ccw_zero[:, j] - (
            (temp_vel_ccw_zero[:, j] - temp_vel_ccw_zero[:, (j - 1) % M])
            + (temp_vel_ccw_zero[:, (j - 1) % M] - temp_vel_ccw_zero[:, (j - 2) % M])
        ).dot(tangent[:, (j - 1) % M]) * (
            tangent[:, (j - 1) % M] / norm(tangent[:, (j - 1) % M])
        )

        # start at s = 0 (j=0) and advance CW (in -s direction)
        temp_vel_cw_zero[:, (-j) % M] = temp_vel_cw_zero[:, (-j) % M] - (
            (temp_vel_cw_zero[:, (-j) % M] - temp_vel_cw_zero[:, -(j - 1) % M])
            + (temp_vel_cw_zero[:, -(j - 1) % M] - temp_vel_cw_zero[:, -(j - 2) % M])
        ).dot(tangent[:, -(j - 1) % M]) * (
            tangent[:, -(j - 1) % M] / norm(tangent[:, -(j - 1) % M])
        )

    for j in range(M // 2, M + M // 2):
        # start at s = 0 (j=0) and advance CCW (in +s direction)
        temp_vel_ccw_half[:, (j) % M] = temp_vel_ccw_half[:, (j) % M] - (
            (temp_vel_ccw_half[:, (j) % M] - temp_vel_ccw_half[:, (j - 1) % M])
            + (temp_vel_ccw_half[:, (j - 1) % M] - temp_vel_ccw_half[:, (j - 2) % M])
        ).dot(tangent[:, (j - 1) % M]) * (
            tangent[:, (j - 1) % M] / norm(tangent[:, (j - 1) % M])
        )

        # start at s = 0 (j=0) and advance CW (in -s direction)
        temp_vel_cw_half[:, (-j) % M] = temp_vel_cw_half[:, (-j) % M] - (
            (temp_vel_cw_half[:, (-j) % M] - temp_vel_cw_half[:, -(j - 1) % M])
            + (temp_vel_cw_half[:, -(j - 1) % M] - temp_vel_cw_half[:, -(j - 2) % M])
        ).dot(tangent[:, -(j - 1) % M]) * (
            tangent[:, -(j - 1) % M] / norm(tangent[:, -(j - 1) % M])
        )

    # Save the corrections in vel
    vel = 0.25 * (
        temp_vel_ccw_zero + temp_vel_cw_zero + temp_vel_ccw_half + temp_vel_cw_half
    )

    return vel


def expensive_correct_velocity(state, grid_information):
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    tangent = get_tangent(state, grid_information)

    temp_vel_cw = [vel.copy() for i in range(M)]
    temp_vel_ccw = [vel.copy() for i in range(M)]

    # Apply the correction successively through the string in both directions
    for i in range(M):
        for j in range(i, M + i):
            # start at s = 0 (j=0) and advance CCW (in +s direction)
            temp_vel_ccw[i][:, j % M] = temp_vel_ccw[i][:, j % M] - (
                (temp_vel_ccw[i][:, j % M] - temp_vel_ccw[i][:, (j - 1) % M])
                + (temp_vel_ccw[i][:, (j - 1) % M] - temp_vel_ccw[i][:, (j - 2) % M])
            ).dot(tangent[:, (j - 1) % M]) * (
                tangent[:, (j - 1) % M] / norm(tangent[:, (j - 1) % M])
            )

            # start at s = 0 (j=0) and advance CW (in -s direction)
            temp_vel_cw[i][:, (-j) % M] = temp_vel_cw[i][:, (-j) % M] - (
                (temp_vel_cw[i][:, (-j) % M] - temp_vel_cw[i][:, -(j - 1) % M])
                + (temp_vel_cw[i][:, -(j - 1) % M] - temp_vel_cw[i][:, -(j - 2) % M])
            ).dot(tangent[:, -(j - 1) % M]) * (
                tangent[:, -(j - 1) % M] / norm(tangent[:, -(j - 1) % M])
            )

    # Save the corrections in vel
    new_vel = np.zeros_like(vel)
    for i in range(M):
        new_vel += 0.5 * (temp_vel_ccw[i] + temp_vel_cw[i]) / M

    return np.vstack([pos, new_vel])


# ORIGINAL
def analytical_correct_velocity(initial_state, speed, grid_information):
    """
    ONLY does Thess initial conditions
    initial_state, same as expensive_correct_velocity()
    grid_information, same as ^^^ but unused

    OLD prameters below
    Used to be ```def analytical_correct_velocity(s, x, y, xdot, ydot):'''
    s is a numpy array of the arc lengths.
    x, y, xdot, and ydot are all sympy functions of s_sym.
    The output is a numpy array for the initial velocity in the shape (2,M).
    """
    delta_s, M = grid_information
    L = delta_s * M
    s = np.arange(M) * (delta_s / L * 2 * np.pi)

    N = vt.CoordSys3D("N")
    s_sym, d, c = sp.symbols("s d c")
    x = sp.cos(s_sym)
    y = sp.sin(s_sym)
    xdot = -0.1 * sp.cos(s_sym)
    ydot = 0.1 * sp.sin(s_sym)

    r = x * N.i + y * N.j
    rdot = xdot * N.i + ydot * N.j

    r_s = sp.diff(r, s_sym)
    rdot_s = sp.diff(rdot, s_sym)

    rdot_s = rdot_s - rdot_s.dot(r_s) * r_s

    rdot_from_0_to_s = sp.integrate(rdot_s, (s_sym, 0, d)).doit()

    # rdot_at_0 is the same as 'rdot_mean' from the condition of no
    # initial net velocity
    rdot_at_0 = (-1 / (2 * sp.pi)) * sp.integrate(
        rdot_from_0_to_s, (d, 0, 2 * sp.pi)
    ).doit()

    rdot_at_s = sp.simplify(rdot_from_0_to_s + rdot_at_0)

    xdot_func = sp.lambdify(d, rdot_at_s.coeff(N.i), "numpy")
    ydot_func = sp.lambdify(d, rdot_at_s.coeff(N.j), "numpy")

    return np.vstack(
        [
            initial_state[0, :],
            initial_state[1, :],
            speed * xdot_func(s),
            speed * ydot_func(s),
        ]
    )


def correct_velocity_debug(state, grid_information):
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    # Create figures and axes for plot
    fig_debug, ax_debug = plt.subplots(2, 2, layout="constrained")
    for axes in ax_debug.flatten():
        axes.set_aspect(1, adjustable="box")

    # Define plotting parameters
    my_headwidth = 0.1
    my_width = 0.01
    my_length = 1
    my_headlength = 0.7
    my_headaxislength = 0.5

    # Calculate the first derivatives of rdot and r with respect to arc length
    vel_s = np.empty_like(vel)
    for j in range(M):
        vel_s[:, j] = 0.5 * (
            ((vel[:, (j + 1) % M] - vel[:, (j) % M]) / delta_s)
            + ((vel[:, (j) % M] - vel[:, (j - 1) % M]) / delta_s)
        )

    # Pre-correction plotting for the debug plot

    # Plot the string on each of the plots
    ax_debug[0][0].plot(pos[0, :], pos[1, :], color="blue")
    ax_debug[1][0].plot(pos[0, :], pos[1, :], color="blue")
    ax_debug[0][1].plot(pos[0, :], pos[1, :], color="blue")
    ax_debug[1][1].plot(pos[0, :], pos[1, :], color="blue")

    # Plot rdot (left) and rdot_s (right) on the top row of the debug plot
    ax_debug[0][0].set_title("vel before")
    ax_debug[0][0].quiver(
        pos[0, :],
        pos[1, :],
        vel[0, :],
        vel[1, :],
        headwidth=my_headwidth,
        width=my_width,
        minlength=my_length,
        headlength=my_headlength,
        headaxislength=my_headaxislength,
    )
    ax_debug[0][1].set_title("vel_s before")
    ax_debug[0][1].quiver(
        pos[0, :],
        pos[1, :],
        vel_s[0, :],
        vel_s[1, :],
        headwidth=my_headwidth,
        width=my_width,
        minlength=my_length,
        headlength=my_headlength,
        headaxislength=my_headaxislength,
    )

    vel = expensive_correct_velocity(state, grid_information)[2:4, :]

    # Re-calculate vel_s for the debug plot
    for j in range(M):
        vel_s[:, j] = 0.5 * (
            ((vel[:, (j + 1) % M] - vel[:, (j) % M]) / delta_s)
            + ((vel[:, (j) % M] - vel[:, (j - 1) % M]) / delta_s)
        )

    # Post-correction plotting for the debug plot
    ax_debug[1][0].set_title("vel after")
    ax_debug[1][0].quiver(
        pos[0, :],
        pos[1, :],
        vel[0, :],
        vel[1, :],
        headwidth=my_headwidth,
        width=my_width,
        minlength=my_length,
        headlength=my_headlength,
        headaxislength=my_headaxislength,
    )
    ax_debug[1][1].set_title("vel_s after")
    ax_debug[1][1].quiver(
        pos[0, :],
        pos[1, :],
        vel_s[0, :],
        vel_s[1, :],
        headwidth=my_headwidth,
        width=my_width,
        minlength=my_length,
        headlength=my_headlength,
        headaxislength=my_headaxislength,
    )

    # Show the debug plot
    plt.show()

    return vel


# Evolution functions ---------------------------------------------------------


def get_tension(state, grid_information, regularizations, reg_coefficients):
    # Unpack the state, the grid, which regularizations to do, and coefficients
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information
    do_dissipation, do_elasticity = regularizations
    nu, epsilon = reg_coefficients

    # Calculate the transformation matrix and inhomogeneous terms
    transformation_matrix = lil_array((M, M))
    inhomo_term = np.empty(M)

    for j in range(M):
        transformation_matrix[j, (j + 1) % M] = (
            pos[:, (j + 2) % M] - pos[:, (j + 1) % M]
        ).dot(pos[:, (j + 1) % M] - pos[:, j]) / (delta_s**2)
        transformation_matrix[j, j] = -2
        transformation_matrix[j, (j - 1) % M] = (pos[:, j] - pos[:, (j - 1) % M]).dot(
            pos[:, (j + 1) % M] - pos[:, j]
        ) / (delta_s**2)

    inhomo_term = -norm(np.roll(vel, -1, axis=1) - vel, axis=0) ** 2

    # einsum just allows taking dot products of vectors stored in arrays
    inhomo_term += (+nu / (delta_s**2)) * np.einsum(
        "ij,ij->j",
        (
            np.roll(vel, -2, axis=1)
            - 3 * np.roll(vel, -1, axis=1)
            + 3 * vel
            - np.roll(vel, 1, axis=1)
        ),
        (np.roll(pos, -1, axis=1) - pos),
    )

    transformation_matrix = transformation_matrix.tocsc()

    # Solve the matrix equation for tension
    tension = spsolve(transformation_matrix, inhomo_term)

    return tension


# Functions to get derivatives of vectors and other mathematical quantities ---


def solve_tangent(state, grid_information):
    """Solve for the tangent vector to the string (x_s)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    # Calculate first derivative
    tangent = 0.5 * (
        ((np.roll(pos, -1, axis=1) - pos) / delta_s)
        + ((pos - np.roll(pos, 1, axis=1)) / delta_s)
    )

    return tangent


def solve_curvature(state, grid_information):
    """Solve for the curvature (x_ss)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    curvature = (1 / delta_s**2) * (
        np.roll(pos, -1, axis=1) - 2 * pos + np.roll(pos, 1, axis=1)
    )

    return curvature


def solve_tangent_vel(state, grid_information):
    """Solve for the tangent vector to the string (x_st)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    # Calculate first derivative
    tangent_vel = np.empty_like(vel)
    for j in range(M):
        tangent_vel[:, (j) % M] = 0.5 * (
            ((vel[:, (j + 1) % M] - vel[:, (j) % M]) / delta_s)
            + ((vel[:, (j) % M] - vel[:, (j - 1) % M]) / delta_s)
        )

    return tangent_vel


def solve_curvature_vel(state, grid_information):
    """Solve for the curvature of the velocity (x_sst)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    curvature_vel = np.empty_like(vel)
    for j in range(M):
        coefficient = 1 / (delta_s**2)
        curvature_vel[:, j] = coefficient * (
            vel[:, (j + 1) % M] - 2 * vel[:, (j) % M] + vel[:, (j - 1) % M]
        )

    return curvature_vel


def solve_curvature_tangent_vel(state, grid_information):
    """
    Solve for the curvature of the tangent velocity (x_ssst)
    or alternatively understood as the tangent to the curvature of the velocity
    """
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    vel_ss = solve_curvature_vel(state, grid_information)

    curvature_tangent_vel = np.empty_like(vel)
    for j in range(M):
        curvature_tangent_vel[:, j] = 0.5 * (
            (vel_ss[:, (j + 1) % M] - vel_ss[:, j]) / delta_s
            + (vel_ss[:, j] - vel_ss[:, (j - 1) % M]) / delta_s
        )

    return curvature_tangent_vel


def solve_curvature_curvature(state, grid_information):
    """Solve for the 4-th s derivative of position (x_ssss)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    pos_ss = solve_curvature(state, grid_information)

    curvature_curvature = np.empty_like(pos_ss)
    for j in range(M):
        coefficient = 1 / (delta_s**2)
        curvature_curvature[:, j] = coefficient * (
            pos_ss[:, (j + 1) % M] - 2 * pos_ss[:, (j) % M] + pos_ss[:, (j - 1) % M]
        )

    return curvature_curvature


def solve_curvature_curvature_tangent(state, grid_information):
    """Solve for the 5-th s derivative of position (x_sssss)"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    pos_ssss = solve_curvature_curvature(state, grid_information)

    curvature_curvature_tangent = np.empty_like(pos_ssss)
    for j in range(M):
        curvature_curvature_tangent[:, j] = 0.5 * (
            (pos_ssss[:, (j + 1) % M] - pos_ssss[:, j]) / delta_s
            - (pos_ssss[:, j] - pos_ssss[:, (j - 1) % M]) / delta_s
        )

    return curvature_curvature_tangent


def solve_radius_of_curvature(state, grid_information):
    """Solve for the radius of curvature"""
    # Unpack the state and the grid
    pos = state[0:2, :]
    vel = state[2:4, :]
    delta_s, M = grid_information

    pos_s = solve_tangent(state, grid_information)
    pos_ss = solve_curvature(state, grid_information)

    radius_of_curvature = np.empty_like(delta_s)
    # formula for radius of curvature from Wolfram Mathworld
    # https://mathworld.wolfram.com/RadiusofCurvature.html
    radius_of_curvature = (norm(pos_s, axis=0) ** 3) / (
        pos_s[0, :] * pos_ss[1, :] - pos_s[1, :] * pos_ss[0, :]
    )

    return radius_of_curvature


# Functions for post-processing data ------------------------------------------
def calculate_passive_variable(
    variable_name, get_function, number_of_saves, N_limit, args
):
    """
    variable_name is a string for either "energy", "vorticity", "curvature"
    "max_curvature", "max_vorticity", or "min_tension"
    """

    # number_of_saves is 1's based
    for i in range(1, number_of_saves + 1):
        try:
            variable = np.load(f"{variable_name}_{i}.npy")
            print(
                f"Loading {variable_name} from frames {(i-1)*N_limit} to {i*(N_limit-1)}"
            )
        except (OSError, FileNotFoundError):
            print(
                f"Calculating {variable_name} for frames {(i-1)*N_limit} to {i*(N_limit-1)}"
            )
            variable = get_function(i, *args)

            np.save(f"{variable_name}_{i}.npy", variable)
            print(
                f"Saving {variable_name} for frames {(i-1)*N_limit} to {i*(N_limit-1)}"
            )

    return


def get_energy(i, L, initial_energy):
    rdot = np.load(f"rdot_data_{i}.npy")
    energy = 0.5 * L * np.sum(norm(rdot, axis=0) ** 2, axis=0)
    energy = (energy / initial_energy) - 1

    return energy


def get_sigmaxss(i, delta_s):
    xss = get_curvature(i, delta_s)
    sigma = np.load(f"sigma_{i}.npy")
    print(sigma.shape)
    print(xss.shape)
    sigmaxss = sigma * norm(xss, axis=0) ** 2
    print(sigmaxss.shape)

    return sigmaxss


def get_curvature(i, delta_s):
    r = np.load(f"r_data_{i}.npy")
    curvature = (1 / delta_s**2) * norm(
        np.roll(r, -1, axis=1) - 2 * r + np.roll(r, 1, axis=1), axis=0
    )

    return curvature


def get_signed_curvature(i, delta_s):
    r = np.load(f"r_data_{i}.npy")
    r_s = 0.5 * (
        ((np.roll(r, -1, axis=1) - r) / delta_s)
        + ((r - np.roll(r, 1, axis=1)) / delta_s)
    )

    # normalize it so the dot product doesn't change the length
    r_s = r_s / norm(r_s, axis=0)

    r_ss = (1 / delta_s**2) * (np.roll(r, -1, axis=1) - 2 * r + np.roll(r, 1, axis=1))

    signed_curvature = r_ss[1, :, :] * r_s[0, :, :] - r_ss[0, :, :] * r_s[1, :, :]

    return signed_curvature


def get_vorticity(i, delta_s):
    r = np.load(f"r_data_{i}.npy")
    rdot = np.load(f"rdot_data_{i}.npy")

    r_s = 0.5 * (
        ((np.roll(r, -1, axis=1) - r) / delta_s)
        + ((r - np.roll(r, 1, axis=1)) / delta_s)
    )
    rdot_s = 0.5 * (
        ((np.roll(rdot, -1, axis=1) - rdot) / delta_s)
        + ((rdot - np.roll(rdot, 1, axis=1)) / delta_s)
    )

    # cross product of x_s and x_st
    vorticity = r_s[0, :, :] * rdot_s[1, :, :] - r_s[1, :, :] * rdot_s[0, :, :]

    return vorticity


def get_mean_curvature(i, delta_s, M, n=1):
    "Get the n-th moment of curvature on the string"
    curvature = get_curvature(i, delta_s)
    moment = np.sum(curvature**n, axis=0) / M
    return moment


def get_mean_signed_curvature(i, delta_s, M, n=1):
    "Get the n-th moment of signed curvature on the string"
    signed_curvature = get_signed_curvature(i, delta_s)
    moment = np.sum(signed_curvature**n, axis=0) / M
    return moment


def get_mean_vorticity(i, delta_s, M, n=1):
    "Get the n-th moment of vorticity on the string"
    vorticity = get_vorticity(i, delta_s)
    moment = np.sum(vorticity**n, axis=0) / M
    return moment


def get_mean_tension(i, M, n=1):
    "Get the n-th moment of tension on the string"
    sigma = np.load(f"sigma_{i}.npy")
    moment = np.sum(sigma**n, axis=0) / M
    return moment


def guess_vorticity(t_0, L, res):
    """
    t is the time to calculate for
    t_0 is the apriori guess for the blowup time
    L is the total string length
    res is the total number of terms for the Fourier series truncation

    output is a nummpy function that takes in a tuple input
    for s and t (in order) produced by sympy.lambdify
    """
    s, t, n = sp.symbols("s t n")
    # there may be a better way to normalize the time and length
    # instead of numerically here
    omega = (
        -2
        # * (sp.cos( sp.pi * t / (2*t_0) ) )**(3/2)
        * (
            sp.sin(2 * sp.pi * (2 * s) / L)
            + sp.Sum(
                (-t / t_0) ** (n - 1) * sp.sin(2 * n * sp.pi * (2 * s) / L), (n, 2, res)
            )
        )
    )
    omega_function = sp.lambdify([s, t], omega, "numpy")

    return omega_function


def get_maximum_curvature(i):
    curvature = np.load(f"curvature_{i}.npy")
    maximum_curvature = curvature.max(axis=0)

    return maximum_curvature


def get_maximum_vorticity(i):
    vorticity = np.load(f"vorticity_{i}.npy")
    maximum_vorticity = np.abs(vorticity).max(axis=0)

    return maximum_vorticity


def get_minimum_tension(i):
    sigma = np.load(f"sigma_{i}.npy")
    minimum_tension = sigma.min(axis=0)

    return minimum_tension


def get_minimum_time_average_tension(i, time):
    """The tension oscillates a lot in the beginning
    of the simulation. Taking a time average from the past
    "time" seconds should smooth it out."""

    sigma = np.load(f"sigma_{i}.npy")
    window_size = int(time / delta_t)
    averaged_sigma = np.vstack(
        [
            convolve(sigma[i, :], np.ones(window_size) / window_size, mode="same")
            for i in range(sigma.shape[0])
        ]
    )

    # minimum_tension = sigma.min(axis=0)
    minimum_tension = averaged_sigma.min(axis=0)

    return minimum_tension


def get_cusp_coordinates(i, processes, N_limit, time_steps_per_frame):
    # In axis 0, the first two numbers are the x and y coordinates, the third the
    # rotation, and the fourth the scale factor all to keep the intersection and
    # and high curvature point fixed in view

    r = np.load(f"r_data_{i}.npy")

    # The problem here is that, later when I index r, I'm instantly out of range.
    # I need to check if other "getters" are dependent on time in such a way
    start_frame = int(
        np.ceil(((i - 1) * N_limit / time_steps_per_frame) * time_steps_per_frame)
    ) % N_limit
    last_frame = (
        # np.max(np.nonzero(np.linalg.norm(r, axis=0)), axis=1)[1] + (i - 1) * N_limit
        np.max(np.nonzero(np.linalg.norm(r, axis=0)), axis=1)[1] 
    )

    cusp_finding_start_time = perf_counter()
    with Pool(processes=processes) as p:
        cusp_coordinates = np.array(
            p.map(
                gen_transformation_parameters,
                [
                    r[:, :, i]
                    for i in range(start_frame, last_frame, time_steps_per_frame)
                ],
            )
        ).T

    print(
        f"Total time for finding the intersections : {perf_counter()-cusp_finding_start_time}"
    )

    # Track the point of highest curvature when there are not self-intersections
    count = 0
    for scale_factor in cusp_coordinates[3, :]:
        if scale_factor == float(1):
            count += 1
        else:
            if count+1 < cusp_coordinates[3, :].size:
                cusp_coordinates[3, :count+1] = cusp_coordinates[3, count+1]
            break
    

    return cusp_coordinates


def set_aspect_ratio_log(plot, aspect_ratio):
    """Proper scaling for square plots on a log-log axis"""
    x_min, x_max = plot.get_xlim()
    y_min, y_max = plot.get_ylim()
    return plot.set_aspect(
        aspect_ratio * (abs(np.log10(x_max / x_min)) / abs(np.log10(y_max / y_min)))
    )


def create_self_similar_plots(
    quantities, space_information, time_information, maximum_curvature
):
    """Returns the Figure and a list of Axes objects"""
    # Unpack list arguments
    delta_s, M, L = space_information
    delta_t, N = time_information
    tension, curvature, vorticity = quantities

    fig = plt.figure(figsize=(6, 15), layout="constrained")
    ax_0 = fig.add_subplot(3, 1, 1, autoscale_on=False)
    ax_1 = fig.add_subplot(3, 1, 2, autoscale_on=False)
    ax_2 = fig.add_subplot(3, 1, 3, autoscale_on=False)

    beta = 3 / 2
    gamma = 2 * beta - 2

    t = np.array(range(N)) * delta_t
    s = np.array(range(M)) * (delta_s / L * 2 * np.pi)

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    T -= 0.02
    blow_up_i = int(T / delta_t)
    tau = T - t[:blow_up_i]  # time until blowup time

    j = M // 4  # blow up element
    width = M // 64  # how many elements to each side of the blow up element is
    # considered to be 'within the vicinity of' of it. M // 64 is the same as
    # L / 64 away or between 3pi/32 and 5pi/32 for L = 2pi

    x_lim = (1e-2, 1e3)

    xi = np.outer(s, tau ** (-beta))
    compensated_tension = tension[:, :blow_up_i] * np.broadcast_to(
        (tau ** (-gamma)), tension[:, :blow_up_i].shape
    )
    compensated_curvature = curvature[:, :blow_up_i] * np.broadcast_to(
        tau**beta, curvature[:, :blow_up_i].shape
    )
    compensated_vorticity = abs(
        vorticity[:, :blow_up_i] * np.broadcast_to(tau, vorticity[:, :blow_up_i].shape)
    )

    # ax_0.scatter(np.ravel(xi)[::1000], np.ravel(compensated_tension)[::1000])

    for i in range(j - width, j + width):
        ax_0.scatter(
            xi[i % M, ::10], compensated_tension[i % M, ::10], s=5, color="blue"
        )  # Tension vs SS

    ax_0.set(
        title=r"Compensated Tension vs $\xi$",
        xlabel=r"$\xi$",
        ylabel=r"$g(\xi)$",
        xscale="log",
        yscale="log",
        xlim=x_lim,
        ylim=(
            compensated_tension.min(),
            min(1e-1, compensated_tension.max()),
        ),
    )
    set_aspect_ratio_log(ax_0, 1)

    # ax_1.scatter(np.ravel(xi)[::1000], np.ravel(compensated_curvature)[::1000])
    for i in range(j - width, j + width):
        ax_1.scatter(
            xi[i % M, ::10], compensated_curvature[i % M, ::10], s=5, color="blue"
        )  # Curvature vs SS
    ax_1.set(
        title=r"Compensated Curvature vs $\xi$",
        xlabel=r"$\xi$",
        ylabel=r"$f'(\xi)$",
        xscale="log",
        yscale="log",
        xlim=x_lim,
        ylim=(max(1e-3, compensated_curvature.min()), compensated_curvature.max()),
    )
    set_aspect_ratio_log(ax_1, 1)

    # ax_2.scatter(np.ravel(xi)[::1000], np.ravel(compensated_vorticity)[::1000])
    for i in range(j - width, j + width):
        ax_2.scatter(
            xi[i % M, ::10], compensated_vorticity[i % M, ::10], s=5, color="blue"
        )  # Vorticity vs SS
    ax_2.set(
        title=r"Compensated Vorticity vs $\xi$",
        xlabel=r"$\xi$",
        ylabel=r"$\beta \xi f'(\xi)$",
        xscale="log",
        yscale="log",
        xlim=x_lim,
        # ylim = (1e-6, compensated_vorticity.max())
        ylim=(max(abs(compensated_vorticity).min(), 1e-2), compensated_vorticity.max()),
    )
    set_aspect_ratio_log(ax_2, 1)

    return fig, [ax_0, ax_1, ax_2]


# Functions for the loop reframing --------------------------------------------


def get_intersection(pos, M):
    # Using pos and M directly instead of delta_s, because this is called from
    # within a function called by multiprocessing.Pool.map and only M can be
    # determined by pos alone

    intersections = []

    for i in range(M):
        x_1 = pos[0, i]
        x_2 = pos[0, (i + 1) % M]
        y_1 = pos[1, i]
        y_2 = pos[1, (i + 1) % M]

        # Start at i+1 but still end at M to not check repeated pairs
        for j in range(i + 1, M):
            u_1 = pos[0, j]
            u_2 = pos[0, (j + 1) % M]
            v_1 = pos[1, j]
            v_2 = pos[1, (j + 1) % M]

            # Get the bounds on the solution
            x_lower_bound = max(min(x_1, x_2), min(u_1, u_2))
            x_upper_bound = min(max(x_1, x_2), max(u_1, u_2))
            y_lower_bound = max(min(y_1, y_2), min(v_1, v_2))
            y_upper_bound = min(max(y_1, y_2), max(v_1, v_2))

            # Solve the system of equations

            # Make a matrix and inhomgeneous term for the system of equations
            # LHS = soe_matrix * soln
            soe_matrix = np.empty((2, 2))
            LHS = np.empty((2,))

            # Set the slopes and check if either of the slopes are too large
            if x_2 - x_1 > 1e-10:
                slope_xy = (y_2 - y_1) / (x_2 - x_1)
                soe_matrix[0, 0] = -slope_xy
                soe_matrix[0, 1] = 1
                LHS[0] = y_1 - slope_xy * x_1
            else:
                slope_xy = (x_2 - x_1) / (y_2 - y_1)
                soe_matrix[0, 0] = 1
                soe_matrix[0, 1] = -slope_xy
                LHS[0] = x_1 - slope_xy * y_1
            if u_2 - u_1 > 1e-10:
                slope_uv = (v_2 - v_1) / (u_2 - u_1)
                soe_matrix[1, 0] = -slope_uv
                soe_matrix[1, 1] = 1
                LHS[1] = v_1 - slope_uv * u_1
            else:
                slope_uv = (u_2 - u_1) / (v_2 - v_1)
                soe_matrix[1, 0] = 1
                soe_matrix[1, 1] = -slope_uv
                LHS[1] = u_1 - slope_uv * v_1

            try:
                intersection_point = np.linalg.solve(soe_matrix, LHS)
                x_sln = intersection_point[0]
                y_sln = intersection_point[1]
            except np.linalg.LinAlgError as err_msg:
                # You will get a singular matrix if you have parallel slopes
                if "Singular matrix" in str(err_msg):
                    # If they're parallel they can't intersect
                    continue
                else:
                    raise

            # Check if the intersection point is on the line segments not the
            # entire extended lines
            in_x_interval = (x_sln > x_lower_bound) and (x_sln < x_upper_bound)
            in_y_interval = (y_sln > y_lower_bound) and (y_sln < y_upper_bound)

            if in_x_interval and in_y_interval:
                intersections.append(np.array([x_sln, y_sln, i, j]))

    return intersections


def gen_transformation_parameters(pos):
    M = pos.shape[1]

    intersection_points = get_intersection(pos, M)

    if intersection_points != []:
        # Try to do it based on the second intersection point, but if there is
        # only one then use the first
        try:
            first_intersection = intersection_points[0]
            x_int, y_int, index_1, index_2 = first_intersection
        except IndexError:
            second_intersection = intersection_points[1]
            x_int, y_int, index_1, index_2 = second_intersection
        index_1 = int(index_1)
        index_2 = int(index_2)
        pos_int = np.array([x_int, y_int])

        if ((index_2 + 2) - (index_1 - 1)) > (((index_1 + 2) - (index_2 - 1)) % M):
            bend_index = int(((index_2 - M) + index_1) / 2) + 1
        else:
            bend_index = int((index_2 + index_1) / 2) + 1

        # sign / order of pos_int and pos_bend is kinda strange
        theta = np.arccos(
            (pos_int[1] - pos[1, bend_index]) / norm(pos[:, bend_index] - pos_int)
        )
        # theta = 0
        new_origin = 0.5 * (pos_int + pos[:, bend_index])

        x_translation = float(new_origin[0])
        y_translation = float(new_origin[1])
        rotation_angle = float(theta)
        scale_factor = float(1 / (3 * norm(pos_int - new_origin)))
    else:
        x_translation = float(pos[0, 3 * M // 4])
        y_translation = float(pos[1, 3 * M // 4])
        rotation_angle = float(0)
        scale_factor = float(1)
        bend_index = 0
        index_1 = 0
        index_2 = 0

    return [
        x_translation,
        y_translation,
        rotation_angle,
        scale_factor,
        # Index at the top of the loop, and the two indeces of
        # self-intersection
        bend_index,
        index_1,
        index_2,
    ]


def get_intersection_guess(pos, M, guess):
    # Using pos and M directly instead of delta_s, because this is called from
    # within a function called by multiprocessing.Pool.map and only M can be
    # determined by pos alone

    intersections = []
    if guess[0] - 3 < 0:
        start_i = 0
        # Don't start behind the first element
    else:
        start_i = guess[0] - 3

    for i in range(start_i, M + start_i):
        x_1 = pos[0, i % M]
        x_2 = pos[0, (i + 1) % M]
        y_1 = pos[1, i % M]
        y_2 = pos[1, (i + 1) % M]

        # Start at i+1 but still end at M to not check repeated pairs
        for j in range(i + 1, M + start_i):
            u_1 = pos[0, j % M]
            u_2 = pos[0, (j + 1) % M]
            v_1 = pos[1, j % M]
            v_2 = pos[1, (j + 1) % M]

            # Get the bounds on the solution
            x_lower_bound = max(min(x_1, x_2), min(u_1, u_2))
            x_upper_bound = min(max(x_1, x_2), max(u_1, u_2))
            y_lower_bound = max(min(y_1, y_2), min(v_1, v_2))
            y_upper_bound = min(max(y_1, y_2), max(v_1, v_2))

            # Solve the system of equations

            # Make a matrix and inhomgeneous term for the system of equations
            # LHS = soe_matrix * soln
            soe_matrix = np.empty((2, 2))
            LHS = np.empty((2,))

            # Set the slopes and check if either of the slopes are too large
            if x_2 - x_1 > 1e-10:
                slope_xy = (y_2 - y_1) / (x_2 - x_1)
                soe_matrix[0, 0] = -slope_xy
                soe_matrix[0, 1] = 1
                LHS[0] = y_1 - slope_xy * x_1
            else:
                slope_xy = (x_2 - x_1) / (y_2 - y_1)
                soe_matrix[0, 0] = 1
                soe_matrix[0, 1] = -slope_xy
                LHS[0] = x_1 - slope_xy * y_1
            if u_2 - u_1 > 1e-10:
                slope_uv = (v_2 - v_1) / (u_2 - u_1)
                soe_matrix[1, 0] = -slope_uv
                soe_matrix[1, 1] = 1
                LHS[1] = v_1 - slope_uv * u_1
            else:
                slope_uv = (u_2 - u_1) / (v_2 - v_1)
                soe_matrix[1, 0] = 1
                soe_matrix[1, 1] = -slope_uv
                LHS[1] = u_1 - slope_uv * v_1

            try:
                intersection_point = np.linalg.solve(soe_matrix, LHS)
                x_sln = intersection_point[0]
                y_sln = intersection_point[1]
            except np.linalg.LinAlgError as err_msg:
                # You will get a singular matrix if you have parallel slopes
                if "Singular matrix" in str(err_msg):
                    # If they're parallel they can't intersect
                    continue
                else:
                    raise

            # Check if the intersection point is on the line segments not the
            # entire extended lines
            in_x_interval = (x_sln > x_lower_bound) and (x_sln < x_upper_bound)
            in_y_interval = (y_sln > y_lower_bound) and (y_sln < y_upper_bound)

            if in_x_interval and in_y_interval:
                intersections.append(np.array([x_sln, y_sln, i, j]))

    return intersections


def gen_transformation_parameters_guess(pos, guess):
    M = pos.shape[1]

    intersection_points = get_intersection_guess(pos, M, guess)

    if intersection_points != []:
        first_intersection = intersection_points[0]
        x_int, y_int, index_1, index_2 = first_intersection
        index_1 = int(index_1)
        index_2 = int(index_2)
        pos_int = np.array([x_int, y_int])

        if ((index_2 + 2) - (index_1 - 1)) > (((index_1 + 2) - (index_2 - 1)) % M):
            bend_index = int(((index_2 - M) + index_1) / 2) + 1
        else:
            bend_index = int((index_2 + index_1) / 2) + 1

        # sign / order of pos_int and pos_bend is kinda strange
        theta = np.arccos(
            (pos_int[1] - pos[1, bend_index]) / norm(pos[:, bend_index] - pos_int)
        )
        # theta = 0
        new_origin = 0.5 * (pos_int + pos[:, bend_index])

        x_translation = float(new_origin[0])
        y_translation = float(new_origin[1])
        rotation_angle = float(theta)
        scale_factor = float(1 / (3 * norm(pos_int - new_origin)))
        guess = (index_1, index_2)
    else:
        x_translation = float(pos[0, 3 * M // 4])
        y_translation = float(pos[1, 3 * M // 4])
        rotation_angle = float(0)
        scale_factor = float(1)
        guess = (0, 0)

    return [x_translation, y_translation, rotation_angle, scale_factor], guess


# Functions to test for valid tensions and positions --------------------------


def run_tension_test(tension, tension_prev, frame, regularizations):
    """Check if tension is negative, inf, or NaN. 0 is good; 1 is bad."""
    # Unpack which regularizations are being done
    do_dissipation, do_elasticity = regularizations

    # Test negative tension
    # if ((tension < 0).any()
    #    and (do_dissipation == False and do_elasticity == False)):
    #    # Negative tension is allowed with friction or elasticity enabled

    #    print(f"Tension matrix: {tension}")
    #    print(f"Problem string elements: {np.where(tension<0)}")
    #    print(f"Frame with negative tension: {frame}")
    #    print("Error: Negative tension")
    #    return 1

    # Test for NaNs and Infinities
    if np.isnan(tension).any():
        print(f"Problem string elements: ")
        print(np.where(np.isnan(tension)))
        print(f"Problem string element values: ")
        # print(tension[np.where(np.isnan(tension))])
        # print(tension_prev)
        print("Above is tension in the frame before the nans")
        print("Error: NaN encountered in tension")
        return 1
    if np.isinf(tension).any():
        print(f"Problem string elements: ")
        print(np.where(np.isinf(tension)))
        print(f"Problem string element values: ")
        # print(tension[np.where(np.isinf(tension))])
        # print(tension_prev)
        print("Above is tension in the frame before the infs")
        print("Error: Infinity encountered in tension")
        return 1

    return 0


def change_directory():
    try:
        cwd = os.getcwd()
        directory = os.path.join(
            cwd, f"data_for_ds_{delta_s/np.pi:.2e}_dt_{delta_t}_N_{N}_nu_{nu:.2e}"
        )
        os.mkdir(directory)
    except FileExistsError:
        pass
    finally:
        os.chdir(directory)
        print(f"Working in {os.getcwd()}")
