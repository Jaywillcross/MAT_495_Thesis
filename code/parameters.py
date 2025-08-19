"""
Program:   Holds all of the parameters for a given run of main.py

*Accompanied by functions.py*


Author:     James Cross
Created:    10/17/2024
Edited:     07/20/2025
"""

# ----------
# Import libraries
import numpy as np
from numpy.linalg import norm
import matplotlib.pyplot as plt

import os
from multiprocessing import cpu_count

from functions import *

number_of_cores = cpu_count() - 1

res = "normed"  # "high_res" , "other"

# ---------------------------SIMULATION PARAMETERS-----------------------------
if res == "normed":
    N = int(150000 / 0.5)
    #N = int(125000 / 0.5)
    delta_t = 0.0002 / 8  # time size

    # Chain, length, grid spacing parameters
    M = int(1000 / 1)  # number of string segments
    L = 1 # 2 * np.pi  # total string length
    delta_s = L / M  # segment size
    grid_information = [delta_s, M]
    s = np.array([i * delta_s / L * 2 * np.pi for i in range(M)])

if res == "normed_low_res":
    N = int(25000 / 0.5)
    delta_t = 0.001 / 8  # time size

    # Chain, length, grid spacing parameters
    M = int(200 / 1)  # number of string segments
    L = 1 # 2 * np.pi  # total string length
    delta_s = L / M  # segment size
    grid_information = [delta_s, M]
    s = np.array([i * delta_s / L * 2 * np.pi for i in range(M)])

if res == "high_res":
    N = 125000
    delta_t = 0.0002  # time size

    # Chain, length, grid spacing parameters
    M = 1000  # number of string segments
    L = 1 # 2 * np.pi  # total string length
    delta_s = L / M  # segment size
    grid_information = [delta_s, M]
    s = np.array([i * delta_s / L * 2 * np.pi for i in range(M)])

if res == "low_res":
    N = 25000
    delta_t = 0.001  # time size

    # Chain, length, grid spacing parameters
    M = 200  # number of string segments
    L = 1 # 2 * np.pi  # total string length
    delta_s = L / M  # segment size
    grid_information = [delta_s, M]
    s = np.array([i * delta_s / L * 2 * np.pi for i in range(M)])

# Regularizations
do_dissipation = False  # x_sst
# nu = 0.5 * (delta_s**2) is the best
# nu = 0.5 * (delta_s**2)
nu = 0  # 1e-7
if do_dissipation == False:
    nu = 0

do_elasticity = False  # x_ssss
epsilon = 0.0005
if do_elasticity == False:
    epsilon = 0

regularizations = [do_dissipation, do_elasticity]
regularization_coefficients = [nu, epsilon]


# -------------------------------LOAD DATA PARAMETERS--------------------------
# Memory calculations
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


# NOTE: memory_limit seems to not entirely scale correctly.
# It could also be using my swap partition without my noticing
memory_limit = 5 * 10**9  # in bytes
N_limit = min(N, memory_limit // (5 * M * 8)) + 1  # in frames
# a solution for a frame is 5 quantities defined for M elements stored as 8 byte floats

vector_array_shape = (2, M, N_limit)
scalar_array_shape = (M, N_limit)
system_scalar_array_shape = N_limit

# --------------------------------MOVIE PARAMETERS-----------------------------
if res == "normed":
    time_steps_per_frame = 40 * 5
if res == "high_res":
    time_steps_per_frame = 40 * 5  # How many time steps go into each animation frame
if res == "normed_low_res":
    time_steps_per_frame = 40 * 2
if res == "low_res":
    time_steps_per_frame = 40 * 2
fps = 15
start_frame = 0
last_frame = 0

# ----------------------------VARIABLE INITIALIZATION--------------------------
r = np.empty(vector_array_shape)  # position
rdot = np.empty(vector_array_shape)  # velocity
sigma = np.empty(scalar_array_shape)  # tension
# sigma[j,i] is the tension between elements
# The grid is staggered from r and rdot

minimum_sigma = np.empty(system_scalar_array_shape)

# --------------------------------INITIAL CONDITIONS---------------------------
# seed = 1000
seed = "Thess"
c = 0.0  # Rotation speed
speed = 1.5  # Scales the harmonics in the Fourier series for velocity
series_length = 5  # Up to which harmonic should the Fourier series for the
# initial velocity go to?
