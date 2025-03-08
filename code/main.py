"""
CURRENTLY BROKEN: 
    half the runs load from disk wrong somehow and the other half run even if
    there is alr calcuated data

Program:    Solver for system of ordinary differential equations describing
a finite number of identical masses on a massless, inextensible string. This 
code is meant to simulate the behavior of a uniform, inextensible string which
it does in the limit as the spacing between elements (delta_s) goes to 0.

*Accompanied by functions.py and parameters.py*

This program will generate an mp4 video file of the 
evolution and plot the velocity and velocity_s before and after the correction 
for a given frame specified in functions.py.

Author:     James Cross
Created:    07/23/2024
Edited:     12/21/2024
"""

# ----------
# Import libraries
import cv2
import numpy as np
from numpy.linalg import norm
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.animation import FuncAnimation, FFMpegWriter

# FFMpegWriter is needed for FuncAnimation.save to save a file at all
import random
import sys
from time import perf_counter
from multiprocessing import Pool, Array

from functions import *
from parameters import *

if windows_or_linux == "Windows":
    plt.rcParams["animation.ffmpeg_path"] = (
        "C:\\Users\\cross\\Downloads\\ffmpeg-2024-12-19-git-494c961379-essentials_build\\bin\\ffmpeg.exe"
    )


def load_from_disk(r, rdot, sigma):
    try:
        number_of_saves = 1
        last_frame = -1
        start_frame = 0

        while (last_frame + 1) % N_limit == 0 and last_frame < N - 1:
            r = np.load(f"r_data_{number_of_saves}.npy")
            rdot = np.load(f"rdot_data_{number_of_saves}.npy")
            sigma = np.load(f"sigma_{number_of_saves}.npy")
            last_frame = (
                np.max(np.nonzero(norm(r, axis=0)), axis=1)[1]
                + (number_of_saves - 1) * N_limit
            )

            start_frame = last_frame
            print(
                f"Loaded data from frames {(number_of_saves - 1) * N_limit} to {number_of_saves * N_limit - 1}"
            )
            number_of_saves += 1

        initial_state = np.vstack([r[:, :, 0], rdot[:, :, 0]])
    except OSError:
        state = np.empty((4, M))
        s = np.arange(M) * (delta_s / L * 2 * np.pi)
        if number_of_saves == 1:
            initial_state = set_initial_conditions(seed, c, speed, series_length)

    return start_frame, initial_state, r, rdot, sigma


def set_initial_conditions(seed, c, speed, series_length):
    random.seed(seed)

    initial_position_x = L / (2 * np.pi) * np.cos(s)
    initial_position_y = L / (2 * np.pi) * np.sin(s)

    if seed == "Thess":
        initial_velocity_x = -speed * np.cos(s) + c * np.cos(s)
        initial_velocity_y = +speed * np.sin(s) + c * np.sin(s)
    else:
        odd_coeff_x = np.array([random.uniform(-1, 1) for j in range(series_length)])
        even_coeff_x = np.array([random.uniform(-1, 1) for j in range(series_length)])

        fourier_series_x = gen_fourier_series(odd_coeff_x, even_coeff_x)
        odd_coeff_y = np.array([random.uniform(-1, 1) for j in range(series_length)])
        even_coeff_y = np.array([random.uniform(-1, 1) for j in range(series_length)])
        fourier_series_y = gen_fourier_series(odd_coeff_y, even_coeff_y)

        initial_velocity_x = np.array(
            [speed * fourier_series_x(delta_s * i, L) for i in range(M)]
        )
        initial_velocity_y = np.array(
            [speed * fourier_series_y(delta_s * i, L) for i in range(M)]
        )

    # Correct the initial velocity ------------------------------------------------

    print("Correcting initial velocity (may take a while)")
    initial_state = np.vstack(
        [
            initial_position_x,
            initial_position_y,
            initial_velocity_x,
            initial_velocity_y,
        ]
    )
    # initial_state = expensive_correct_velocity(initial_state, grid_information)

    initial_state = analytical_correct_velocity(initial_state, 
                                                speed,
                                                grid_information)

    return initial_state


# START OF main()
def main(start_frame):
    number_of_saves = start_frame // N_limit
    last_frame = start_frame
    for i in range(start_frame, N):
        # print(f'Start of frame {i} --------------------------------------')
        perf_start_time = perf_counter()

        i_unshifted = i
        i -= N_limit * number_of_saves

        # Define the state with copies for use in functions
        state = np.vstack([r[:, :, i].copy(), rdot[:, :, i].copy()])

        # Unpack the state
        # pos, vel = state
        # pos = state[0:2, :]
        # vel = state[2:4, :]

        # Calculate tension ---------------------------------------------------
        sigma[:, i] = get_tension(
            state, grid_information, regularizations, regularization_coefficients
        )

        minimum_sigma[i] = sigma[:, i].min()

        # Tension Tests -------------------------------------------------------
        if tension_test == True:
            error_code = run_tension_test(
                sigma[:, i].copy(), sigma[:, i - 1].copy(), i, regularizations
            )
            if error_code != 0:
                break

        # Calculate forces ----------------------------------------------------

        # tension force
        force = (
            sigma[:, i] * (np.roll(r[:, :, i], -1, axis=1) - r[:, :, i])
            - np.roll(sigma[:, i], 1) * (r[:, :, i] - np.roll(r[:, :, i], 1, axis=1))
        ) / (delta_s**2)

        # dissipative force
        force += (nu / (delta_s**2)) * (
            np.roll(rdot[:, :, i], -1, axis=1)
            - 2 * rdot[:, :, i]
            + np.roll(rdot[:, :, i], 1, axis=1)
        )

        # Calculate position and velocity -------------------------------------
        if i == N_limit - 1:
            number_of_saves = (i_unshifted + 1) // N_limit

            # Save the data to .npy files
            print("\nSaving data chunk")
            np.save(f"r_data_{number_of_saves}.npy", r)
            np.save(f"rdot_data_{number_of_saves}.npy", rdot)
            np.save(f"sigma_{number_of_saves}.npy", sigma)

            # Advance the state to the start of the array
            r[:, :, 0] = r[:, :, i] + rdot[:, :, i] * delta_t
            rdot[:, :, 0] = rdot[:, :, i] + delta_t * force

            # Wipe the rest of the array
            r[:, :, 1:] = np.zeros_like(r[:, :, 1:])
            rdot[:, :, 1:] = np.zeros_like(rdot[:, :, 1:])
            sigma[:, 1:] = np.zeros_like(sigma[:, 1:])
        else:
            # MODIFY TO USE STATE INSTEAD OF R AND RDOT DIRECTLY
            # Advance the state
            r[:, :, i + 1] = r[:, :, i] + rdot[:, :, i] * delta_t
            rdot[:, :, i + 1] = rdot[:, :, i] + delta_t * force

        # Mark the last frame successfully computed
        last_frame = i_unshifted

        perf_end_time = perf_counter()
        total_time = perf_end_time - perf_start_time

        sys.stdout.flush()
        sys.stdout.write(f"\rSimulation frames: {i+1}/{N} in {total_time:}s")

    number_of_saves += 1
    np.save(f"r_data_{number_of_saves}.npy", r)
    np.save(f"rdot_data_{number_of_saves}.npy", rdot)
    np.save(f"sigma_{number_of_saves}.npy", sigma)

    # Make a new line after the counter
    print()
    return last_frame, number_of_saves


# END OF main()

# Pre-movie calculations ------------------------------------------------------


def pre_movie_calculations():
    print("Doing pre-movie calculations")

    # Calculate time-dependent quantities that are not essential to the evolution
    # efficiently using numpy built-ins

    # calculate the initial_energy
    initial_energy = 1 - get_energy(1, L, 1)[0]
    calculate_passive_variable(
        "energy", get_energy, number_of_saves, N_limit, [L, initial_energy]
    )

    calculate_passive_variable(
        "sigmaxss", get_sigmaxss, number_of_saves, N_limit, [delta_s, ],
    )

    calculate_passive_variable(
        "curvature",
        get_curvature,
        number_of_saves,
        N_limit,
        [
            delta_s,
        ],
    )

    calculate_passive_variable(
        "max_curvature",
        get_maximum_curvature,
        number_of_saves,
        N_limit,
        [],
    )

    calculate_passive_variable(
        "vorticity",
        get_vorticity,
        number_of_saves,
        N_limit,
        [
            delta_s,
        ],
    )

    calculate_passive_variable(
        "max_vorticity",
        get_maximum_vorticity,
        number_of_saves,
        N_limit,
        [],
    )

    calculate_passive_variable(
        "min_tension",
        get_minimum_tension,
        number_of_saves,
        N_limit,
        [],
    )

    calculate_passive_variable(
        "cusp_coordinates",
        get_cusp_coordinates,
        number_of_saves,
        N_limit,
        [
            number_of_cores,
            N_limit,
            time_steps_per_frame,
        ],
    )

    if debug_movie == True:
        input("Pause before creating the movie. Review errors here")

    return


# Movie maker -----------------------------------------------------------------


def movie_maker(last_frame):
    print("Movie is being made")

    fig = plt.figure(figsize=(20, 10))
    fig.suptitle(
        f"Inextensible Chain Simulation (Seed={seed})\n"
        f"L={L:.2f}, M={M}, dt={delta_t}"
    )

    ax0 = fig.add_subplot(2, 3, 1, autoscale_on=False)  # Cusp
    ax1 = fig.add_subplot(2, 3, 2, autoscale_on=False)  # Tension
    # ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Energy
    ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Sigmaxss
    ax3 = fig.add_subplot(2, 3, 4, autoscale_on=False)  # String evolution
    ax4 = fig.add_subplot(2, 3, 5, autoscale_on=False)  # Vorticity
    ax5 = fig.add_subplot(2, 3, 6, autoscale_on=False)  # Curvature

    ax0.set_aspect(1, adjustable="box")

    (line00,) = ax0.plot([], [], "-", lw=2)  # Cusp
    (line01,) = ax1.plot([], [], "-", lw=2)  # Tension
    #(line02,) = ax2.plot([], [], "-", lw=2)  # Energy
    (line02,) = ax2.plot([], [], "-", lw=2)  # Sigmaxss
    (line10,) = ax3.plot([], [], "-", lw=2)  # String evolution
    (line11,) = ax4.plot([], [], "-", lw=2)  # Vorticity
    #(line11_extra, line11) = ax4.plot([], [], "-", 
    #                                  [], [], "r--", 
    #                                  lw=2
    #                                  )  # Vorticity
    # TESTING WITH SLIDERS ---------------------------------------------------- 
    # s = np.array([delta_s * j for j in range(M)])
    # omega = np.load(f"vorticity_{1}.npy")
    # vorticity_guess = guess_vorticity(17.05, L, 100) 
    # FRAME1 = int(input("Frame1 ")) #10000
    # FRAME2 = int(input("Frame2 "))
    # # Frame 1 and 2 pairs that work sort of
    # # 15000, 11500
    # guessed_data_rescaling = 0.44 * omega.max() / vorticity_guess(s, FRAME2*delta_t).max()
    # (line11, line11_extra) = ax4.plot(s, omega[:,FRAME1], "-", 
    #          s, guessed_data_rescaling*vorticity_guess(s, FRAME2*delta_t), "r--", 
    #          lw=2)  # Vorticity

    # ax4.set_xlim(0, s[-1])
    # bound_1 = min(1e10, omega.max())
    # ax4.set_ylim(-bound_1, bound_1)
    # plt.show()

    # quit()
    # TESTING WITH SLIDERS ---------------------------------------------------- 
    (line12,) = ax5.plot([], [], "-", lw=2)  # Curvature

    #vorticity_guess = guess_vorticity(17.05, L, 50) 

    def animate(frame):
        perf_start_time = perf_counter()

        # Set the right position
        pos = r[:, :, frame]
        tension = sigma[:, frame]
        vorticity = omega[:, frame]
        curvature = k[:, frame]
        # sigmaxss = sigmaxss
        # energy = energy
        # cusp coords = cusp coords

        s = np.array([delta_s * j for j in range(M)])
        t = np.array(range(0, frame)) * delta_t

        # Cusp
        ax0.set_title(f"Frame: #{frame}, Time:{frame*delta_t:.2f}")
        line00.set_data(pos[0, :], pos[1, :])  # Cusp
        line10.set_data(pos[0, :], pos[1, :])  # String evolution
        c_frame = int(frame / time_steps_per_frame)

        # Cusp transformation to center, align, and scale
        if windows_or_linux == "Linux":
            cusp_transformation = Affine2D().translate(
                cusp_coordinates[0, c_frame] + 0.5, cusp_coordinates[1, c_frame] + 0.5
            )
            cusp_transformation = cusp_transformation.rotate(
                cusp_coordinates[2, c_frame]
            )
            scale_shift = 0.50
            cusp_transformation = cusp_transformation.translate(
                -scale_shift, -scale_shift
            )
            cusp_transformation = cusp_transformation.scale(
                cusp_coordinates[3, c_frame]
            )
            cusp_transformation = cusp_transformation.translate(
                scale_shift, scale_shift
            )
            line00.set_transform(cusp_transformation + ax0.transData)
        else:
            cusp_transformation = Affine2D().translate(
                cusp_coordinates[0, c_frame], cusp_coordinates[1, c_frame]
            )
            cusp_transformation = cusp_transformation.rotate(
                cusp_coordinates[2, c_frame]
            )
            cusp_transformation = cusp_transformation.translate(0.5, 0.5)
            scale_shift = 0.50
            cusp_transformation = cusp_transformation.translate(
                -scale_shift, -scale_shift
            )
            cusp_transformation = cusp_transformation.scale(
                cusp_coordinates[3, c_frame]
            )
            cusp_transformation = cusp_transformation.translate(
                scale_shift, scale_shift
            )
            line00.set_transform(cusp_transformation + ax0.transData)

        # Evolution
        ax3.set_xlim(-3, 3)
        ax3.set_ylim(-3, 3)
        ax3.axis("equal")
        ax3.set_title(f"Number of elements M: {M}")

        # Tension
        ax1.set_title(f"Tension vs length")
        ax1.set_xlim(0, s[-1])
        line01.set_data(s, tension)  # Tension
        # Keep the midpoint of the max and min centered unless negative tension
        lower_bound = min(0, 2 * (tension.min()))
        upper_bound = 2 * tension.max()
        ax1.set_ylim(lower_bound, upper_bound)

        # Vorticity
        ax4.set_title(f"Vorticity vs length")
        ax4.set_xlim(0, s[-1])
        bound_1 = min(1e10, vorticity.max())
        ax4.set_ylim(-bound_1, bound_1)
        line11.set_data(s, vorticity)
        #line11.set_data(s, np.full(vorticity.shape, 0))
        #guessed_data = vorticity_guess(s, frame*delta_t)
        #guessed_data_rescaling = 0.44 * vorticity.max() / guessed_data.max()
        #line11.set_data(s, guessed_data * guessed_data_rescaling)
        

        # Energy
        # ax2.set_title(f"Energy vs time")
        # ax2.set_xlim(0, last_frame * delta_t)
        # bound_2 = min(2 * energy[0], energy.max())
        # ax2.set_ylim(0, 2 * bound_2)
        # line02.set_data(t, energy[:frame])

        # Sigmaxss
        ax2.set_title(f"Tension times curvature squared")
        ax2.set_xlim(0, s[-1])
        line02.set_data(s, sigmaxss)

        # Curvature
        ax5.set_title(f"Curvature vs length")
        ax5.set_xlim(0, s[-1])
        bound_3 = max(curvature.max(), -curvature.min())
        ax5.set_ylim(0, bound_3)
        line12.set_data(s, curvature)

        perf_end_time = perf_counter()
        total_time = perf_end_time - perf_start_time
        sys.stdout.flush()
        sys.stdout.write(
            f"\rGenerating Movie Frames: {frame}/{last_frame} in {total_time:}s"
        )

        return [line00, line01, line02, line10, line11, line12] #line11_extra, line12]

    # for std.flush() in animate
    print()

    # Make the title
    title_base = f"M={M}_N={last_frame}_dt={delta_t}"
    if c > 0:
        title_base += f"_c={c}"
    if nu > 0:
        title_base += f"_nu={nu}"
    if seed != "Thess":
        title_base += f"_seed={seed}"

    # Make a different movie for each file
    for i in range(1, number_of_saves + 1):
        print(i)
        if not os.path.isfile(f"{title_base}_{i}.mp4"):
            # Make new Figure and Axes objects
            fig = plt.figure(figsize=(20, 10))
            fig.suptitle(
                f"Inextensible Chain Simulation (Seed={seed})\n"
                f"L={L:.2f}, M={M}, dt={delta_t}"
            )

            ax0 = fig.add_subplot(2, 3, 1, autoscale_on=False)  # Cusp
            ax1 = fig.add_subplot(2, 3, 2, autoscale_on=False)  # Tension
            #ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Energy
            ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Sigmaxss
            ax3 = fig.add_subplot(2, 3, 4, autoscale_on=False)  # String evolution
            ax4 = fig.add_subplot(2, 3, 5, autoscale_on=False)  # Vorticity
            ax5 = fig.add_subplot(2, 3, 6, autoscale_on=False)  # Curvature

            ax0.set_aspect(1, adjustable="box")

            (line00,) = ax0.plot([], [], "-", lw=2)  # Cusp
            (line01,) = ax1.plot([], [], "-", lw=2)  # Tension
            #(line02,) = ax2.plot([], [], "-", lw=2)  # Energy
            (line02,) = ax2.plot([], [], "-", lw=2)  # Sigmaxss
            (line10,) = ax3.plot([], [], "-", lw=2)  # String evolution
            (line11,) = ax4.plot([], [], "-", lw=2)  # Vorticity
            (line12,) = ax5.plot([], [], "-", lw=2)  # Curvature

            # Load the correct data
            r = np.load(f"r_data_{i}.npy")
            sigma = np.load(f"sigma_{i}.npy")

            sigmaxss = np.load(f"sigmaxss_{i}.npy")
            # energy = np.load(f"energy_{i}.npy")
            k = np.load(f"curvature_{i}.npy")
            omega = np.load(f"vorticity_{i}.npy")
            cusp_coordinates = np.load(f"cusp_coordinates_{i}.npy")

            start_frame = int(
                np.ceil(
                    ((i - 1) * N_limit / time_steps_per_frame) * time_steps_per_frame
                )
            )
            last_frame = (
                np.max(np.nonzero(np.linalg.norm(r, axis=0))[1]) + (i - 1) * N_limit
            )
            print(last_frame)

            print(range(start_frame, last_frame, time_steps_per_frame))
            ani = FuncAnimation(
                fig,
                animate,
                range(start_frame, last_frame, time_steps_per_frame),
                interval=int(1000 / fps),
                blit=True,
            )

            title = f"{title_base}_{i}.mp4"
            ani.save(title)
        else:
            print(f"Part {i} / {number_of_saves} of the movie already exists.")

    # Combine the movies
    os.chdir("..")
    videos = [
        cv2.VideoCapture(f"{title_base}_{i}.mp4") for i in range(1, number_of_saves + 1)
    ]
    height = int(videos[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(videos[0].get(cv2.CAP_PROP_FRAME_WIDTH))
    writer = cv2.VideoWriter(
        f"{title_base}.mp4",
        cv2.VideoWriter_fourcc(*"avc1"),
        # cv2.VideoWriter_fourcc(*"h264"),
        fps,
        (width, height),  # fps
    )  # resolution

    for i in range(0, number_of_saves):
        have_more_frame = True
        while have_more_frame:
            have_more_frame, frame = videos[i].read()
            writer.write(frame)
        videos[i].release()

    writer.release()
    cv2.destroyAllWindows()

    print(f"\nMovie saved as {title_base}.mp4")

    return


if __name__ == "__main__":
    change_directory()
    start_frame, initial_state, r, rdot, sigma = load_from_disk(r, rdot, sigma)
    r[:, :, 0] = initial_state[0:2, :]
    rdot[:, :, 0] = initial_state[2:4, :]
    last_frame, number_of_saves = main(start_frame)

    if debug_pre_movie == True:
        input("Pause before pre-movie calculations. Review errors here")

    pre_movie_calculations()
    movie_maker(last_frame)
