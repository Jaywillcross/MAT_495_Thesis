"""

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
Edited:     07/20/2025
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

from functions import *
from parameters import *



def load_from_disk():
    try:
        number_of_saves = 1
        last_frame = -1
        start_frame = 0

        while (last_frame + 1) % N_limit == 0 and last_frame < N - 1:  # why is this -1?
            r = np.load(f"r_data_{number_of_saves}.npy")
            rdot = np.load(f"rdot_data_{number_of_saves}.npy")
            sigma = np.load(f"sigma_{number_of_saves}.npy")
            last_frame = (
                np.max(np.nonzero(norm(r, axis=0)), axis=1)[1]
                + (number_of_saves - 1) * N_limit
            )

            start_frame = last_frame
            print(
                f"Loaded data from frames {(number_of_saves - 1) * N_limit} to {number_of_saves * (N_limit - 1)}"
            )
            number_of_saves += 1

        initial_state = np.vstack([r[:, :, 0], rdot[:, :, 0]])
    except OSError:

        # Set position and velocity
        if number_of_saves == 1:
            initial_state = set_initial_conditions(seed, c, speed, series_length)

        # Initialize the tension
        # N+1 so it has the same shape as r and rdot, which
        # need the extra dimension so trying to evolve them on the
        # last frame doesn't break
        r = np.empty((2, M, N_limit))
        rdot = np.empty((2, M, N_limit))
        sigma = np.empty((M, N_limit))
        # sigma[j,i] is the tension between elements
        # The grid is staggered from r and rdot

    # start_frame signals what frame the simulation was saved on,
    # this can be in the middle of a block, so the state, r, rdot
    # and sigma from the previous frames in that block may be needed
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

    initial_state = analytical_correct_velocity(initial_state, speed, grid_information)

    return initial_state


# START OF main()
def main(
    start_frame,
    initial_state,
    r,
    rdot,
    sigma,
):
    number_of_saves = start_frame // (N_limit - 1)
    # N_limit-1 because start frame tracks index (0-based)
    # but N_limit tracks size, (1-based)

    # last frame successfully calculated
    last_frame = start_frame

    # Unpack the initial state
    r[:, :, 0] = initial_state[0:2, :]
    rdot[:, :, 0] = initial_state[2:4, :]

    # This if is necessary to also contain the behavior for a break in the loop
    # by tension_test. If I tried leaving this then, the number of saves
    # counter will update for empty loops (i.e. all the data exits already)
    # and data that doesnt exist will tried to be saved.
    # If I tried using a for...else construct to have it only happend when the
    # loop finished, then it would get bypassed by break, which is not intended,
    # as I want the problematic data saved for checking.
    if start_frame != N:
        for i in range(start_frame, N):
            # print(f'Start of frame {i} --------------------------------------')
            perf_start_time = perf_counter()

            # unshifted i tacks where in the overall calculation we are
            # i tracks where in the variable arrays, which are smaller than
            # the calculation
            i_unshifted = i
            i -= N_limit * number_of_saves

            # Define the state with copies for use in functions
            state = np.vstack([r[:, :, i].copy(), rdot[:, :, i].copy()])

            # Calculate tension ---------------------------------------------------
            sigma[:, i] = get_tension(
                state, grid_information, regularizations, regularization_coefficients
            )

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
                - np.roll(sigma[:, i], 1)
                * (r[:, :, i] - np.roll(r[:, :, i], 1, axis=1))
            ) / (delta_s**2)

            # dissipative force
            force += (nu / (delta_s**2)) * (
                np.roll(rdot[:, :, i], -1, axis=1)
                - 2 * rdot[:, :, i]
                + np.roll(rdot[:, :, i], 1, axis=1)
            )

            # Calculate position and velocity -------------------------------------
            if i == N_limit - 1:  # -1 here to save on the last frame
                number_of_saves = (i_unshifted + 1) // N_limit

                # Save the data to .npy files
                print("\nSaving data chunk")
                np.save(f"r_data_{number_of_saves}.npy", r)
                np.save(f"rdot_data_{number_of_saves}.npy", rdot)
                np.save(f"sigma_{number_of_saves}.npy", sigma)

                # Advance the state to the start of the array
                r[:, :, 0] = r[:, :, i] + rdot[:, :, i] * delta_t
                rdot[:, :, 0] = rdot[:, :, i] + delta_t * force
                # tension not included because it will be calculated

                # Wipe the rest of the array
                r[:, :, 1:] = np.zeros_like(r[:, :, 1:])
                rdot[:, :, 1:] = np.zeros_like(rdot[:, :, 1:])
                sigma[:, 1:] = np.zeros_like(sigma[:, 1:])
            else:
                # Advance the state
                # Explicit Euler scheme
                r[:, :, i + 1] = r[:, :, i] + rdot[:, :, i] * delta_t
                rdot[:, :, i + 1] = rdot[:, :, i] + delta_t * force

            # Mark the last frame successfully computed
            last_frame = i_unshifted

            perf_end_time = perf_counter()
            total_time = perf_end_time - perf_start_time

            sys.stdout.flush()
            sys.stdout.write(f"\rSimulation frames: {i_unshifted+1} * N_limit}/{N} in {total_time:}s")

        number_of_saves += 1
        np.save(f"r_data_{number_of_saves}.npy", r)
        np.save(f"rdot_data_{number_of_saves}.npy", rdot)
        np.save(f"sigma_{number_of_saves}.npy", sigma)
    else:
        last_frame -= 1
        # Completely full saved data has size 1 larger than N to compensate
        # for saving the last frame. This makes the last_frame 1 larger than
        # what gets plotted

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
    initial_energy = get_energy(1, L, 1)[0] + 1
    labels = [
        "energy",
        "sigmaxss",
        "signed_curvature",
        "curvature",
        "max_curvature",
        "vorticity",
        "max_vorticity",
        "min_tension",
        "min_tension_avg",
        "mean_curvature",
        "mean_vorticity",
        "mean_tension",
        "mean_signed_curvature",
        "mmt_2_curvature",
        "mmt_2_vorticity",
        "mmt_2_tension",
        "mmt_3_curvature",
        "mmt_3_vorticity",
        "mmt_3_tension",
        "cusp_coordinates",
    ]
    functions = [
        get_energy,
        get_sigmaxss,
        get_signed_curvature,
        get_curvature,
        get_maximum_curvature,
        get_vorticity,
        get_maximum_vorticity,
        get_minimum_tension,
        get_minimum_time_average_tension,
        get_mean_curvature,
        get_mean_vorticity,
        get_mean_tension,
        get_mean_signed_curvature,
        get_mean_curvature,
        get_mean_vorticity,
        get_mean_tension,
        get_mean_curvature,
        get_mean_vorticity,
        get_mean_tension,
        get_cusp_coordinates,
    ]
    arguments = [
        [
            L,
            initial_energy,
        ],
        [delta_s],
        [delta_s],
        [delta_s],
        [],
        [delta_s],
        [],
        [],
        [delta_t * 10],
        [delta_s, M, 1],
        [delta_s, M, 1],
        [M, 1],
        [delta_s, M, 1],
        [delta_s, M, 2],
        [delta_s, M, 2],
        [M, 2],
        [delta_s, M, 3],
        [delta_s, M, 3],
        [M, 3],
        [
            number_of_cores,
            N_limit,
            time_steps_per_frame,
        ],
    ]
    zipped_arguments = zip(labels, functions, arguments)
    for label, function, argument in zipped_arguments:
        calculate_passive_variable(
            label,
            function,
            number_of_saves,
            N_limit,
            argument,
        )

    if debug_movie == True:
        input("Pause before creating the movie. Review errors here")

    return


# Movie maker -----------------------------------------------------------------


def movie_maker(last_frame):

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

        s = np.arange(0, M) * delta_s
        t = np.arange(0, frame + (i-1) * N_limit) * delta_t

        # Cusp
        ax0.set_title(f"Frame: #{(i-1) * N_limit + frame}, Time:{((i-1) * N_limit + frame)*delta_t:.2f}")
        ax0.axes.xaxis.set_visible(False)
        ax0.axes.yaxis.set_visible(False)
        line00.set_data(pos[0, :], pos[1, :])  # Cusp
        line10.set_data(pos[0, :], pos[1, :])  # String evolution
        point10.set_data(
            [
                pos[0, M // 2],
            ],
            [
                pos[1, M // 2],
            ],
        )
        c_frame = int(frame / time_steps_per_frame)  # movie frame for
        # handling cusp coordinates skipping simulation frames

        # Cusp transformation to center, align, and scale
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
        ax3.set_xlim(-L/2, L/2)
        ax3.set_ylim(-L/2, L/2)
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

        # Energy
        ax2.set_title(f"Energy vs time")
        ax2.set_xlim(0, N * delta_t)
        bound_2 = min(2 * energy[0], energy.max())
        ax2.set_ylim(0, 2 * bound_2)
        print(t.shape)
        line02.set_data(t, energy[:frame + (i-1) * N_limit])

        # Sigmaxss
        # ax2.set_title(f"Tension times curvature squared")
        # ax2.set_xlim(0, s[-1])
        # line02.set_data(s, sigmaxss)

        # Curvature
        ax5.set_title(f"Curvature vs length")
        ax5.set_xlim(0, s[-1])
        bound_3 = max(curvature.max(), -curvature.min())
        # ax5.set_ylim(0, bound_3)
        ax5.set_ylim(curvature.min(), bound_3)
        line12.set_data(s, curvature)

        perf_end_time = perf_counter()
        total_time = perf_end_time - perf_start_time
        sys.stdout.flush()
        sys.stdout.write(
            f"\rGenerating Movie Frames: {frame}/{last_frame} in {total_time:}s"
        )

        return [
            line00,
            line01,
            line02,
            line10,
            point10,
            line11,
            line12,
        ]  # line11_extra, line12]

    print("Movie is being made")

    # for std.flush() in animate
    print()

    # Make the file name
    title_base = f"M={M}_N={last_frame}_dt={delta_t}"
    if c > 0:
        title_base += f"_c={c}"
    if nu > 0:
        title_base += f"_nu={nu}"
    if seed != "Thess":
        title_base += f"_seed={seed}"

    # Make a different movie for each file
    # +1 because if there's only 1 save the range is empty
    for i in range(1, number_of_saves + 1):
        print(f"\nMaking movie for save {i}/{number_of_saves}")
        if not os.path.isfile(f"{title_base}_{i}.mp4"):
            # Make new Figure and Axes objects
            fig = plt.figure(figsize=(20, 10))
            fig.suptitle(
                f"Inextensible Chain Simulation (Seed={seed})\n"
                f"L={L:.2f}, M={M}, dt={delta_t}"
            )

            ax0 = fig.add_subplot(2, 3, 1, autoscale_on=False)  # Cusp
            ax1 = fig.add_subplot(2, 3, 2, autoscale_on=False)  # Tension
            ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Energy
            # ax2 = fig.add_subplot(2, 3, 3, autoscale_on=False)  # Sigmaxss
            ax3 = fig.add_subplot(2, 3, 4, autoscale_on=False)  # String evolution
            ax4 = fig.add_subplot(2, 3, 5, autoscale_on=False)  # Vorticity
            ax5 = fig.add_subplot(2, 3, 6, autoscale_on=False)  # Curvature

            ax0.set_aspect(1, adjustable="box")

            (line00,) = ax0.plot([], [], "-", lw=2)  # Cusp
            (line01,) = ax1.plot([], [], "-", lw=2)  # Tension
            (line02,) = ax2.plot([], [], "-", lw=2)  # Energy
            # (line02,) = ax2.plot([], [], "-", lw=2)  # Sigmaxss
            (line10,) = ax3.plot([], [], "-", lw=2)  # String evolution
            (point10,) = ax3.plot([], [], "o")  # marking points
            (line11,) = ax4.plot([], [], "-", lw=2)  # Vorticity
            (line12,) = ax5.plot([], [], "-", lw=2)  # Curvature

            # Load the correct data
            r = np.load(f"r_data_{i}.npy")
            sigma = np.load(f"sigma_{i}.npy")
            # sigmaxss = np.load(f"sigmaxss_{i}.npy")
            energy = np.concatenate([np.load(f"energy_{i}.npy") for i in range(1, 1+int(N/(N_limit-1)))])
            # print(N)
            # print(N_limit-1)
            # print(range(1, 1+int(N/(N_limit-1))))
            # print(energy.shape)
            # quit()
            # make a combined energy function here, dont forget to rescale subsequent
            # energy chunks to the initial energy chunk
            # k = np.load(f"curvature_{i}.npy")
            k = np.load(f"signed_curvature_{i}.npy")
            omega = np.load(f"vorticity_{i}.npy")
            cusp_coordinates = np.load(f"cusp_coordinates_{i}.npy")

            # Normalize vorticity, tension, and curvature by initial maxes
            sigma = sigma/np.max(np.abs(sigma[:,0]))
            omega = omega/np.max(np.abs(omega[:,0]))
            k = k/np.max(np.abs(k[:,0]))
            #energy = energy/np.max(np.abs(energy[0])) 
            # energy is not included because its really difference from initial energy


            start_frame = int(
                np.ceil(
                    ((i - 1) * N_limit / time_steps_per_frame) * time_steps_per_frame
                )
            ) % N_limit
            last_frame = (
                #np.max(np.nonzero(np.linalg.norm(r, axis=0))[1]) + (i - 1) * N_limit
                np.max(np.nonzero(np.linalg.norm(r, axis=0))[1])
                # ok this is wrong uighhhh
            )
            print(f"The last frame of the {i}-th save is {last_frame+1} out of a possible {N_limit-1} frames")

            print(
                f"""The animation start frame, final frame, and simulation/movie 
                  frame ratio is 
                  {range(start_frame, last_frame, time_steps_per_frame)}"""
            )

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
    videos = [
        cv2.VideoCapture(f"{title_base}_{i}.mp4") for i in range(1, number_of_saves + 1)
    ]

    os.chdir("..")
    if not os.path.isfile(f"{title_base}.mp4"):
        print(f"Combining {len(videos)} saves")

        height = int(videos[0].get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(videos[0].get(cv2.CAP_PROP_FRAME_WIDTH))
        writer = cv2.VideoWriter(
            f"{title_base}.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            # cv2.VideoWriter_fourcc(*"avc1"),
            # cv2.VideoWriter_fourcc(*"h264"),
            fps,                # fps
            (width, height),    # resolution
        )  

        have_more_frame = True
        for i in range(0, number_of_saves):
            while have_more_frame:
                have_more_frame, frame = videos[i].read()
                writer.write(frame)
            print(f"Added video {i+1}/{number_of_saves}.")
            videos[i].release()
            have_more_frame = True

        writer.release()
        cv2.destroyAllWindows()

        print(f"\nMovie saved as {title_base}.mp4")
    else:
        print("Combined movie already exists.")
        print("If you're trying to regenerate the movie, remove or rename the existing one.")

    return


if __name__ == "__main__":
    change_directory()
    (
        start_frame,
        initial_state,
        r,
        rdot,
        sigma,
    ) = load_from_disk()
    last_frame, number_of_saves = main(
        start_frame,
        initial_state,
        r,
        rdot,
        sigma,
    )

    if debug_pre_movie == True:
        input("Pause before pre-movie calculations. Review errors here")

    pre_movie_calculations()
    movie_maker(last_frame)
