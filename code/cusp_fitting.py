import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from scipy.optimize import curve_fit
from functions import *
from parameters import *

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# Objective is to fit the curve

if __name__ == "__main__":
    # try to change directory, if it fails quit
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)

    # Load in data
    i = 1
    r = np.load(f"r_data_{i}.npy")  # Positional data
    cusp_coordinates = np.load(f"cusp_coordinates_{i}.npy")
    # Cusp coordinate data
    # First dimension of the array indicates x,y,theta,lambda
    # Second dimension is time

    # Identify time of intersection
    interval = time_steps_per_frame
    last_frame = round(get_maximum_curvature(i).argmax() // interval) * interval
    start_frame = (
        # make an array indexing the animation frames,
        # remove all elements where the scale factor isnt 1
        # grab the first animation frame where it isnt 1
        # multiply by the interval to get simulation frames
        np.arange(0, last_frame, interval)[
            cusp_coordinates[3, : last_frame // interval] != 1
        ][0]
    )

    start_end_slice = slice(start_frame, last_frame, interval)
    cusp_start_end_slice = slice(start_frame // interval, last_frame // interval)

    # Transform the data

    # keep only the r's and cusp frames associated with frames
    r = r[:, :, start_end_slice]
    cusp_coordinates = cusp_coordinates[:, cusp_start_end_slice]

    # Translate the data
    r = r - np.broadcast_to(
        np.reshape(
            # whats being reshaped
            cusp_coordinates[0:2, :],
            # I'm reshaping (a,b) into (a,1,b)
            (cusp_coordinates[0:2, :].shape[0], 1, cusp_coordinates[0:2, :].shape[1]),
        ),
        r.shape,
    )

    # Rotate the data
    r[0, :, :] = r[0, :, :] * np.broadcast_to(
        np.cos(cusp_coordinates[2, :]), r[0, :, :].shape
    ) - r[1, :, :] * np.broadcast_to(np.sin(cusp_coordinates[2, :]), r[1, :, :].shape)

    r[1, :, :] = r[0, :, :] * np.broadcast_to(
        np.sin(cusp_coordinates[2, :]), r[0, :, :].shape
    ) + r[1, :, :] * np.broadcast_to(np.cos(cusp_coordinates[2, :]), r[1, :, :].shape)

    # Scale the data
    r = r * np.broadcast_to(cusp_coordinates[3, :], r.shape)
    # Ok so yes we rescale data here but we multiply C (fitted_params[:,0])
    # back by them because otherwise
    # the fitting tool can't handle changing so drastically

    # Loop through the frames
    fitted_parameters = np.empty((r.shape[2], 2))
    fitted_std = np.empty((r.shape[2], 2))
    guess = (0.05, 0.3)
    for frame in range(r.shape[2]):
        bend_index = int(cusp_coordinates[4, frame])

        x_mask = np.logical_and(
            (-0.5 < r[0, bend_index:, frame]), (r[0, bend_index:, frame] < 0.5)
        )
        y_mask = np.logical_and(
            (-0.5 < r[1, bend_index:, frame]), (r[1, bend_index:, frame] < 0.5)
        )
        s_mask = np.logical_and(x_mask, y_mask)

        # The functional form is most generally:
        # y = ct^2, x = at^3 + bt
        # If I want x as a function of y, with
        # fixed self-intersection at y = -1/3,
        # then c = 1/3 and b = -a

        # the function depends on tau
        tau = (r.shape[2] - frame + 1) * interval * delta_t
        beta = 1.5  # a priori chosen based on earlier analysis

        def implicit_function(y, C, mu):
            x = C * tau**beta * (np.power(y + 1 / 3, 1.5) + mu * np.sqrt(y + 1 / 3))
            return x

        popt, pcov = curve_fit(
            f=implicit_function,
            xdata=r[1, bend_index:, frame][s_mask],  # Recall x(y), so
            ydata=r[0, bend_index:, frame][s_mask],
            p0=guess,
        )
        guess = popt
        fitted_parameters[frame, :] = popt
        fitted_std[frame, :] = np.sqrt(np.diag(pcov))

        # change 0 to something to see what the fit looks like by eye
        if tau < 0:
            plt.plot(r[0, bend_index:, frame][s_mask], r[1, bend_index:, frame][s_mask])

            x_mask_plot = np.logical_and(
                (-0.5 < r[0, :, frame]), (r[0, :, frame] < 0.5)
            )
            y_mask_plot = np.logical_and(
                (-0.5 < r[1, :, frame]), (r[1, :, frame] < 0.5)
            )
            s_mask_plot = np.logical_and(x_mask_plot, y_mask_plot)

            plt.plot(r[0, :, frame][s_mask_plot], r[1, :, frame][s_mask_plot])
            yspace = np.linspace(-1, 1, 1000)
            plt.plot(
                implicit_function(yspace, popt[0], popt[1]),
                yspace,
            )
            plt.xlim(-0.5, 0.5)
            plt.ylim(-0.5, 0.5)
            plt.title(
                f"Time {(frame*interval+start_frame)*delta_t:.2f}, tau={(r.shape[2]-frame)*interval*delta_t:.2f}"
            )
            print(popt)
            plt.show()

    fig, axes = plt.subplots(2, figsize=(6, 3), sharex=True, layout="constrained")

    # Recale the curves were set to one scale for fitting, so this scales them back up.
    fitted_parameters[:, 0] = fitted_parameters[:, 0] / cusp_coordinates[3, :]

    # Chop off the first 8.0 and last 1.0 seconds because that's before the loops shows
    # and after loss of resolution.
    start_index = int(8 / (interval * delta_t))
    end_index = int(1 / (interval * delta_t))
    fitted_parameters = fitted_parameters[-start_index:-end_index:1, :]
    tau_space = (
        np.arange(fitted_parameters.shape[0] + end_index, end_index, -1)
        * interval
        * delta_t
    )

    # fit horizontal lines to the function
    fitted_lines = np.empty(shape=(2, 2))

    def line(x, a):
        return a

    popt = curve_fit(f=line, xdata=tau_space, ydata=fitted_parameters[:, 0], p0=[-0.3])
    fitted_lines[0, 0] = popt[0]
    fitted_lines[1, 0] = popt[1]

    popt = curve_fit(f=line, xdata=tau_space, ydata=fitted_parameters[:, 1], p0=[-0.66])
    fitted_lines[0, 1] = popt[0]
    fitted_lines[1, 1] = popt[1]

    axes[0].plot(tau_space, fitted_parameters[:, 0], color="black")
    axes[0].set_title(r"Fitted $C$ vs. $\tau$ ")
    axes[0].axhline(y=fitted_lines[0, 0], ls="dashed", color="black", label=f"$y={fitted_lines[0, 0]:.3f}$")
    axes[0].legend()

    axes[1].plot(tau_space, fitted_parameters[:, 1], color="black")
    axes[1].set_title(r"Fitted $\mu$ vs. $\tau$ ")
    axes[1].set_xlabel(r"$\tau$")
    axes[1].axhline(y=fitted_lines[0, 1], ls="dashed", color="black", label=f"$y={fitted_lines[0, 1]:.3f}$")
    axes[1].legend()

    title = "uniform_scaling_fits.eps"
    os.chdir(original_path)
    plt.savefig(title, pad_inches=0)
    print(f"{np.sqrt(fitted_lines[1, 0])}")
    print(f"{np.sqrt(fitted_lines[1, 1])}")
    print(f"Figure saved as {title} ")
