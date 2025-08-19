import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from matplotlib import rc
from functions import *
from parameters import *

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# Purpose is to make "layered" plots distinct from time_series.py
# for curvature, tension, and vorticity

# Each frame time is when in the simulation to grab the frame
first_time = 0.0 
last_time = 3.0
frame_times = [
    first_time,
    (last_time - first_time) * (1 / 4) + first_time,
    (last_time - first_time) * (2 / 4) + first_time,
    (last_time - first_time) * (3 / 4) + first_time,
    2.9 #last_time,
]
#frame_times = [8, 10.5, 13, 15.5, 18]
frames = [int(time // delta_t) for time in frame_times]
i_list = [int(1 + frame // N_limit) for frame in frames]


if __name__ == "__main__":
    # try to change directory, if it fails quit
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)
    # make a figure with 3 pltos for tension, vorticity, and curvature
    scale = 2

    plot_grid = GridSpec(2, 4)
    plot_grid.update(wspace=0.5)  # ??

    size = 9
    fig = plt.figure(figsize=(9, 9), layout="constrained")
    ax1 = fig.add_subplot(plot_grid[0, :2], box_aspect=1)
    ax2 = fig.add_subplot(plot_grid[0, 2:], box_aspect=1)
    ax3 = fig.add_subplot(plot_grid[1, 1:3], box_aspect=1)
    axes = [ax1, ax2, ax3]

    # fig, axes = plt.subplots(
    #     3,
    #     1,
    #     figsize=(2 * scale, 6 * scale),
    #     subplot_kw=dict(
    #         # aspect=1,
    #         box_aspect=1,
    #     ),
    # )

    # draw a y=0 line since axes will be removed
    for axis in axes:
        axis.plot(
            np.linspace(0, L, M),
            #np.linspace(0, L, M) / np.pi,
            np.zeros((M,)),
            color="black",
            linestyle="dashed",
            # see below why / np.pi
        )

    # load all of the data, plot all of the data
    prev_i = -1
    for i, frame, time in zip(i_list, frames, frame_times):

        if i != prev_i:
            curvature = get_signed_curvature(i, delta_s)
            vorticity = get_vorticity(i, delta_s)
            tension = np.load(f"sigma_{i}.npy")

        # for each of these /np.pi the arc length so the labels come out
        # right
        axes[0].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            #np.linspace(0, L, M) / np.pi,  # arclength parameter, s
            curvature[:, frame],
            color=mpl.colormaps["Greys"]((time / frame_times[-1]) ** 2),
        )
        axes[1].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            #np.linspace(0, L, M) / np.pi,  # arclength parameter, s
            vorticity[:, frame],
            color=mpl.colormaps["Greys"]((time / frame_times[-1]) ** 2),
        )
        axes[2].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            #np.linspace(0, L, M) / np.pi,  # arclength parameter, s
            tension[:, frame],
            color=mpl.colormaps["Greys"]((time / frame_times[-1]) ** 2),
        )

        prev_i = i

    titles = ["Curvature", "Vorticity", "Tension"]
    ylabels = [r"$\kappa$", r"$\omega$", r"$\sigma$"]
    for axis, title, ylabel in zip(axes, titles, ylabels):
        axis.set_title(
            title,
            fontsize=20,
            fontweight="bold",
        )
        #axis.xaxis.set_major_formatter(FormatStrFormatter("%g$\pi$"))
        #axis.xaxis.set_major_locator(MultipleLocator(base=0.5))
        axis.set_xlabel(r"Arc length $s$")
        axis.set_ylabel(ylabel)

    axes[0].set_ylim(-10, 50)
    axes[1].set_ylim(-2.25, 2.25)
    axes[2].set_ylim(0, 0.005)

    fig.tight_layout()

    os.chdir(original_path)
    title = "time_series_curvature_vorticity_tension.eps"
    print(f"Figure saved as {title} ")
    plt.savefig(title, pad_inches=0)
