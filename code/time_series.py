import matplotlib.pyplot as plt
from functions import *
from parameters import *
from matplotlib import rc

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# Each frame time is when in the simulation to grab the frame
first_time = 3.0
last_time = 6.0
frame_times = [
    2.9, # first_time,
    (last_time - first_time) * (1 / 4) + first_time,
    (last_time - first_time) * (2 / 4) + first_time,
    (last_time - first_time) * (3 / 4) + first_time,
    last_time,
]


if __name__ == "__main__":
    # try to change directory, if it fails quit
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)
    # instantiate a figure with as many axes slots as the length of frame_times
    # make the width based on nummber of entries
    fig, axes = plt.subplots(
        1,
        len(frame_times),
        figsize=(2 * len(frame_times), 2),
        subplot_kw=dict(
            # aspect=1,
            box_aspect=1,
        ),
    )
    # load data for one frame, plot it, trash it, load the next
    for time, axis in zip(frame_times, axes):
        frame = int(time // delta_t)
        shifted_frame = frame - int(frame // N_limit) * N_limit
        # counting is ones-based for the data
        r = np.load(f"r_data_{int(1 + frame//N_limit)}.npy")
        axis.plot(r[0, :, shifted_frame], r[1, :, shifted_frame], color="black")
        axis.axis("off")
        axis.set_title(
            f"t={time:.2f}",
            fontsize=20,
            fontweight="bold",
        )

    max_x_boundary = np.max([axis.get_xlim()[1] for axis in axes])
    max_y_boundary = np.max([axis.get_ylim()[1] for axis in axes])
    max_boundary = np.max((max_x_boundary, max_y_boundary))
    for axis in axes:
        axis.set(xlim=(-max_boundary, max_boundary), ylim=(-max_boundary, max_boundary))

    fig.tight_layout()

    title = "time_series.eps"
    print(f"Figure saved as {title} ")
    os.chdir(original_path)
    plt.savefig(
        title,
        pad_inches=0,
    )
