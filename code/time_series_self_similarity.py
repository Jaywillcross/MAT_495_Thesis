import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from functions import *
from parameters import *
from matplotlib import rc

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# If you're getting index errors on cusp_coordinates, that's because they depend on
# the time_steps_per_frame, which the filename does not check
# to debug, print the shape of cusp_coordinate[0,:] and print the c_frames

# Each frame time is when in the simulation to grab the frame
# First intersect 8.76, Blowup 17.05
first_time = 1.5
last_time = 2.90  # 16.0
frame_times = [
    first_time,
    (last_time - first_time) * (1 / 4) + first_time,
    (last_time - first_time) * (2 / 4) + first_time,
    (last_time - first_time) * (3 / 4) + first_time,
    2.8 #last_time,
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
        # shifted_frame = int( (time - frame_times[0]) // delta_t)
        shifted_frame = int(time // delta_t)
        c_frame = int(shifted_frame / time_steps_per_frame)
        # counting is ones-based for the data
        r = np.load(f"r_data_{int(1 + frame//N_limit)}.npy")
        cusp_coordinates = np.load(f"cusp_coordinates_{int(1 + frame//N_limit)}.npy")
        (line,) = axis.plot(
            r[0, :, frame],
            r[1, :, frame],
            color="black",
        )

        cusp_transformation = Affine2D().translate(
            cusp_coordinates[0, c_frame], cusp_coordinates[1, c_frame]
        )
        cusp_transformation = cusp_transformation.rotate(cusp_coordinates[2, c_frame])
        cusp_transformation = cusp_transformation.translate(0.5, 0.5)
        scale_shift = 0.50
        cusp_transformation = cusp_transformation.translate(-scale_shift, -scale_shift)
        cusp_transformation = cusp_transformation.scale(
            cusp_coordinates[3, c_frame] / 2
            # 3 * cusp_coordinates[3, c_frame]
        )
        #cusp_transformation = cusp_transformation.translate(scale_shift, scale_shift)
        # ^ this command is in the main.py script, but it should not be here because 
        # we set all the frames to be centered on (0,0) with the max_x_boundary stuff 
        # below
        line.set_transform(cusp_transformation + axis.transData)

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

    title = "time_series_self_similarity.eps"
    print(f"Figure saved as {title} ")
    os.chdir(original_path)
    plt.savefig(
        title,
        pad_inches=0,
    )
