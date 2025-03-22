import matplotlib.pyplot as plt
from functions import *
from parameters import *

# Purpose is to make "layered" plots distinct from time_series.py
# for curvature, tension, and vorticity

# Each frame time is when in the simulation to grab the frame
frame_times = [0, 17.05 // 4, 17.05 // 2, (3 * 17.04) // 4, 17.05]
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
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6 * scale, 3 * scale),
        subplot_kw=dict(
            # aspect=1,
            box_aspect=1,
        ),
    )
    # load all of the data, plot all of the data
    prev_i = -1
    for i, frame, time in zip(i_list, frames, frame_times):

        if i != prev_i:
            curvature = get_curvature(i, delta_s)
            vorticity = get_vorticity(i, delta_s)
            tension = np.load(f"sigma_{i}.npy")

        axes[0].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            curvature[:, frame],
            alpha=time / frame_times[-1],  # later times are less translucent
            color="black",
        )
        axes[1].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            vorticity[:, frame],
            alpha=time / frame_times[-1],  # later times are less translucent
            color="black",
        )
        axes[2].plot(
            np.linspace(0, L, M),  # arclength parameter, s
            tension[:, frame],
            alpha=time / frame_times[-1],  # later times are less translucent
            color="black",
        )

        prev_i = i

    titles = ["Curvature", "Vorticity", "Tension"]
    for axis, title in zip(axes, titles):
        axis.set_title(
            title,
            fontsize=20,
            fontweight="bold",
        )
        axis.axis("off")

    fig.tight_layout()

    os.chdir(original_path)
    title = "curvature_vorticity_tension.png"
    print(f"Figure saved as {title} ")
    plt.savefig(title, pad_inches=0)
