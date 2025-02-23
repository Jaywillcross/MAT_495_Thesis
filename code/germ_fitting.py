import matplotlib.pyplot as plt
from functions import *
from parameters import *

# Purpose is to try to fit the curve to the germ (t^2, t^3 + mu t)

# load data and cusp coordinates
# grab the same iteration scheme as in main
# make the germ function
# convert from arclength to t parametrization
# fit
# 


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
        figsize=(6*scale, 3*scale),
        subplot_kw=dict(
            # aspect=1,
            box_aspect=1,
        ),
    )

    fig.tight_layout()

    os.chdir(original_path)
    title = "curvature_vorticity_tension.png"
    print(f"Figure saved as {title} ")
    plt.savefig(title, pad_inches=0)
