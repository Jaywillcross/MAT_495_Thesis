import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from functions import *
#from parameters import *

rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

if __name__ == "__main__":
    # Run from location of script relative to the data
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)

    fig, axes = plt.subplots(1, 2, figsize=(6,4), layout="constrained", sharex=True)

    N = 125000
    delta_t = 25 / N

    time = np.linspace(0, N * delta_t, N + 1)

    # use the blow up time of the high_res one
    t_max_curvature = np.argmax( np.load( f"max_curvature_1.npy")) * delta_t

    curvatures = [
            get_signed_curvature(1, delta_s),
            get_curvature(1, delta_s)
            ]
    titles = ["Total Curvature", "Total Absolute Curvature"]
    for axis, curvature, title in zip(axes, curvatures, titles):
        total_curvature = np.sum(curvature, axis=0) * delta_s
        axis.plot(time, total_curvature/np.pi, color="black")
        axis.set_title(title)
        axis.axvline(t_max_curvature, label=r"Blow up time $T$", ls="dotted", color="black")

    axis.yaxis.set_major_formatter(FormatStrFormatter("%g$\pi$"))
    axis.yaxis.set_major_locator(MultipleLocator(base=1.0))

    axis.set_xlabel(r"Time $t$")
    os.chdir(original_path)
    plt.savefig("curvatures.eps", pad_inches=0)
