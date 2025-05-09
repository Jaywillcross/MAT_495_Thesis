import numpy as np
import matplotlib.pyplot as plt
from functions import *
from parameters import *

if __name__ == "__main__":
    try:
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)

    fig = plt.figure(figsize=(6, 4),layout="constrained")
    axis = fig.add_subplot()

    time = np.arange(0, N+1) * delta_t
    energy = np.load(f"energy_1.npy")
    t_max_curvature = np.argmax(np.load(f"max_curvature_1.npy")) * delta_t
    axis.plot(time, energy, color="black")
    axis.axvline(t_max_curvature, label=r"Blow up time $T$", ls="dashed", color="black")
    axis.set_ylabel(r"Change in energy $\Delta E$")
    axis.set_xlabel(r"Time $t$")
    axis.set_title("Change in energy over time from initial conditions")
    axis.legend()
    plt.savefig("energy_conservation.eps", pad_inches=0)
