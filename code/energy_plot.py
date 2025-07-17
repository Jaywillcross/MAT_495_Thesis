import numpy as np
import matplotlib.pyplot as plt
from functions import *
from matplotlib import rc

# from parameters import *
rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

if __name__ == "__main__":
    # Run from location of script relative to the data

    fig = plt.figure(figsize=(6, 4), layout="constrained")
    axis = fig.add_subplot()

    N_1000 = 125000
    N_200 = 25000
    delta_t_1000 = 25 / N_1000
    delta_t_200 = 25 / N_200

    time_1000 = np.arange(0, N_1000 + 1) * delta_t_1000
    time_200 = np.arange(0, N_200 + 1) * delta_t_200

    # use the blow up time of the high_res one
    t_max_curvature = (
        np.argmax(
            np.load(
                f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/max_curvature_1.npy"
            )
        )
        * delta_t_1000
    )
    fractional_difference_in_energy_1000 = np.load(
        f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/energy_1.npy"
    )
    fractional_difference_in_energy_200 = np.load(
        f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/energy_1.npy"
    )
    energy_1000 = fractional_difference_in_energy_1000 + 1
    energy_200 = fractional_difference_in_energy_200 + 1

    axis.plot(time_1000, energy_1000, color="black", label=r"M=1000")
    axis.plot(time_200, energy_200, color="black", ls="dashed", label=r"$M=200$")
    axis.axvline(t_max_curvature, label=r"Blow up time $T$", ls="dotted", color="black")

    window_size = 0.1
    axis.set_ylim(
        min(1 - window_size, energy_1000.min()), max(energy_1000.max(), 1 + window_size)
    )

    # axis.set_ylabel(r"Fractional change in energy $\Delta E/E_0$")
    axis.set_ylabel(r"Fractional energy $E/E_0$")
    axis.set_xlabel(r"Time $t$")
    axis.set_title("Fractional energy over time from initial conditions")
    axis.legend()
    plt.savefig("energy_conservation.eps", pad_inches=0)
