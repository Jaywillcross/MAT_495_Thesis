import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *

if __name__ == "__main__":

    delta_t = 25 / 125000 #125000
    start_i = int(0 / delta_t)
    end_i = int(18.3 / delta_t)
    time_range = slice(start_i, end_i + 1)

    time = np.arange(start_i, end_i + 1) * delta_t
    # reverse the order of the variables to plot like tau
    tau_range = slice(end_i + 1, start_i, -1)

    t_max_curvature = (
        np.argmax(
            np.load(
                f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/curvature_1.npy"
                #f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/curvature_1.npy"
            )
        )
        * delta_t
    )
    t_max_curvature = 17.65


    fig = plt.figure(figsize=(12,12), layout="constrained")
    axis_1 = fig.add_subplot(3, 3, 1)
    axis_2 = fig.add_subplot(3, 3, 2)
    axis_3 = fig.add_subplot(3, 3, 3)
    axis_4 = fig.add_subplot(3, 3, 4)
    axis_5 = fig.add_subplot(3, 3, 5)
    axis_6 = fig.add_subplot(3, 3, 6)
    axis_7 = fig.add_subplot(3, 3, 7)
    axis_8 = fig.add_subplot(3, 3, 8)
    axis_9 = fig.add_subplot(3, 3, 9)

    axes = [
        axis_1,
        axis_2,
        axis_3,
        axis_4,
        axis_5,
        axis_6,
        axis_7,
        axis_8,
        axis_9,
    ]

    variables = [
        "mean_curvature",
        "mean_vorticity",
        "mean_tension",
        "mmt_2_curvature",
        "mmt_2_vorticity",
        "mmt_2_tension",
        "mmt_3_curvature",
        "mmt_3_vorticity",
        "mmt_3_tension",
    ]

    titles = [
        "Mean Curvature",
        "Mean Vorticity",
        "Mean of 1/Tension",
        "2nd Moment Curvature",
        "2nd Moment Vorticity",
        "2nd Moment of 1/Tension",
        "3rd Moment Curvature",
        "3rd Moment Vorticity",
        "3rd Moment of 1/Tension",
    ]

    # Fitting

    def line(x, a, b):
        return a * x + b

    fit_range = (1e0,5e0)

    # Plotting

    zipped_quantities = zip(axes, variables, titles)

    for axis, variable, title in zipped_quantities:
        quantity = np.abs(np.load(
            f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/{variable}_1.npy"
            #f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/{variable}_1.npy"
        )) / delta_s**(3/2)  # /(50*1000*delta_s**(3/2)) # ok this is adhoc
        if "tension" in variable:
            quantity = 1/quantity
        axis.loglog(time, quantity[tau_range])
        # axis.set_ylabel(f"{variable}")
        axis.set_title(title)
        axis.set_xlabel(r"Time to blow up $\tau$")

    max_curvature = np.abs(np.load(
        f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/max_curvature_1.npy"
    )) / delta_s**(3/2)  # /(50*1000*delta_s**(3/2)) # ok this is adhoc
    mmt_2_curvature = np.abs(np.load(
        f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/mmt_2_curvature_1.npy"
    )) / delta_s**(3/2)  # /(50*1000*delta_s**(3/2)) # ok this is adhoc

    axis_4.loglog(time,
                  max_curvature[tau_range]*mmt_2_curvature.max()/max_curvature.max(),
                  label="Rescaled max curvature"
                  )
    axis_4.loglog(time,
                  max_curvature[tau_range],
                  label="Max curvature"
                  )
    axis_4.legend()

    #axis_1.axhline(1 / delta_s, color="black")
    #axis_2.axhline(1 / delta_s, color="black")
    #axis_1.axhline(2 / delta_s, color="black")


    plt.savefig("Moments.png", pad_inches=0)
