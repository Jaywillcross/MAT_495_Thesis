import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

if __name__ == "__main__":
    L = 2*np.pi #string length 

    delta_t = 25 / 125000 #125000
    start_i = int(0 / delta_t)
    #end_i = int(18.3 / delta_t)
    end_i = int(25 / delta_t)
    time_range = slice(start_i, end_i + 1)

    time = np.arange(start_i, end_i + 1) * delta_t

    t_max_curvature = (
        np.argmax(
            np.load(
                f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/curvature_1.npy"
                #f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/curvature_1.npy"
            )
        )
        * delta_t
    )
    t_max_curvature = 18.3 #17.65

    fig = plt.figure(figsize=(8, 4), layout="constrained")
    axis_1 = fig.add_subplot(1, 2, 1)
    axis_2 = fig.add_subplot(1, 2, 2)


    axes = [
        axis_1,
        axis_2,
    ]

    variables = [
        "mean_curvature",
        "mean_signed_curvature",
    ]

    titles = [
        "Total Curvature",
        "Total Signed Curvature",
    ]

    zipped_quantities = zip(axes, variables, titles)

    def line(x, a, b):
        return a * x + b
    mean_curvature = np.load(
        f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/mean_curvature_1.npy"
        #f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/mean_curvature_1.npy"
    ) * L /np.pi
    start_f_time = 5
    end_f_time = 17
    start_f_i = int(start_f_time / delta_t)
    end_f_i = int(end_f_time / delta_t)
    fit_range = slice(start_f_i, end_f_i + 1)

    popt, pcov = curve_fit(
        line,
        np.linspace(start_f_time, end_f_time, mean_curvature[fit_range].size),
        mean_curvature[fit_range],
    )
    print(f"Slope:{popt[0]*2*np.pi} pm {np.sqrt(pcov[0][0])}")

    for axis, variable, title in zipped_quantities:
        quantity = np.load(
            f"./data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00/{variable}_1.npy"
            #f"./data_for_ds_1.00e-02_dt_0.001_N_25000_nu_0.00e+00/{variable}_1.npy"
        ) * L
        axis.plot(time, quantity[time_range]/np.pi)
        axis.set_title(title)
        axis.set_xlabel(r"time $t$")
        axis.axvline(4.1, label=r"Concavity time $T_c$", ls="dotted", color="black")
        # axis.axvline(
        #     16, label=r"Loss of resolution time $T_r$", ls="dotted", color="black"
        # )
        axis.axvline(
            t_max_curvature, label=r"Blow up time $T$", ls="dotted", color="black"
        )
        axis.yaxis.set_major_formatter(FormatStrFormatter('%g$\pi$'))
        axis.yaxis.set_major_locator(MultipleLocator(base=1.0))

    time_space = np.linspace(4, end_f_time, mean_curvature[fit_range].size)
    axis_1.plot(time_space, line(time_space, popt[0], popt[1]))
    #axis_1.axhline(1 / delta_s, color="black")
    #axis_2.axhline(1 / delta_s, color="black")
    #axis_1.axhline(2 / delta_s, color="black")


    plt.savefig("curvatures.eps", pad_inches=0)
