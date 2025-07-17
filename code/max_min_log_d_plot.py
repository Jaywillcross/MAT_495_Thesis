import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from scipy.optimize import curve_fit
from functions import *
from parameters import *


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

    # load all of the data, plot all of the data
    i = 1
    max_curvature = np.load(f"max_curvature_{i}.npy")
    max_vorticity = np.abs(np.load(f"max_vorticity_{i}.npy"))
    min_tension = np.load(f"min_tension_{i}.npy")
    avg_min_tension = np.load(f"min_tension_avg_{i}.npy")

    blowup_index = max_curvature.argmax()
    # max_vorticity.argmax()
    # min_tension[:max_vorticity.argmax()].argmin()
    # max_curvature.argmax()
    tau = (blowup_index - np.arange(0, blowup_index)) * delta_t  # - 0.1
    tau_range = range(0, blowup_index)
    print(f"\nBlow up time: {tau[0]}\n")

    same_range = (1e0, 7e0)  # (1e0, 5e0)
    curvature_fitting_range = same_range
    curvature_index_fitting_range = range(
        blowup_index - int(curvature_fitting_range[1] / delta_t),
        blowup_index - int(curvature_fitting_range[0] / delta_t),
    )
    vorticity_fitting_range = same_range
    vorticity_index_fitting_range = range(
        blowup_index - int(vorticity_fitting_range[1] / delta_t),
        blowup_index - int(vorticity_fitting_range[0] / delta_t),
    )
    tension_fitting_range = same_range
    tension_index_fitting_range = range(
        blowup_index - int(tension_fitting_range[1] / delta_t),
        blowup_index - int(tension_fitting_range[0] / delta_t),
    )

    fitting_ranges = [
        curvature_fitting_range,
        vorticity_fitting_range,
        tension_fitting_range,
    ]
    fitting_index_ranges = [
        curvature_index_fitting_range,
        vorticity_index_fitting_range,
        tension_index_fitting_range,
    ]

    def plot_quantity(tau, quantity, axis, title, ylabel, fitting_range):
        # plot data
        axis.loglog(tau, quantity, color="black", label="Data")
        axis.grid()
        axis.axvline(fitting_range[0])
        axis.axvline(fitting_range[1])
        axis.axvline(tau[0] - max_curvature.argmax() * delta_t, linestyle="dotted")
        # axis.plot(tau, quantity, color="black", label="Data")

        axis.set_title(title, fontsize=15, fontweight="bold")
        axis.set_xlabel(r"Time to blow up $\tau$")
        axis.set_ylabel(ylabel)
        # axis.set_xlim((np.min(tau),np.max(tau)))
        # axis.set_ylim((np.min(quantity),np.max(quantity)))
        axis.legend()
        return

    def plot_fit(fitting_range, params, axis, title, ylabel, color, line_label):
        # plot fit
        tau_space = np.linspace(fitting_range[0], fitting_range[1], 200)
        axis.loglog(
            tau_space,
            np.exp(flat_function(np.log(tau_space), params[0])),
            color=color,
            linestyle="dashed",
            label=f"{line_label}: y = {np.exp(params[0]):.2f}",
        )
        return

    def dlog_dlog(quantity, tau):
        fd_log_tau = (np.roll(np.log(tau), 1) - np.log(tau))[1:]
        fd_log_quantity = (np.roll(np.log(quantity), 1) - np.log(quantity))[1:]
        # remove the last point because it won't roll properly
        # print(f"Number of NaNs: {np.count_nonzero(np.isnan(fd_log_quantity/fd_log_tau))}")
        return np.abs(fd_log_quantity / fd_log_tau)

    # print(f"""dlog curvature min:
    # {(dlog_dlog(max_curvature[tau_range], tau).argmax() - max_vorticity.argmax())
    #      * delta_t}""")
    quantities = [
        dlog_dlog(max_curvature[tau_range], tau),
        dlog_dlog(max_vorticity[tau_range], tau),
        dlog_dlog(min_tension[tau_range], tau),
        # dlog_dlog(avg_min_tension[tau_range], tau),
    ]
    titles = ["Maximum Curvature", "Maximum Vorticity", "Minimum Tension"]
    ylabels = [
        r"$\zeta(\kappa_\text{max})$",
        r"$\zeta(\omega_\text{max})$",
        r"$\zeta(\sigma_\text{min})$",
    ]
    # zeta(quantity) is abs(dlog(quantity)/dlog(tau))

    def flat_function(x, b):
        return np.full_like(x, b)

    params = [0, 0, 0]
    scaling_errors = [0, 0, 0]

    do_fit = True
    do_expected = True

    for quantity, fitting_range, i in zip(quantities, fitting_index_ranges, range(3)):
        params[i], param_errors = curve_fit(
            flat_function,
            np.log(tau[fitting_range]),
            np.log(quantity[fitting_range]),
        )
        scaling_errors[i] = np.sqrt(param_errors[0])

    eparams = [
        [np.log(1.50)],
        [np.log(1)],
        [np.log(2 * (1.506) - 2)],
    ]

    zipped_quantities = zip(
        quantities,
        fitting_ranges,
        params,
        eparams,
        scaling_errors,
        axes,
        titles,
        ylabels,
    )

    for (
        quantity,
        fitting_range,
        param,
        eparam,
        scaling_error,
        axis,
        title,
        ylabel,
    ) in zipped_quantities:
        if do_fit:
            plot_fit(fitting_range, param, axis, title, ylabel, "red", "Fit")
        if do_expected:
            plot_fit(fitting_range, eparam, axis, title, ylabel, "blue", "Expected")
        plot_quantity(tau[:-1], quantity, axis, title, ylabel, fitting_range)
        print(f"{title}: {param[0]} pm {scaling_error[0]}")

    # print("\nPercent errors from beta:")
    # print(f"Curvature: {-(-1.5-params[0][0])/1.5}")
    # print(f"Vorticity: {-(-2/3-params[1][0])/(2/3)}")
    # print(f"Tension: {-(1-params[2][0])/1}")

    fig.tight_layout()

    os.chdir(original_path)
    title = "max_min_plot_log_d.png"
    print(f"Figure saved as {title} ")
    fig.suptitle(f"Blow up time {blowup_index * delta_t:.2f}")
    plt.savefig(title, pad_inches=0)
