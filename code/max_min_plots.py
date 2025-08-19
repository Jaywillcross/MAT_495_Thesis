import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from scipy.optimize import curve_fit
from functions import *
from parameters import *
from matplotlib import rc

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)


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
    max_vorticity = np.load(f"max_vorticity_{i}.npy")
    min_tension = np.load(f"min_tension_{i}.npy")

    tau = (max_curvature.argmax() - np.arange(0, max_curvature.argmax())) * delta_t
    tau_range = range(0, max_curvature.argmax())

    same_range = (2e-1, 1e0)  # used for unit length chain
    # same_range = (10e-1, 5e0) # used for 2pi chain 
    curvature_fitting_range = same_range
    curvature_index_fitting_range = range(
        max_curvature.argmax() - int(curvature_fitting_range[1] / delta_t),
        max_curvature.argmax() - int(curvature_fitting_range[0] / delta_t),
    )
    vorticity_fitting_range = same_range
    vorticity_index_fitting_range = range(
        max_curvature.argmax() - int(vorticity_fitting_range[1] / delta_t),
        max_curvature.argmax() - int(vorticity_fitting_range[0] / delta_t),
    )
    tension_fitting_range = same_range
    tension_index_fitting_range = range(
        max_curvature.argmax() - int(tension_fitting_range[1] / delta_t),
        max_curvature.argmax() - int(tension_fitting_range[0] / delta_t),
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

    def plot_quantity(
        tau, quantity, fitting_range, params, eparams, axis, title, ylabel
    ):
        # plot data
        axis.loglog(tau, quantity, color="black", label="Data")

        # plot fit
        tau_space = np.linspace(fitting_range[0], fitting_range[1], 200)
        axis.loglog(
            tau_space,
            np.exp(linear_function(np.log(tau_space), params[0], params[1])),
            color="red",
            linestyle="dashed",
            label=f"Fit: ln(y) \n= {param[0]:.2f}ln(x) + {param[1]:.2f}",
        )

        # plot expected fit
        tau_space = np.linspace(fitting_range[0], fitting_range[1], 200)
        axis.loglog(
            tau_space,
            np.exp(linear_function(np.log(tau_space), eparams[0], eparams[1])),
            color="blue",
            linestyle="dashed",
            label=f"Expected: ln(y) \n= {eparams[0]:.2f}ln(x) + {eparams[1]:.2f}",
        )

        axis.set_title(title, fontsize=15, fontweight="bold")
        axis.set_xlabel(r"Time to blow up $\tau$")
        axis.set_ylabel(ylabel)
        axis.legend(loc="center left")

    quantities = [
        max_curvature[tau_range],
        max_vorticity[tau_range],
        min_tension[tau_range],
        # avg_min_tension[tau_range],
    ]
    titles = ["Maximum Curvature", "Maximum Vorticity", "Minimum Tension"]
    ylabels = ["$\kappa_{max}$", "$\omega_{max}$", "$\sigma_{min}$"]
    # ylabels = [r"$\kappa_\text{max}$", r"$\omega_\text{max}$", r"$\sigma_\text{min}$"]

    def linear_function(x, a, b):
        return a * x + b

    def expected_function(a):
        # return a linear function with the slope fixed
        def returned_function(x, b):
            return a * x + b

        return returned_function

    expected_slopes = [  # order matters:
        -1.50,  # curvature
        -1,  # vorticity
        2 * (1.506) - 2,  # tension
    ]

    # i want eparams to be formatted like params

    params = [0, 0, 0]
    e_params = [0, 0, 0]
    scaling_errors = [0, 0, 0]
    e_scaling_errors = [0, 0, 0]
    zipped_quantities = zip(
        quantities,
        fitting_index_ranges,
        range(3),
        expected_slopes,
    )
    for quantity, fitting_range, i, slope in zipped_quantities:
        params[i], param_errors = curve_fit(
            linear_function,
            np.log(tau[fitting_range]),
            np.log(quantity[fitting_range]),
        )
        scaling_errors[i] = np.sqrt(param_errors[0][0])

        # expected y intercept given an expected (slope)
        e_params[i], e_param_errors = curve_fit(
            expected_function(slope),
            np.log(tau[fitting_range]),
            np.log(quantity[fitting_range]),
        )
        e_scaling_errors[i] = np.sqrt(e_param_errors[0][0])

    # reformat eparams like params as a list of numpy arrays ordered as slope, intercept
    e_params = [
        np.array([expected_slope, e_param[0]])
        for expected_slope, e_param in zip(expected_slopes, e_params)
    ]

    zipped_quantities = zip(
        quantities,
        fitting_ranges,
        params,
        scaling_errors,
        e_params,
        axes,
        titles,
        ylabels,
    )
    for (
        quantity,
        fitting_range,
        param,
        scaling_error,
        eparam,
        axis,
        title,
        ylabel,
    ) in zipped_quantities:
        plot_quantity(tau, quantity, fitting_range, param, eparam, axis, title, ylabel)
        print(f"{title}: {param[0]} pm {scaling_error}")

    print("\nPercent errors from beta:")
    print(f"Curvature: {-(-1.5-params[0][0])/1.5}")
    print(f"Vorticity: {-(-2/3-params[1][0])/(2/3)}")
    print(f"Tension: {-(1-params[2][0])/1}")

    fig.tight_layout()

    os.chdir(original_path)
    title = "max_min_plot.eps"
    print(f"Figure saved as {title} ")
    plt.savefig(title, pad_inches=0)
