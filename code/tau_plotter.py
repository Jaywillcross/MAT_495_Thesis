import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *
from parameters import *
from matplotlib import rc

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# Purpose is to plot for a fixed s what the time dependence of each thing is on
# a log-log plot


def lin_func(x, a, b):
    # return (2 / 3) * a * x + b # everything is off by this factor
    return a * x + b


def orthogonal_distance(points, m, b):
    # points here is a 2xM list of points
    distances = np.abs(points[1, :] - m * points[0, :] - b) / np.hypot(1, m**2)
    return distances


def main(beta, r, curvature, vorticity, tension, maximum_curvature, saveloc):

    # FITTING STUFF

    # variables used in the function
    # probably a bad idea to copy-paste code instead of rewriting the function
    # to accept the variables as arguments and avoid mismatched versions
    # beta = 3 / 2

    t = np.array(range(N)) * delta_t

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    start_i = int(17 / delta_t)
    tau_slice = slice(start_i, blow_up_i)
    tau = T - t[tau_slice]  # time until blowup time
    print(f"tau size {tau.size}")

    j = M // 4 + int(
        input("how far? ")
    )  # blow up element, also the base point i.e. where s = 0
    j_shift = 0  # shift for curvature because it is on grid
    width = 0
    print(f"Centered at element {j}/{M}")
    print(f"Plotting {width} elements left and right of element {j} \n")

    # tension and vorticity are "off-grid" quantites
    # (i.e. sigma_i is between x_i and x_{i+1}) but
    # curvature, as a second derivative on an evenly spaced grid, is on-grid.
    # on_grid_s_slice = slice(j + j_shift - width, j + j_shift + width + 1)
    # off_grid_s_slice = slice(j - width, j + width)
    on_grid_s_slice = slice(j, j + 1)
    off_grid_s_slice = slice(j, j + 1)

    # Plot the range you're fitting on the string
    # plt.plot(r[0, :, 16960], r[1, :, 16960])
    # plt.plot(r[0, on_grid_s_slice, 16960], r[1, on_grid_s_slice, 16960], "o")
    # plt.show()

    # NOTE TO SELF: The bounding mask cleans out all the negative xi's!!! this
    # leaves only one side of the loop, changing this to abs

    on_grid_xi = np.abs(
        np.outer(delta_s * np.arange(-width, width + 1), tau ** (-beta))
    )
    off_grid_xi = np.abs(
        np.outer(delta_s * (0.5 + np.arange(-width, width + 1)), tau ** (-beta))
    )

    compensated_curvature = curvature[on_grid_s_slice, tau_slice] * np.broadcast_to(
        tau ** (beta), curvature[on_grid_s_slice, tau_slice].shape
    )
    compensated_vorticity = np.abs(
        # changing vorticity from off grid to on grid...
        vorticity[on_grid_s_slice, tau_slice]
        * np.broadcast_to(tau, vorticity[on_grid_s_slice, tau_slice].shape)
    )
    compensated_tension = tension[off_grid_s_slice, tau_slice] * np.broadcast_to(
        (tau ** (2 - 2 * beta)), tension[off_grid_s_slice, tau_slice].shape
    )
    # Note tension is *between* elements so sigma_i is between x_i and x_{i+1}
    # vorticity is x_s times x_st so its also between elements
    # curvature is between elements between elements so its on top of elements
    # since they're all evenly spaced

    xi_lower = 0  # 1e-2
    xi_upper = 1e3

    on_grid_xi_mask = np.logical_and(on_grid_xi >= xi_lower, on_grid_xi <= xi_upper)
    off_grid_xi_mask = np.logical_and(off_grid_xi >= xi_lower, off_grid_xi <= xi_upper)

    vorticity_mask = compensated_vorticity >= 10 ** (-10)

    on_grid_mask = on_grid_xi_mask  # np.logical_and(on_grid_xi_mask, vorticity_mask)
    off_grid_mask = off_grid_xi_mask  # only vorticity and curvature are on grid

    masked_on_grid_xi = on_grid_xi[on_grid_mask]
    masked_off_grid_xi = off_grid_xi[off_grid_mask]

    masked_curvature = compensated_curvature[on_grid_mask]
    masked_vorticity = compensated_vorticity[on_grid_mask]
    masked_tension = compensated_tension[off_grid_mask]

    masked_tau_on = np.broadcast_to(tau, on_grid_mask.shape)[on_grid_mask]
    masked_tau_off = np.broadcast_to(tau, off_grid_mask.shape)[off_grid_mask]

    curvature_opt, curvature_cov = curve_fit(
        lin_func, np.log(masked_tau_on), np.log(masked_curvature)
    )
    vorticity_opt, vorticity_cov = curve_fit(
        lin_func, np.log(masked_tau_on), np.log(masked_vorticity)
    )
    tension_opt, tension_cov = curve_fit(
        lin_func, np.log(masked_tau_off), np.log(masked_tension)
    )
    # Objectively, whatever is going wrong with the scaling happens here.
    # The coefficients come out scaled wrong.
    # The data from the simulation can't be wrong
    # Check the fitting function forms
    # Check that this itself isn't the wrong base-point [DONE]
    # Check the creation of xi from np.outer {done]

    scale = 2
    ss_fig, ss_axes = plt.subplots(
        1,
        3,
        figsize=(6 * scale, 2 * scale),
        subplot_kw=dict(
            box_aspect=1,
        ),
    )

    def plot_quantity(quantity, ss_axis, opt, input_space, title, formula):
        print(f"Plotting {title}")
        tau_space = np.linspace(input_space.min(), input_space.max(), 100)
        ss_axis.scatter(input_space, quantity, s=2, color="black", alpha=0.5)
        ss_axis.loglog(
            tau_space,
            np.exp(lin_func(np.log(tau_space), opt[0], opt[1])),
            linestyle="dashed",
            color="red",
        )
        ss_axis.set_title(
            title,
            fontsize=16,
            fontweight="bold",
        )
        ss_axis.set_ylabel(formula)
        ss_axis.set_xlabel(r"Time to blow up $\tau$")
        set_aspect_ratio_log(ss_axis, 1)

    plot_quantity(
        masked_curvature,
        ss_axes[0],
        curvature_opt,
        masked_tau_on,
        "Compensated curvature",
        r"$\tau^{\beta} \kappa$",
    )

    plot_quantity(
        masked_vorticity,
        ss_axes[1],
        vorticity_opt,
        masked_tau_on,
        "Compensated vorticity",
        r"$\tau \omega$",
    )

    plot_quantity(
        masked_tension,
        ss_axes[2],
        tension_opt,
        masked_tau_off,
        "Compensated tension",
        r"$\tau^{2-2\beta} \sigma$",
    )

    print("curvature", f"{curvature_opt[0]} pm {np.sqrt(curvature_cov[0][0])}")
    print("vorticity", f"{vorticity_opt[0]} pm {np.sqrt(vorticity_cov[0][0])}")
    print("tension", f"{tension_opt[0]} pm {np.sqrt(tension_cov[0][0])}")

    plt.show()

    ss_fig.tight_layout()

    os.chdir(saveloc)
    title = f"curvature_vorticity_tension_ss_{beta:.3f}.png"
    print(f"Figure saved as {title}")
    plt.savefig(title, pad_inches=0)
    plt.close()

    curvature_residual = np.sum(
        orthogonal_distance(
            np.vstack((np.log(masked_on_grid_xi), np.log(masked_curvature))),
            curvature_opt[0],
            curvature_opt[1],
        )
    )
    vorticity_residual = np.sum(
        orthogonal_distance(
            np.vstack((np.log(masked_on_grid_xi), np.log(masked_vorticity))),
            vorticity_opt[0],
            vorticity_opt[1],
        )
    )
    tension_residual = np.sum(
        orthogonal_distance(
            np.vstack((np.log(masked_off_grid_xi), np.log(masked_tension))),
            tension_opt[0],
            tension_opt[1],
        )
    )
    return curvature_residual, vorticity_residual, tension_residual


if __name__ == "__main__":
    # try to change directory, if it fails quit
    try:
        saveloc = os.getcwd()
        change_directory()
    except OSError as error:
        print(
            "Check that the parameters in parameters.py match an existing simulation."
        )
        print("The error given was")
        print(error)

    # DOES NOT work with multiple i's or chunked data
    i = 1
    r = np.load(f"r_data_{i}.npy")  # just checking
    curvature = np.load(f"curvature_{i}.npy")
    vorticity = np.load(f"vorticity_{i}.npy")
    tension = np.load(f"sigma_{i}.npy")
    maximum_curvature = get_maximum_curvature(i)

    beta = 3 / 2
    main(beta, r, curvature, vorticity, tension, maximum_curvature, saveloc)
