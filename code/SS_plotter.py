import matplotlib.pyplot as plt
from matplotlib import rc
from scipy.odr import Model, ODR, Data
from functions import *
from parameters import *

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

# Purpose is to recreate the self-similar plots and
# Fit for the exponents


def lin_func(params, x):
    return params[0] * x + params[1]


def orthogonal_distance(points, m, b):
    # points here is a 2xM list of points
    distances = np.abs(points[1, :] - m * points[0, :] - b) / np.hypot(1, m**2)
    return distances


def main(beta, r, curvature, vorticity, tension, maximum_curvature, saveloc):

    # FITTING STUFF

    t = np.array(range(N)) * delta_t

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    start_i = int(2.89 / delta_t) # for 2pi long string
    # start_i = int(17.5 / delta_t) # for 2pi long string
    tau_slice = slice(start_i, blow_up_i)
    tau = T - t[tau_slice]  # time until blowup time
    print(f"tau size {tau.size}")
    print(f"Blow up time {T}")

    j = M // 4  # blow up element, also the base point i.e. where s = 0
    j_shift = +1  # shift for curvature because it is on grid
    width = 5
    print(f"Centered at element {j}/{M}")
    print(f"Plotting {width} elements left and right of element {j} \n")

    # curvature and vorticity are "on-grid" quantites
    # (i.e. sigma_i is between x_i and x_{i+1}) but
    # curvature, as a second derivative on an evenly spaced grid, is on-grid,
    # but somehow shifted by 1
    curv_grid_s_slice = slice(j + j_shift - width, j + j_shift + width + 1)
    vort_grid_s_slice = slice(j - width, j + width + 1)
    tens_grid_s_slice = slice(j - width, j + width)

    # Plot the range you're fitting on the string
    # plt.plot(r[0, :, 16960], r[1, :, 16960])
    # plt.plot(r[0, vort_grid_s_slice, 16960], r[1, vort_grid_s_slice, 16960], "o")
    # plt.show()

    # NOTE TO SELF: The bounding mask cleans out all the negative xi's!!! this
    # leaves only one side of the loop, changing this to abs

    curv_grid_xi = np.outer(
        delta_s * np.arange(-width + 0 * j_shift, width + 0 * j_shift + 1),
        tau ** (-beta),
    )
    vort_grid_xi = np.abs(
        np.outer(delta_s * np.arange(-width, width + 1), tau ** (-beta))
    )
    tens_grid_xi = np.abs(
        np.outer(delta_s * (0.5 + np.arange(-width, width)), tau ** (-beta))
    )

    compensated_curvature = curvature[curv_grid_s_slice, tau_slice] * np.broadcast_to(
        tau ** (beta), curvature[curv_grid_s_slice, tau_slice].shape
    )
    compensated_vorticity = np.abs(
        # changing vorticity from off grid to on grid...
        vorticity[vort_grid_s_slice, tau_slice]
        * np.broadcast_to(tau, vorticity[vort_grid_s_slice, tau_slice].shape)
    )
    compensated_tension = tension[tens_grid_s_slice, tau_slice] * np.broadcast_to(
        (tau ** (2 - 2 * beta)), tension[tens_grid_s_slice, tau_slice].shape
    )
    # Note tension is *between* elements so sigma_i is between x_i and x_{i+1}
    # vorticity is x_s times x_st so its also between elements
    # curvature is between elements between elements so its on top of elements
    # since they're all evenly spaced

    xi_lower = 3e-1# 3e0  # 1e1 gave voticity and tension minima right near 1.5
    xi_upper = 1e5

    curv_grid_mask = np.logical_and(curv_grid_xi >= xi_lower, curv_grid_xi <= xi_upper)

    vort_grid_mask = np.logical_and(vort_grid_xi >= xi_lower, vort_grid_xi <= xi_upper)
    vorticity_mask = compensated_vorticity >= 10 ** (-10)
    vort_grid_mask = np.logical_and(vort_grid_mask, vorticity_mask)

    tens_grid_mask = np.logical_and(tens_grid_xi >= xi_lower, tens_grid_xi <= xi_upper)

    masked_curv_grid_xi = curv_grid_xi[curv_grid_mask]
    masked_vort_grid_xi = vort_grid_xi[vort_grid_mask]
    masked_tens_grid_xi = tens_grid_xi[tens_grid_mask]

    masked_curvature = compensated_curvature[curv_grid_mask]
    masked_vorticity = compensated_vorticity[vort_grid_mask]
    masked_tension = compensated_tension[tens_grid_mask]

    # Do the ODR

    model = Model(lin_func)  # change lin func param order for ODR

    curv_dat = Data(np.log(masked_curv_grid_xi), np.log(masked_curvature))
    curv_odr = ODR(curv_dat, model, beta0=[1, 1])  # standard guess
    curv_out = curv_odr.run()

    curvature_opt = curv_out.beta
    curvature_cov = curv_out.cov_beta

    vort_dat = Data(np.log(masked_vort_grid_xi), np.log(masked_vorticity))
    vort_odr = ODR(vort_dat, model, beta0=[1, 1])  # standard guess
    vort_out = vort_odr.run()

    vorticity_opt = vort_out.beta
    vorticity_cov = vort_out.cov_beta

    tens_dat = Data(np.log(masked_tens_grid_xi), np.log(masked_tension))
    tens_odr = ODR(tens_dat, model, beta0=[1, 1])  # standard guess
    tens_out = tens_odr.run()

    tension_opt = tens_out.beta
    tension_cov = tens_out.cov_beta

    # Do plotting

    scale = 2
    ss_fig, ss_axes = plt.subplots(
        1,
        3,
        figsize=(6 * scale, 2 * scale),
        subplot_kw=dict(
            box_aspect=1,
        ),
    )

    def plot_quantity(quantity, ss_axis, opt, input_space, fit_bounds, title, formula):
        print(f"Plotting {title}")
        xi_space = np.linspace(
            fit_bounds[0], min(fit_bounds[1], input_space.max()), 500
        )
        ss_axis.scatter(input_space, quantity, s=2, color="black", alpha=0.5)
        ss_axis.loglog(
            xi_space,
            np.exp(lin_func(opt, np.log(xi_space))),
            linestyle="dashed",
            color="red",
        )
        ss_axis.set_title(
            title,
            fontsize=16,
            fontweight="bold",
        )
        ss_axis.set_ylabel(formula)
        ss_axis.set_xlabel(r"Self-similar variable $\xi$")
        if ss_axis == ss_axes[1]:
            ss_axes[1].set_ylim(1e-5, 2e0)
        set_aspect_ratio_log(ss_axis, 1)

    # plot_quantity(
    #    # masked_curvature,
    #    compensated_curvature,
    #    ss_axes[0],
    #    curvature_opt,
    #    #masked_curv_grid_xi,
    #    curv_grid_xi,
    #    (xi_lower, xi_upper),
    #    "Compensated curvature",
    #    r"$\tau^{\beta} \kappa$",
    # )

    # plot_quantity(
    #    # masked_vorticity,
    #    compensated_vorticity,
    #    ss_axes[1],
    #    vorticity_opt,
    #    #masked_vort_grid_xi,
    #    vort_grid_xi,
    #    (xi_lower, xi_upper),
    #    "Compensated vorticity",
    #    r"$\tau \omega$",
    # )

    # plot_quantity(
    #    # masked_tension,
    #    compensated_tension,
    #    ss_axes[2],
    #    tension_opt,
    #    #masked_tens_grid_xi,
    #    tens_grid_xi,
    #    (xi_lower, xi_upper),
    #    "Compensated tension",
    #    r"$\tau^{2-2\beta} \sigma$",
    # )

    print("curvature", f"{curvature_opt[0]} pm {np.sqrt(curvature_cov[0][0])}")
    print("vorticity", f"{vorticity_opt[0]} pm {np.sqrt(vorticity_cov[0][0])}")
    print("tension", f"{tension_opt[0]} pm {np.sqrt(tension_cov[0][0])}")

    # ss_fig.tight_layout()

    os.chdir(saveloc)
    title = f"curvature_vorticity_tension_ss_{beta:.3f}.eps"  # png"
    print(f"Figure saved as {title}")
    # plt.savefig(title, pad_inches=0)
    plt.close()

    # normalized residual, to be invariant to number of points
    curvature_residual = (
        np.sum(
            orthogonal_distance(
                np.vstack((np.log(masked_curv_grid_xi), np.log(masked_curvature))),
                curvature_opt[0],
                curvature_opt[1],
            )
        )
        / masked_curv_grid_xi.size
    )
    vorticity_residual = (
        np.sum(
            orthogonal_distance(
                np.vstack((np.log(masked_vort_grid_xi), np.log(masked_vorticity))),
                vorticity_opt[0],
                vorticity_opt[1],
            )
        )
        / masked_vort_grid_xi.size
    )
    tension_residual = (
        np.sum(
            orthogonal_distance(
                np.vstack((np.log(masked_tens_grid_xi), np.log(masked_tension))),
                tension_opt[0],
                tension_opt[1],
            )
        )
        / masked_tens_grid_xi.size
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
