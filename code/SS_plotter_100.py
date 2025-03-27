import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *
from parameters import *

# Purpose is to recreate the self-similar plots and
# Fit for the exponents


def lin_func(x, a, b):
    return a * x + b


if __name__ == "__main__":
    # try to change directory, if it fails quit
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print(
            "Check that the parameters in parameters.py match an existing simulation."
        )
        print("The error given was")
        raise error

    # DOES NOT work with multiple i's or chunked data
    i = 1
    r = np.load(f"r_data_{i}.npy")  # just checking
    curvature = np.roll(np.load(f"curvature_{i}.npy"), -1, axis=0)
    vorticity = np.load(f"vorticity_{i}.npy")
    tension = np.load(f"sigma_{i}.npy")
    maximum_curvature = get_maximum_curvature(i)

    # FITTING STUFF

    t = np.array(range(N)) * delta_t

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    blow_up_i = int(T / delta_t)
    start_i = int(13 / delta_t)
    tau_slice = slice(start_i, blow_up_i)
    tau = T - t[tau_slice]  # time until blowup time

    j = M // 4  # blow up element, also the base point i.e. where s = 0
    width = 5
    print(f"Centered at element {j}/{M}")
    print(f"Plotting {width} elements left and right of element {j} \n")
    on_grid_s_slice = slice(j - width, j + width + 1)
    off_grid_s_slice = slice(j - width, j + width)

    # Plot the range your fitting on the string
    # plt.plot(r[0, :, 16960], r[1, :, 16960])
    # plt.plot(r[0, on_grid_s_slice, 16960], r[1, on_grid_s_slice, 16960], "o")
    # plt.show()

    central_beta = 1.5
    refinement = 0.01
    number = 20

    # After grabbing the data go to your own folder
    try:
        os.chdir(original_path)
        os.mkdir(f"beta_{central_beta}_N_{number}")
    except FileExistsError:
        pass
    finally:
        os.chdir(f"beta_{central_beta}_N_{number}")
        print(f"Now working in and saving to {os.getcwd()}")

    # Make arrays to track fitting residuals
    curvature_residuals = np.empty(number)
    vorticity_residuals = np.empty(number)
    tension_residuals = np.empty(number)

    # Make residual measuring function
    def orthogonal_distance(points, m, b):
        # points here is a 2xM list of points
        distances = np.abs(points[1, :] - m * points[0, :] - b) / np.hypot(1, m**2)
        return distances

    for i in range(number + 1):
        beta = central_beta + refinement * (i - number // 2) 
        on_grid_xi = np.outer(delta_s * np.arange(-width, width + 1), tau ** (-beta))
        off_grid_xi = np.outer(
            delta_s * (0.5 + np.arange(-width, width)), tau ** (-beta)
        )

        compensated_curvature = curvature[on_grid_s_slice, tau_slice] * np.broadcast_to(
            tau ** beta, curvature[on_grid_s_slice, tau_slice].shape
        )
        #print(compensated_curvature[compensated_curvature.shape[0]//2,:])
        #quit()
        compensated_vorticity = np.abs(
            vorticity[on_grid_s_slice, tau_slice]
            * np.broadcast_to(tau, vorticity[on_grid_s_slice, tau_slice].shape)
        )
        compensated_tension = tension[off_grid_s_slice, tau_slice] * np.broadcast_to(
            tau ** (2 - 2 * beta), tension[off_grid_s_slice, tau_slice].shape
        )

        # Note tension is *between* elements so sigma_i is between x_i and x_{i+1}
        # vorticity is x_s times x_st so its also between elements
        # curvature is between elements between elements so its on top of elements
        # since they're all evenly spaced

        xi_lower = 1e0
        xi_upper = 1e3

        on_grid_mask = np.logical_and(
                np.logical_and(
                    on_grid_xi >= xi_lower,
                    on_grid_xi <= xi_upper,
                    ),
                compensated_vorticity >= 10 ** (-10)
                # caused by numerical error in the vorticity at the 
                # top of the loop, j 
        )
        #on_grid_mask = np.logical_and(
        #        on_grid_xi >= xi_lower, 
        #        on_grid_xi <= xi_upper
        #        )
        off_grid_mask = np.logical_and(
                off_grid_xi >= xi_lower, 
                off_grid_xi <= xi_upper
                )

        masked_on_grid_xi = on_grid_xi[on_grid_mask]
        masked_off_grid_xi = off_grid_xi[off_grid_mask]

        masked_curvature = compensated_curvature[on_grid_mask]
        masked_vorticity = compensated_vorticity[on_grid_mask]
        masked_tension = compensated_tension[off_grid_mask]

        #if i == 0:
        #    print(curvature.shape)
        #    plt.plot(delta_s * (np.arange(0, M) - j), 
        #             np.roll(curvature, 1, axis=0)[:, 16960], 
        #             "o")
        #    plt.plot(delta_s * np.arange(-width, width+1), 
        #             np.roll(curvature, 1, axis=0)[j-width:j+width+1, 16960], 
        #             "o")
        #    plt.show()
        #    plt.close()
        #    plt.plot(
        #            np.log(masked_on_grid_xi),
        #            np.log(masked_curvature),
        #            "o"
        #            )
        #    plt.plot(
        #            np.log(masked_on_grid_xi),
        #            np.log(
        #                (
        #                    np.roll(curvature, 1, axis=0)[j-width:j+width+1, tau_slice]
        #                    * np.broadcast_to(
        #                        tau ** beta, 
        #                        curvature[j-width:j+width+1, tau_slice].shape)
        #                    # only shape its ok to not roll
        #                    )[on_grid_mask]

        #                ),
        #            "o"
        #            )
        #    plt.show()
        #    plt.close()

        tension_opt, tension_cov = curve_fit(
            lin_func,
            np.log(masked_off_grid_xi**(1/beta)),
            np.log(masked_tension),
        )
        vorticity_opt, vorticity_cov = curve_fit(
            lin_func,
            np.log(masked_on_grid_xi**(1/beta)),
            np.log(masked_vorticity),
        )
        curvature_opt, curvature_cov = curve_fit(
            lin_func,
            np.log(masked_on_grid_xi**(1/beta)),
            np.log(masked_curvature),
        )
        # tension and vorticity are "off-grid" quantites
        # (i.e. sigma_i is between x_i and x_{i+1} but
        # curvature, as a second derivative on an evenly spaced grid, is on-grid.
        # I introduce this shift to make it off grid like the others

        # scale = 2
        # ss_fig, ss_axes = plt.subplots(
        #     1,
        #     3,
        #     figsize=(6 * scale, 3 * scale),
        #     subplot_kw=dict(
        #         box_aspect=1,
        #     ),
        # )

        # def plot_quantity(quantity, ss_axis, opt, input_space, title, formula):
        #     # print(f"Plotting {title}")
        #     xi_space = np.linspace(input_space.min(), input_space.max(), 100)
        #     ss_axis.scatter(input_space, quantity, s=2, color="black", alpha=0.5)
        #     ss_axis.loglog(
        #         xi_space,
        #         np.exp(lin_func(np.log(xi_space), opt[0], opt[1])),
        #         linestyle="dashed",
        #         color="red",
        #     )
        #     ss_axis.set_title(
        #         title,
        #         fontsize=16,
        #         fontweight="bold",
        #     )
        #     ss_axis.set_ylabel(formula)
        #     ss_axis.set_xlabel(r"Self-similar variable $\xi$")
        #     set_aspect_ratio_log(ss_axis, 1)

        # plot_quantity(
        #     masked_curvature,
        #     ss_axes[0],
        #     curvature_opt,
        #     masked_on_grid_xi,
        #     f"Compensated curvature {curvature_opt[0]:.2f}",
        #     r"$\tau^{\beta} \kappa$",
        # )

        # plot_quantity(
        #     masked_vorticity,
        #     ss_axes[1],
        #     vorticity_opt,
        #     masked_on_grid_xi,
        #     f"Compensated vorticity {vorticity_opt[0]:.2f}",
        #     r"$\tau \omega$",
        # )

        # plot_quantity(
        #     masked_tension,
        #     ss_axes[2],
        #     tension_opt,
        #     masked_off_grid_xi,
        #     f"Compensated tension {tension_opt[0]:.2f}",
        #     r"$\tau^{2-2\beta} \sigma$",
        # )

        print(f"\nbeta = {beta} \n")
        print("curvature", f"{curvature_opt[0]} pm {np.sqrt(curvature_cov[0][0])}")
        print("vorticity", f"{vorticity_opt[0]} pm {np.sqrt(vorticity_cov[0][0])}")
        print("tension", f"{tension_opt[0]} pm {np.sqrt(tension_cov[0][0])}")
        print("\n")

        # manually calcualte the residuals as the fit residuals are for the
        # logged data not the real data
        residual_counter = (
            i - 1
        )  # int((beta - central_beta) // refinement + number // 2)

        # EXP RESIDUALS
        # curvature_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         masked_curvature
        #         - np.exp(
        #             lin_func(
        #                 np.log(masked_on_grid_xi), curvature_opt[0], curvature_opt[1]
        #             )
        #         )
        #     )
        # )

        # vorticity_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         masked_vorticity
        #         - np.exp(
        #             lin_func(
        #                 np.log(masked_on_grid_xi), vorticity_opt[0], vorticity_opt[1]
        #             )
        #         )
        #     )
        # )

        # tension_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         masked_tension
        #         - np.exp(
        #             lin_func(
        #                 np.log(masked_off_grid_xi), tension_opt[0], tension_opt[1]
        #             )
        #         )
        #     )
        # )

        # STRAIGHT VERTICAL LINE RESIDUALS
        # curvature_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         np.log(masked_curvature)
        #         - (
        #             lin_func(
        #                 np.log(masked_on_grid_xi), curvature_opt[0], curvature_opt[1]
        #             )
        #         )
        #     )
        # )

        # vorticity_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         np.log(masked_vorticity)
        #         - (
        #             lin_func(
        #                 np.log(masked_on_grid_xi), vorticity_opt[0], vorticity_opt[1]
        #             )
        #         )
        #     )
        # )

        # tension_residuals[residual_counter] = np.sum(
        #     np.abs(
        #         np.log(masked_tension)
        #         - (lin_func(np.log(masked_off_grid_xi), tension_opt[0], tension_opt[1]))
        #     )
        # )

        # ORTHOGONAL LINE RESIDUALS 
        curvature_residuals[residual_counter] = np.sum(
            orthogonal_distance(
                np.vstack((np.log(masked_on_grid_xi), np.log(masked_curvature))),
                curvature_opt[0],
                curvature_opt[1],
            )
        )

        vorticity_residuals[residual_counter] = np.sum(
            orthogonal_distance(
                np.vstack((np.log(masked_on_grid_xi), np.log(masked_vorticity))),
                vorticity_opt[0],
                vorticity_opt[1],
            )
        )

        tension_residuals[residual_counter] = np.sum(
            orthogonal_distance(
                np.vstack(
                    (
                        np.log(masked_off_grid_xi),
                        np.log(masked_tension),
                    )
                ),
                tension_opt[0],
                tension_opt[1],
            )
        )

        # ss_fig.tight_layout()
        # title = f"curvature_vorticity_tension_ss_delta_s_beta_{beta:.3f}.png"
        # print(f"Figure saved as {title}")
        # ss_fig.suptitle(f"beta={beta:.2f}")
        # plt.savefig(title, pad_inches=0)
        # plt.close()

#print(curvature_residuals.argmin())
#print(vorticity_residuals.argmin())
#print(tension_residuals.argmin())
total_residual = (
    curvature_residuals  #/ np.log(masked_curvature.max())
    + vorticity_residuals#/ np.log(masked_vorticity.max())
    + tension_residuals  #/ np.log(masked_tension.max())
)
start_beta = central_beta - number // 2 * refinement
best_beta = start_beta + refinement * total_residual.argmin()
#print(f"Least total residual beta={best_beta}")
#print(curvature_residuals)
#print(vorticity_residuals)
#print(tension_residuals)
