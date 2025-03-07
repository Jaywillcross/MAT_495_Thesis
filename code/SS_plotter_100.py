import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *
from parameters import *

# Purpose is to recreate the self-similar plots and
# Fit for the exponents

# Each frame time is when in the simulation to grab the frame
frame_times = [0, 17.05 // 4, 17.05 // 2, (3 * 17.04) // 4, 17.05]
frames = [int(time // delta_t) for time in frame_times]
i_list = [int(1 + frame // N_limit) for frame in frames]


def lin_func(x, a, b):
    return a * x + b


def exp_func(x, a, b):
    return np.exp(lin_func(x, a, b))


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
        print(error)

    # DOES NOT work with multiple i's or chunked data
    i = 1
    curvature = get_curvature(i, delta_s)
    vorticity = get_vorticity(i, delta_s)
    tension = np.load(f"sigma_{i}.npy")
    maximum_curvature = get_maximum_curvature(i)


    # DOES NOT need to be saved
    # fig, axes = create_self_similar_plots(
    #     [tension, curvature, vorticity],  # SS quantities
    #     [delta_s, M, L],  # "space" information
    #     [delta_t, N],  # "time" information
    #     maximum_curvature,  # max curvature
    # )

    # 
    # titles = ["Curvature", "Vorticity", "Tension"]
    # for axis, title in zip(axes, titles):
    #     axis.set_title(
    #         title,
    #         fontsize=20,
    #         fontweight="bold",
    #     )
    #     axis.axis("off")
    # fig.tight_layout()

    # os.chdir(original_path)
    # title = "curvature_vorticity_tension.png"
    # print(f"Figure saved as {title} ")
    # plt.savefig(title, pad_inches=0)

    # FITTING STUFF

    # variables used in the function
    # probably a bad idea to copy-paste code instead of rewriting the function
    # to accept the variables as arguments and avoid mismatched versions
    t = np.array(range(N)) * delta_t
    s = np.array(range(M)) * (delta_s / L * 2 * np.pi)

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    T -= delta_t
    blow_up_i = int(T / delta_t)
    start_i = int(15 / delta_t)
    tau_slice = slice(start_i, blow_up_i)
    tau = T - t[tau_slice]  # time until blowup time

    j = M // 4  # blow up element
    width = 5
    s_slice = slice(j-width, j+width+1)

    central_beta = 1.5
    refinement = 0.05
    number = 1000
    # DO NOT FORGET to change the precision on f-strings to save
    # distinct images for the video

    # After grabbing the data go to your own folder
    try:
        os.chdir(original_path)
        os.mkdir(f"beta_{central_beta}_ref_{refinement}_N_{number}")
    except FileExistsError:
        pass
    finally:
        os.chdir(f"beta_{central_beta}_ref_{refinement}_N_{number}")
        print(f"Now working in and saving to {os.getcwd()}")


    for beta in [central_beta-refinement+(2*i/number)*refinement
                 for i in range(number+1)]:

        xi = np.outer(s[s_slice], tau ** (-beta))

        # all of this data is log'd compared to the original
        compensated_tension = np.log(
            tension[s_slice, tau_slice]
            * np.broadcast_to(
                (tau**(2-2*beta)), tension[s_slice, tau_slice].shape
            )
        )
        compensated_curvature = np.log(
            curvature[s_slice, tau_slice]
            * np.broadcast_to(tau**(beta), curvature[s_slice, tau_slice].shape)
        )
        compensated_vorticity = np.log(
            abs(
                vorticity[s_slice, tau_slice]
                * np.broadcast_to(tau, vorticity[s_slice, tau_slice].shape)
            )
        )

        xi_lower = 1e1 
        xi_upper = 1e5
        xi_mask = np.logical_and(xi >= xi_lower, xi <= xi_upper)
        vorticity_mask = compensated_vorticity >= -20
        mask = np.logical_and(xi_mask, vorticity_mask)
        masked_xi = np.log(xi[mask])
        masked_tension = compensated_tension[mask]
        masked_vorticity = compensated_vorticity[mask]
        masked_curvature = compensated_curvature[mask]

        # could add full info and get the total residuals
        tension_opt, tension_cov        = curve_fit(lin_func, masked_xi, masked_tension)
        vorticity_opt, vorticity_cov    = curve_fit(lin_func, masked_xi, masked_vorticity)
        curvature_opt, curvature_cov    = curve_fit(lin_func, masked_xi, masked_curvature)

        xi_space = np.linspace(masked_xi.min(), masked_xi.max(), 100)
        # print(xi_space[0], xi_space[-1])

        scale = 2
        ss_fig, ss_axes = plt.subplots(
            1,
            3,
            figsize=(6 * scale, 3 * scale),
            subplot_kw=dict(
                box_aspect=1,
            ),
        )
        masked_quantities = [masked_curvature, masked_vorticity, masked_tension]
        opt_params = [curvature_opt, vorticity_opt, tension_opt]
        for (quantity, ss_axis, opt) in zip(masked_quantities, ss_axes, opt_params):
            ss_axis.scatter(
                    np.exp(masked_xi), 
                    np.exp(quantity), 
                    s=2, 
                    color="black", 
                    alpha=0.5)
            ss_axis.loglog(
                    np.exp(xi_space),
                    np.exp(lin_func(xi_space, opt[0], opt[1])),
                    linestyle="dashed",
                    color="red",
            )
        # print("curvature", f"{curvature_opt[0]:.2f} pm {np.sqrt(curvature_cov[0][0]):.2f}")
        # print("vorticity", f"{vorticity_opt[0]:.2f} pm {np.sqrt(vorticity_cov[0][0]):.2f}")
        # print("tension", f"{tension_opt[0]:.2f} pm {np.sqrt(tension_cov[0][0]):.2f}")

        ss_fig.suptitle(fr"$\beta$={beta:.4f}")
        titles = [
            f"Curavture: {curvature_opt[0]:.2f} pm {np.sqrt(curvature_cov[0][0]):.2f}",
            f"Vorticity: {vorticity_opt[0]:.2f} pm {np.sqrt(vorticity_cov[0][0]):.2f}",
            f"Tension: {tension_opt[0]:.2f} pm {np.sqrt(tension_cov[0][0]):.2f}"
            ]
        formulas = [r"$\tau^{\beta}\kappa$", 
                    r"$\beta \xi \tau^{\beta} \kappa$", 
                    r"$\tau^{2-2\beta}\sigma$"]
        for ss_axis, formula, title in zip(ss_axes, formulas, titles):
            ss_axis.set_title(
                title,
                fontsize=16,
                fontweight="bold",
            )
            ss_axis.set_ylabel(formula)
            ss_axis.set_xlabel(r"Self-similar variable $\xi$")
            set_aspect_ratio_log(ss_axis, 1)

        ss_fig.tight_layout()

        title = f"curvature_vorticity_tension_ss_{beta:.4f}.png"
        print(f"Figure saved as {title} ")
        plt.savefig(title, pad_inches=0)
        plt.close()
