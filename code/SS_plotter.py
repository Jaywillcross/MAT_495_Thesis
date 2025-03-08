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
        print(error)

    # DOES NOT work with multiple i's or chunked data
    i = 1
    r = np.load(f"r_data_{i}.npy") # just checking
    curvature = np.load(f"curvature_{i}.npy")
    vorticity = np.load(f"vorticity_{i}.npy")
    tension = np.load(f"sigma_{i}.npy")
    maximum_curvature = get_maximum_curvature(i)


    # FITTING STUFF

    # variables used in the function
    # probably a bad idea to copy-paste code instead of rewriting the function
    # to accept the variables as arguments and avoid mismatched versions
    beta = (3/2)

    t = np.array(range(N)) * delta_t
    s = np.array(range(M)) * (delta_s / L * 2 * np.pi)

    blow_up_i = maximum_curvature.argmax()  # index of the blowup
    T = blow_up_i * delta_t  # blowup time
    T -= delta_t
    blow_up_i = int(T / delta_t)
    start_i = int(13 / delta_t)
    tau_slice = slice(start_i, blow_up_i)
    tau = T - t[tau_slice]  # time until blowup time

    j = M // 2  # blow up element # WHY IS j=M//2 GOOD FOR CURVATURE AND TENSION ONLY???
    width = 4
    s_slice = slice(j-width, j+width+1)
    plt.plot(r[0, :, 16960], r[1, :, 16960])
    plt.plot(r[0, s_slice, 16960], r[1, s_slice, 16960], "o")
    plt.show()
    # M // 1000  # how many elements to each side of the blow up element is
    # considered to be 'within the vicinity of' of it. M // 64 is the same as
    # L / 64 away or between 3pi/32 and 5pi/32 for L = 2pi

    # THIS might be the problem
    # Does order matter?
    xi = np.outer(s[s_slice], tau ** (-beta))

    compensated_tension = (
        tension[s_slice, tau_slice]
        * np.broadcast_to(
            (tau**(2-2*beta)), tension[s_slice, tau_slice].shape
        )
    )
    compensated_curvature = (
        curvature[s_slice, tau_slice]
        * np.broadcast_to(tau**(beta), curvature[s_slice, tau_slice].shape)
    )
    compensated_vorticity = (
        np.abs(
            vorticity[s_slice, tau_slice]
            * np.broadcast_to(tau, vorticity[s_slice, tau_slice].shape)
        )
    )

    xi_lower = 1e1
    xi_upper = 1e5
    xi_mask = np.logical_and(xi >= xi_lower, xi <= xi_upper)
    vorticity_mask = compensated_vorticity >= 10**(-10)
    mask = np.logical_and(xi_mask, vorticity_mask)
    masked_xi = xi[mask]
    masked_tension = compensated_tension[mask]
    masked_vorticity = compensated_vorticity[mask]
    masked_curvature = compensated_curvature[mask]

    tension_opt, tension_cov        = curve_fit(lin_func, np.log(masked_xi), np.log(masked_tension)     )
    vorticity_opt, vorticity_cov    = curve_fit(lin_func, np.log(masked_xi), np.log(masked_vorticity)   )
    curvature_opt, curvature_cov    = curve_fit(lin_func, np.log(masked_xi), np.log(masked_curvature)   )

    xi_space = np.linspace(masked_xi.min(), masked_xi.max(), 100)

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
                masked_xi, 
                quantity, 
                s=2, 
                color="black", 
                alpha=0.5)
        ss_axis.loglog(
                xi_space,
                np.exp(lin_func(np.log(xi_space), opt[0], opt[1])),
                linestyle="dashed",
                color="red",
        )
    print("curvature", f"{curvature_opt[0]} pm {np.sqrt(curvature_cov[0][0])}")
    print("vorticity", f"{vorticity_opt[0]} pm {np.sqrt(vorticity_cov[0][0])}")
    print("tension", f"{tension_opt[0]} pm {np.sqrt(tension_cov[0][0])}")

    titles = ["Compensated curvature", "Compensated vorticity", "Compensated tension"]
    formulas = [r"$\tau^{\beta} \kappa$", 
                r"$\tau \omega$", 
                r"$\tau^{2-2\beta} \sigma$"]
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

    os.chdir(original_path)
    title = f"curvature_vorticity_tension_ss_{beta}.png"
    print(f"Figure saved as {title}")
    plt.savefig(title, pad_inches=0)
