import matplotlib.pyplot as plt
from matplotlib import rc
from scipy.optimize import curve_fit
from functions import *
from parameters import *
from SS_plotter import main

rc('font', **{'family': 'serif', 'serif': ['Computer Modern']})
rc('text', usetex=True)

# Purpose is to recreate the self-similar plots and
# Fit for the exponents


def lin_func(x, a, b):
    return a * x + b


if __name__ == "__main__":
    central_beta = 1.500
    refinement = 0.001
    number = 1000

    # Make arrays to track fitting residuals
    curvature_residuals = np.empty(number + 1)
    vorticity_residuals = np.empty(number + 1)
    tension_residuals = np.empty(number + 1)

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

    for i in range(number + 1):
        beta = central_beta + refinement * (i - number // 2)
        residual_counter = i
        cr, vr, tr = main(
            beta, r, curvature, vorticity, tension, maximum_curvature, saveloc
        )
        curvature_residuals[residual_counter] = cr
        vorticity_residuals[residual_counter] = vr
        tension_residuals[residual_counter] = tr

    plt.plot(
            central_beta + refinement * (np.arange(number + 1) - number // 2 ),
            curvature_residuals,
            label="Curvature residuals",
            color="black",
            linestyle="solid",
            )
    plt.plot(
            central_beta + refinement * (np.arange(number + 1) - number // 2 ),
            vorticity_residuals,
            label="Vorticity residuals",
            color="black",
            linestyle="dashed",
            )
    plt.plot(
            central_beta + refinement * (np.arange(number + 1) - number // 2 ),
            tension_residuals,
            label="Tension residuals",
            color="black",
            linestyle="dotted",
            )

    minima_location = np.array(
            [
                curvature_residuals.argmin(), 
                vorticity_residuals.argmin(), 
                tension_residuals.argmin(),
                ]
            )
    minima = np.array([curvature_residuals.min(),
                       vorticity_residuals.min(),
                       tension_residuals.min(),
                       ]
                      )

    plt.scatter(
            central_beta + refinement * (minima_location - number // 2 ),
            minima,
            color="black",
            label="Minima",
            )

    plt.title("Normalized residual vs Beta")
    plt.xlabel(r'Beta $\beta$')
    plt.ylabel('Normalized residual')
    plt.legend()
    plt.savefig("residual_plot.eps", pad_inches=0)
    #plt.show()

    print("\n\n\n")

    print("Beta with least orthogonal distance to line")
    print(
        f"Curvature: {central_beta + refinement * (curvature_residuals.argmin() - number//2)}"
    )
    print(
        f"Vorticity: {central_beta + refinement * (vorticity_residuals.argmin() - number//2)}"
    )
    print(
        f"Tension : {central_beta + refinement * (tension_residuals.argmin() - number//2)}"
    )

    print("\nRange of residuals")
    print(f"Curvature: {np.ptp(curvature_residuals)}")
    print(f"Vorticity: {np.ptp(vorticity_residuals)}")
    print(f"Tension: {np.ptp(tension_residuals)}")

    print("\nStd of residuals")
    print(f"Curvature: {np.std(curvature_residuals)}")
    print(f"Vorticity: {np.std(vorticity_residuals)}")
    print(f"Tension: {np.std(tension_residuals)}")

    print("\nMean of residuals")
    print(f"Curvature: {np.mean(curvature_residuals)}")
    print(f"Vorticity: {np.mean(vorticity_residuals)}")
    print(f"Tension: {np.mean(tension_residuals)}")

    print("\nResiduals")
    print(f"Curvature: {(curvature_residuals)}")
    print(f"Vorticity: {(vorticity_residuals)}")
    print(f"Tension: {(tension_residuals)}")

    total_residual = (
        curvature_residuals  # / np.log(masked_curvature.max())
        + vorticity_residuals  # / np.log(masked_vorticity.max())
        + tension_residuals  # / np.log(masked_tension.max())
    )
    start_beta = central_beta - number // 2 * refinement
    best_beta = start_beta + refinement * total_residual.argmin()

    # print(f"Least total residual beta={best_beta}")
    # print(curvature_residuals)
    # print(vorticity_residuals)
    # print(tension_residuals)
