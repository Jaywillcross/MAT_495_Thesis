import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from functions import *
from parameters import *
from SS_plotter import main

# Purpose is to recreate the self-similar plots and
# Fit for the exponents


def lin_func(x, a, b):
    return a * x + b


if __name__ == "__main__":
    central_beta = 1.500
    refinement = 0.005
    number = 20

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

    print("\nStd of residuals")
    print(f"Curvature: {np.std(curvature_residuals)}")
    print(f"Vorticity: {np.std(vorticity_residuals)}")
    print(f"Tension: {np.std(tension_residuals)}")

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
