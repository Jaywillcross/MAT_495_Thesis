import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rc
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from functions import *
from parameters import N_limit

# from parameters import *

rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

if __name__ == "__main__":
    # Run from location of script relative to the data
    try:
        original_path = os.getcwd()
        change_directory()
    except OSError as error:
        print("Check that the parameters match an existing simulation.")
        print("The error given was")
        print(error)

    def concatenated_quantity(quantity_name, parameters):
        temp_delta_s, temp_delta_t, temp_N, temp_nu = parameters

        cwd = os.getcwd()
        directory = os.path.join(
            cwd, f"data_for_ds_{temp_delta_s/np.pi:.2e}_dt_{temp_delta_t}_N_{temp_N}_nu_{temp_nu:.2e}"
        )
        try:
            os.chdir(directory)
        except FileNotFoundError as error:
            print(error)
            pass

        files = []
        for i in os.listdir():
            mean_match = (
                    ( ("mean" in i) and ("mean" in quantity_name) ) 
                    or ( ("mean" not in i) and (not "mean" in quantity_name) )
                    )
            max_match = (
                    ( ("max" in i) and ("max" in quantity_name) ) 
                    or ( ("max" not in i) and (not "max" in quantity_name) )
                    )
            mmt_match = (
                    ( ("mmt" in i) and ("mmt" in quantity_name) ) 
                    or ( ("mmt" not in i) and (not "mmt" in quantity_name) )
                    )
            manual_match = mean_match and max_match and mmt_match
            # there has to be a better way to do this if i learned about
            # regular expressions

            if quantity_name != "curvature":
                if quantity_name in i and manual_match:
                    files.append(i)
            else:
                if (quantity_name in i) and ("signed" not in i) and manual_match:
                    files.append(i)
        files.sort()

        # get the right axis depending on the variable 
        # the longest dimension is the time dimension 
        longest_axis = np.argmax( np.load(files[0]).shape )

        cated_quantity = np.concatenate( [ np.load(path) for path in files ], axis=longest_axis )

        os.chdir(cwd)
        return cated_quantity

    parameters = ( 1.0e-3, 0.000025, int(250000), 0.0 ) # (delta_s, delta_t, N, nu)
    delta_s, delta_t, N, nu = parameters
    

    fig, axes = plt.subplots(1, 2, figsize=(6, 4), layout="constrained", sharex=True)

    time = np.linspace(0, N * delta_t, N + 1)

    # use the blow up time of the high_res one
    t_max_curvature = (
            np.argmax( concatenated_quantity("max_curvature", parameters))
            * delta_t 
    )

    curvatures = [
            concatenated_quantity("signed_curvature", parameters),
            concatenated_quantity("curvature", parameters),
            # confusingly, by an old convention, absolute curvature is called
            # just 'curvature' while curvature is called signed curvature
            ]
    titles = ["Total Curvature", "Total Absolute Curvature"]
    for axis, curvature, title in zip(axes, curvatures, titles):
        total_curvature = (
                np.sum(curvature, axis=0)[:-int(curvature.shape[1]/N_limit - 1)] * delta_s
                )
        axis.plot(time, total_curvature / np.pi, color="black")
        axis.set_title(title)
        axis.axvline(
            t_max_curvature, label=r"Blow up time $T$", ls="dotted", color="black"
        )

        axis.yaxis.set_major_formatter(FormatStrFormatter("%g$\pi$"))
        axis.set_xlabel(r"Time $t$")

    axes[0].yaxis.set_major_locator(MultipleLocator(base=1.0))
    axes[1].yaxis.set_major_locator(MultipleLocator(base=2.0))

    os.chdir(original_path)
    plt.savefig("curvatures.eps", pad_inches=0)
