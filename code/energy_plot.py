import numpy as np
import matplotlib.pyplot as plt
from functions import *
from matplotlib import rc

# from parameters import *
rc("font", **{"family": "serif", "serif": ["Computer Modern"]})
rc("text", usetex=True)

if __name__ == "__main__":
    # Run from location of script relative to the data

    fig = plt.figure(figsize=(6, 4), layout="constrained")
    axis = fig.add_subplot()
    
    # (delta_s, delta_t, N, nu)
    high_res_parameters = ( 1.0e-3, 0.000025, int(250000), 0.0 ) 
    low_res_parameters = ( 1.0e-3 * 5, 0.000025 * 5, int(250000 / 5), 0.0 ) 

    time_high = np.arange(0, high_res_parameters[2] + 1) * high_res_parameters[1]
    time_low = np.arange(0, low_res_parameters[2] + 1) * low_res_parameters[1] 

    def concatenated_quantity(quantity_name, parameters):
        temp_delta_s, temp_delta_t, temp_N, temp_nu = parameters

        cwd = os.getcwd()
        directory = os.path.join(
            cwd, f"data_for_ds_{temp_delta_s/np.pi:.2e}_dt_{temp_delta_t}_N_{temp_N}_nu_{temp_nu:.2e}"
        )
        os.chdir(directory)

        files = []
        for i in os.listdir():
            if quantity_name in i:
                files.append(i)
        files.sort()

        cated_quantity = np.concatenate( [ np.load(path) for path in files ] )

        os.chdir(cwd)
        return cated_quantity

    # use the blow up time of the high_res one
    t_max_curvature = (
        np.argmax( concatenated_quantity("max_curvature", high_res_parameters) ) 
        * high_res_parameters[1] 
    )
    relative_energy_diff_high = concatenated_quantity("energy", high_res_parameters)
    relative_energy_diff_low = concatenated_quantity("energy", low_res_parameters)
    relative_energy_high = relative_energy_diff_high + 1
    relative_energy_low = relative_energy_diff_low + 1

    axis.plot(time_high, relative_energy_high[:-1], color="black", label=r"$M=1000$")
    axis.plot(time_low, relative_energy_low, color="black", ls="dashed", label=r"$M=200$")
    axis.axvline(t_max_curvature, label=r"Blow up time $T$", ls="dotted", color="black")

    window_size = 0.1
    # axis.set_ylim(
    #     min(1 - window_size, relative_energy_high.min()), 
    #     max(relative_energy_high.max(), 1 + window_size)
    # )

    # axis.set_ylabel(r"Fractional change in energy $\Delta E/E_0$")
    axis.set_ylabel(r"Fractional energy $E/E_0$")
    axis.set_xlabel(r"Time $t$")
    axis.set_title("Fractional energy over time from initial conditions")
    axis.legend()
    plt.savefig("energy_conservation.eps", pad_inches=0)
