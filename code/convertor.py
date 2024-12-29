import numpy as np
import os

os.chdir("data_for_ds_2.00e-03_dt_0.0002_N_125000_nu_0.00e+00")
variable = np.load("cusp_coordinates_1.npy")
np.savetxt("cusp_coordinates_1.csv", variable, delimiter=",")
