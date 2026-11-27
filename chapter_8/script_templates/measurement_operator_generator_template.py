import numpy as np
from gkp_fock_sims.GKP_measurement_functions import write_rect_X_ms, write_rect_Z_ms

D = 1_200
a_list = [1]
n_bars = np.arange(2,20.5,0.5)
Deltas = 1/np.sqrt(2*n_bars+1)

for i in range(len(a_list)):
    sigmas_X = np.sqrt(np.tanh(Deltas**2/2))/a_list[i]
    sigmas_X = np.append(sigmas_X, [0])
    write_rect_X_ms(D, a_list[i], "X_file_name", sigmas = sigmas_X)
    sigmas_Z = np.sqrt(np.tanh(Deltas**2/2)) * a_list[i]
    sigmas_Z = np.append(sigmas_Z, [0])
    write_rect_Z_ms(D, a_list[i], "Z_file_name", sigmas = sigmas_Z)