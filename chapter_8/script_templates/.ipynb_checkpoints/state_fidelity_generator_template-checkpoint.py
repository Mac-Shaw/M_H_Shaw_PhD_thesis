from qutip import *
import numpy as np
import os

from gkp_fock_sims.GKP_state_functions import biased_gkp_codewords
from gkp_fock_sims.GKP_gate_functions import polynomial_phase_gate, gate_library
from gkp_fock_sims.GKP_measurement_functions import rect_P_ms_from_files
from gkp_fock_sims.helper_functions import state_fidelity

input_dir = ""
output_file_name = ""
d = 300

a_list = []
n_bars = np.arange(2,20.5,0.5)
gate = gate_library["T"]
noisy_QEC = True
truncation_dimension_must_match = True

Delta_array = 1/np.sqrt(2*np.array(n_bars)+1)
params_dict = {}
for file in os.listdir(input_dir):
    if file.endswith("_info.txt"):
        with open(input_dir + "/" + file, "r") as f:
            split_file = f.read().split("\n")
        if split_file[0][4:] == "1200":
            a = np.float64(split_file[1][4:])
            sigma = np.float64(split_file[2][8:])
            pauli_type = "X" if file.find("X") >= 0 else "Z"
            params_dict[(1200, a, sigma, pauli_type)] = input_dir + "/" + file[:-9] + ".npy"

state_fidelities = state_fidelity(d,
                                                  Delta_array,
                                                  [gate],
                                                  np.array(a_list),
                                  Qobj([[1],[1]])/np.sqrt(2),
                                                  measurement_files_dict = params_dict,
                                                  only_measurements_from_files = True,
                                                  truncation_dimension_must_match = truncation_dimension_must_match,
                                                  noisy_QEC = noisy_QEC,
                                                  )

np.save(output_file_name + ".npy", state_fidelities)
np.save(output_file_name + "_a_list.npy", np.array(a_list))
np.save(output_file_name + "_n_bars.npy", np.array(n_bars))

info_str = f"D = {d}\n"
info_str += "gate = " + gate[-1]
with open(output_file_name + "_info.txt", "w") as file:
    file.write(info_str)
