import numpy as np

from non_css_colour_codes.hexagonal_toric_colour_code import HexagonalToricColourCode
from morphing_qec_circuits.misc import sample_logical_flips
from surface_sim.setups import IncomingNoiseSetup
from surface_sim.models import IncomingDepolNoiseModel

from mle_decoder import MLEDecoder


output_file_name = "test_output"

d = 4
T = 1
p = 0.005



target_flips = 10000
batch_size = 10
max_time = 10

results_list = []

noise_setup = IncomingNoiseSetup()
noise_setup.set_var_param("prob", p)
noise_model_generator = lambda qubit_dictionary, noise_setup: IncomingDepolNoiseModel(qubit_dictionary, noise_setup)

if d%2 == 0:
    i = d//2
    code = HexagonalToricColourCode([[int(round(1.5*i + 0.5*(i%2))), (i%2)],[-(i%2), int(round(1.5*i + 0.5*(i%2)))-(i%2)]])
    code.compile_superdense_circuit()
    my_circuits_list = [code.circuit_specifications[0].get_XZ_memory_circuit(noise_setup, T, noise_model_generator=noise_model_generator)]
    circuit_names = ["CSS_incoming"]
else:
    i = (d+1)//2
    code = HexagonalToricColourCode([[i,(i-1)//2],[-((i-1)//2), i - ((i-1)//2)]])
    code.compile_superdense_circuit()
    my_circuits_list = [code.circuit_specifications[0].get_XZ_memory_circuit(noise_setup, T, noise_model_generator=noise_model_generator)]
    circuit_names = ["non_CSS_incoming"]

for i in range(len(my_circuits_list)):
    my_circuit = my_circuits_list[i]
    my_sampler = my_circuit.compile_detector_sampler()
    my_dem = my_circuit.detector_error_model()
    my_decoder = MLEDecoder(my_dem)
    results = sample_logical_flips(my_sampler,
                                   my_decoder,
                                   XZ_detector_indices = {},
                                   target_flips = target_flips,
                                   batch_size = batch_size,
                                   max_time = max_time,
                                   separate_XZ = False,
                                  )
    results_list.append(results)

log_p_str = np.format_float_positional(np.log10(p), unique = True)
to_write = ""
to_write += f"d={d}\nincoming_noise\nlog_p={log_p_str}\n\n\n"
for i in range(len(my_circuits_list)):
    to_write += "\ncircuit=" + circuit_names[i]
    to_write += "\nflips=" + str(results_list[i][0])
    to_write += "\nshots=" + str(results_list[i][1]) + "\n"
with open(output_file_name + ".txt", "w") as file:
    file.write(to_write)
    