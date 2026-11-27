from morphing_qec_circuits.misc import circuit_distance, distance, uniform_setup, DistanceNoiseModel
from non_css_colour_codes.hexagonal_toric_colour_code import HexagonalToricColourCode



output_file_name = "test_output"

d = 4
T = 1
static_distance = True
circuit_index = 0

i = d//2
code = HexagonalToricColourCode([[int(round(1.5*i + 0.5*(i%2))), (i%2)],[-(i%2), int(round(1.5*i + 0.5*(i%2)))-(i%2)]])
if static_distance:
    h = code.get_parity_check_matrix()
    hx = h[::2, :(h.shape[1]//2)]
    hz = h[1::2, (h.shape[1]//2):]
    dist = distance({"X": hx, "Z": hz}, check_x_and_z = False)
    
    with open(output_file_name + ".txt", "w") as file:
        file.write(f"input distance: {d}\nstatic distance: {round(dist)}")
else:
    code.compile_superdense_circuit()
    code.compile_flagged_circuit()
    code.compile_coffee_bean_circuit()
    noise_setup = uniform_setup(0.01)
    
    noise_model_generator_X = lambda qubit_dictionary, noise_setup: DistanceNoiseModel(qubit_dictionary, noise_setup, "X")
    circuit_X_errors = code.circuit_specifications[circuit_index].get_XZ_memory_circuit(noise_setup, T, noise_model_generator=noise_model_generator_X)
    dist_X = circuit_distance(circuit_X_errors, error_basis = "X")
    
    noise_model_generator_Z = lambda qubit_dictionary, noise_setup: DistanceNoiseModel(qubit_dictionary, noise_setup, "Z")
    circuit_Z_errors = code.circuit_specifications[circuit_index].get_XZ_memory_circuit(noise_setup, T, noise_model_generator=noise_model_generator_Z)
    dist = circuit_distance(circuit_Z_errors, error_basis = "Z", cutoff = dist_X)
    
    with open(output_file_name + ".txt", "w") as file:
        circuit_type = ["superdense", "flagged", "coffee bean"][circuit_index]
        file.write(f"input distance: {d}\ncircuit: {circuit_type}\ncircuit distance: {round(dist)}")