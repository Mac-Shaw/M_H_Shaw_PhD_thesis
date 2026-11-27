from morphing_qec_circuits.misc import circuit_distance, non_CSS_distance, uniform_setup
from surface_sim.models import CircuitNoiseModel
from non_css_colour_codes.hexagonal_toric_colour_code import HexagonalToricColourCode


output_file_name = "test_output"

d = 3
T = 1
static_distance = True
circuit_index = 0

i = (d+1)//2
code = HexagonalToricColourCode([[i,(i-1)//2],[-((i-1)//2), i - ((i-1)//2)]])
if static_distance:
    h = code.get_parity_check_matrix()
    l = code.get_symplectic_logical_basis()
    dist = non_CSS_distance(h, {key.upper(): value for key, value in l.items()})
    
    with open(output_file_name + ".txt", "w") as file:
        file.write(f"input distance: {d}\nstatic distance: {round(dist)}")
else:
    code.compile_superdense_circuit()
    code.compile_flagged_circuit(),
    code.compile_coffee_bean_circuit()
    code.compile_coffee_bean_circuit(orderings = {key: [[[[None, 0, 1], [5, None, 2], [4, 3, None]],[[1, 0, None], [2, None, 5], [None, 3, 4]]]] for key in code.faces.keys()})
    noise_setup = uniform_setup(0.01)
    noise_model_generator = lambda qubit_dictionary, noise_setup: CircuitNoiseModel(qubit_dictionary, noise_setup)
    circuit = code.circuit_specifications[circuit_index].get_XZ_memory_circuit(noise_setup, T, noise_model_generator=noise_model_generator)
    dist = circuit_distance(circuit)
    
    with open(output_file_name + ".txt", "w") as file:
        circuit_type = ["superdense", "flagged", "coffee bean", "coffee bean with reversed second half"][circuit_index]
        file.write(f"input distance: {d}\ncircuit: {circuit_type}\ncircuit distance: {round(dist)}")