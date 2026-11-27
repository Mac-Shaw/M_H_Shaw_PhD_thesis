import numpy as np
import stim
from copy import deepcopy
from surface_sim.models import CircuitNoiseModel, NoiselessModel
from scipy.stats import norm

def tableau_to_pauli_dict(tableau):
    if np.shape(tableau)[1] % 2 != 0:
        raise Exception("tableau should have even number of columns!")
    n_qubits = np.shape(tableau)[1] // 2
    ops, paulis = np.nonzero(tableau)
    op_dicts = []
    for i in range(np.shape(tableau)[0]):
        pauli_list = paulis[ops == i]
        my_dict = {pauli: [] for pauli in ["X", "Y", "Z"]}
        for pauli in pauli_list:
            if pauli < n_qubits:
                if (pauli+n_qubits) in pauli_list:
                    my_dict["Y"].append(int(pauli))
                else:
                    my_dict["X"].append(int(pauli))
            else:
                if (pauli-n_qubits) in pauli_list:
                    continue
                else:
                    my_dict["Z"].append(int(pauli-n_qubits))
        op_dicts.append(my_dict)
    return op_dicts
    
def stim_MPP_to_h_matrix(stim_circuit_str, self_dual = False):
    #setting self_dual = True automatically adds the "Z" stabiliser for every MPP instruction,
    #   obtained by applying HS^dag to every Pauli in the stabiliser.
    split_str = stim_circuit_str.split("\n")
    MPPs = []
    for line in split_str:
        if len(line) > 4:
            if line[:4] == "MPP ":
                MPPs.append(line)
    parity_check_matrix = []
    n_qubits = max([int(qubit_index[1:]) for MPP in MPPs for qubit_index in MPP[4:].split("*")]) + 1
    for MPP in MPPs:
        pauli_terms_list = MPP[4:].split("*")
        to_append_1 = [0 for _ in range(2*n_qubits)]
        to_append_2 = [0 for _ in range(2*n_qubits)]
        for pauli_term in pauli_terms_list:
            pauli_type = pauli_term[0]
            qubit_number = int(pauli_term[1:])
            if pauli_type == "X":
                to_append_1[qubit_number] = 1
                to_append_2[qubit_number] = 1
                to_append_2[qubit_number + n_qubits] = 1
            elif pauli_type == "Y":
                to_append_1[qubit_number] = 1
                to_append_1[qubit_number + n_qubits] = 1
                to_append_2[qubit_number + n_qubits] = 1
            elif pauli_type == "Z":
                to_append_1[qubit_number + n_qubits] = 1
                to_append_2[qubit_number] = 1
            else:
                raise Exception("bruh")
        parity_check_matrix.append(to_append_1)
        if self_dual:
            parity_check_matrix.append(to_append_2)
    h_temp = np.array(parity_check_matrix).astype(int)
    h = h_temp[:,np.any(h_temp!=0, axis = 0)]
    return h

def valid_parity_check_matrix(h):
    if np.shape(h)[1] % 2 != 0:
        raise Exception("tableau should have even number of columns!")
    n_qubits = np.shape(h)[1] // 2
    omega = np.block([[np.zeros((n_qubits,n_qubits)), np.eye(n_qubits)],[np.eye(n_qubits), np.zeros((n_qubits,n_qubits))]]).astype(int)
    return np.all((h @ omega @ h.T)%2 == 0)
    
def qubit_index_to_rec_no(qubit_indices, stim_circuit):
    if type(stim_circuit) == "str":
        stim_circuit = stim.Circuit(stim_circuit)
    if type(qubit_indices) == "int":
        qubit_indices = [qubit_indices]
    num_measurements = 0
    positive_recs = [[] for _ in range(len(qubit_indices))]
    for instruction in stim_circuit:
        if instruction.name[0] == "M":
            targets = [target.qubit_value for target in instruction.targets_copy()]
            for i in range(len(qubit_indices)):
                qubit_index = qubit_indices[i]
                if qubit_index in targets:
                    positive_recs[i].append(num_measurements + targets.index(qubit_index))
            num_measurements += len(targets)
    
    return [[rec - num_measurements for rec in positive_rec] for positive_rec in positive_recs]
    
def qubit_index_to_detector(round_1_qubit_indices, round_2_qubit_indices, stim_circuit):
    recs = qubit_index_to_rec_no(round_1_qubit_indices + round_2_qubit_indices, stim_circuit)
    detector_str = "DETECTOR"
    for i in range(len(round_1_qubit_indices)):
        detector_str += f" rec[{recs[i][0]}]"
    for i in range(len(round_1_qubit_indices), len(recs)):
        detector_str += f" rec[{recs[i][1]}]"
    return detector_str
    
def qec_circuit_to_XZ_memory_experiment(
        qec_circuits,
        coordinate_circuit,
        detector_circuits,
        logical_operator_basis,
        noise_setup,
        T,
        noise_model_generator=lambda noise_setup, qubit_dictionary: CircuitNoiseModel(
            noise_setup, qubit_dictionary
            ),
        ):
    """
    A bit hacky just for my purposes right now. Assumes the qec_detectors are given explicitly, but not the observable instructions.
    qec_circuit should not have any noise on it. It should end in a tick.
    logical_operator_basis is a dictionary of "X" and "Z"-type operators each of which should either be a list of stim.PauliString objects,
        or a numpy or galois.GF(2) array with operators as rows in tableau format.
    12:05 17/07 I've written the whole thing, in principle it should work, but have not done any bug testing. So set up the temp_test.py thing and then get going.
    """
    if type(qec_circuits) != list:
        qec_circuits = [qec_circuits]
    if type(detector_circuits) != list:
        detector_circuits = [detector_circuits]
    n_qubits = []
    for qec_circuit in qec_circuits:
        if type(qec_circuit) == str:
            qec_circuit = stim.Circuit(qec_circuit)
        if type(qec_circuit) != stim.Circuit:
            raise TypeError(f"Each element of qec_circuits must be str or stim.Circuit, but is instead type {type(qec_circuit)}")
        n_qubits.append(qec_circuit.num_qubits)
    n_qubits = max(n_qubits)
    if type(coordinate_circuit) == str:
        coordinate_circuit = stim.Circuit(coordinate_circuit)
        if type(qec_circuit) != stim.Circuit:
            raise TypeError(f"coordinate_circuit must be str or stim.Circuit, but is instead type {type(coordinate_circuit)}")
    for detector_circuit in detector_circuits:
        if type(detector_circuit) == str:
            detector_circuit = stim.Circuit(detector_circuit)
        if type(qec_circuit) != stim.Circuit:
            raise TypeError(f"Each element of detector_circuits must be str or stim.Circuit, but is instead type {type(detector_circuits)}")
        
    if T < 1:
        raise ValueError("T is too small for the mall, make him bigger")
    
    n_logicals = len(logical_operator_basis["X"])

    qubit_dictionary = {str(i): i for i in range(n_qubits)}
    all_qubits_dictionary = {str(i): i for i in range(n_qubits + n_logicals)}
    noise_model = noise_model_generator(noise_setup, qubit_dictionary)
    noiseless_model = NoiselessModel(all_qubits_dictionary)
    tick = noiseless_model.tick()
    
    noisy_qec_circuits = [stim.Circuit() for _ in range(len(qec_circuits))]
    non_idle_list = []
    reset_lists = [[]]
    currently_resetting = True
    unitary_qec_circuits = [stim.Circuit()]
    for j in range(len(qec_circuits)):
        for instruction in qec_circuits[j]:
            if instruction.name  == "R":
                if not currently_resetting:
                    reset_lists.append([])
                    unitary_qec_circuits.append(stim.Circuit())
                    currently_resetting = True
                reset_lists[-1] += [i.qubit_value for i in instruction.targets_copy()]
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.reset([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "RX":
                if not currently_resetting:
                    reset_lists.append([])
                    unitary_qec_circuits.append(stim.Circuit())
                    currently_resetting = True
                reset_lists[-1] += [i.qubit_value for i in instruction.targets_copy()]
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.reset_x([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "RY":
                if not currently_resetting:
                    reset_lists.append([])
                    unitary_qec_circuits.append(stim.Circuit())
                    currently_resetting = True
                reset_lists[-1] += [i.qubit_value for i in instruction.targets_copy()]
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.reset_y([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "M":
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.measure([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "MX":
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.measure_x([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "MY":
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.measure_y([str(i.qubit_value) for i in instruction.targets_copy()])
            elif instruction.name == "H":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.hadamard([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "S":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.s_gate([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "S_DAG":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.s_dag_gate([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "XCX":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.xcx([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "XCY":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.xcy([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "XCZ":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.xcz([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "YCX":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.ycx([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "YCY":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.ycy([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "YCZ":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.ycz([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "CX":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.cnot([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "CY":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.cy([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "CZ":
                currently_resetting = False
                non_idle_list += [i.qubit_value for i in instruction.targets_copy()]
                noisy_qec_circuits[j] += noise_model.cphase([str(i.qubit_value) for i in instruction.targets_copy()])
                unitary_qec_circuits[-1].append(instruction)
            elif instruction.name == "TICK":
                noisy_qec_circuits[j] += noise_model.idle([str(i) for i in range(n_qubits) if not i in non_idle_list])
                if currently_resetting:
                    noisy_qec_circuits[j] += noise_model.incoming_noise([str(i) for i in range(n_qubits) if not i in non_idle_list])
                non_idle_list = []
                noisy_qec_circuits[j] += noise_model.tick()
            else:
                raise NotImplementedError(f"A qec_circuit has an instruction {instruction.name} that I wasn't expecting!")
                
    
    backpropagated_logicals = deepcopy(logical_operator_basis)
    for i in range(T+2*len(qec_circuits)-1,-1,-1):
        for pauli in ["X", "Z"]:
            for j in range(n_logicals):
                post_reset_operator = backpropagated_logicals[pauli][j].before(unitary_qec_circuits[i%len(qec_circuits)])
                for reset_qubit in reset_lists[i%len(qec_circuits)]:
                    post_reset_operator[reset_qubit] = 0
                backpropagated_logicals[pauli][j] = post_reset_operator
                
    max_x = -np.inf
    min_y = np.inf
    max_y = -np.inf
    for instruction in coordinate_circuit:
        coords = instruction.gate_args_copy()
        max_x = max(max_x, coords[0])
        min_y = min(min_y, coords[1])
        max_y = max(max_y, coords[1])

    delta_y = max_y - min_y + 1
    
    delta_y = max_y - min_y + 1
    
    extra_coordinate_circuit = stim.Circuit()
    for i in range(n_logicals):
        extra_coordinate_circuit.append("QUBIT_COORDS", i + n_qubits, [max_x+1-((max_x+min_y)%1)+(i//delta_y), min_y+(i%delta_y)])
            
    circ = coordinate_circuit
    circ += extra_coordinate_circuit
    
    # The noiseless part of the circuit. To be safe, after the Bell state is prepared, all the qec_circuits are run once each.
    
    circ += noiseless_model.reset_x(
        [str(i) for i in range(n_qubits, n_qubits + n_logicals)]
    )
    circ += noiseless_model.reset_z([str(i) for i in range(n_qubits)])
    
    circ += tick
    for i in range(n_logicals):
        circ.append(stim.CircuitInstruction("MPP", stim.target_combined_paulis(backpropagated_logicals["Z"][i])))
        circ.append(stim.CircuitInstruction("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], [i + n_logicals]))
        circ += tick
        
    for i in range(n_logicals):
        for j in range(len(backpropagated_logicals["X"][i])):
            qubit_Pauli_op = backpropagated_logicals["X"][i][j]
            if qubit_Pauli_op != 0:
                Pauli_str = ["I", "X", "Y", "Z"][qubit_Pauli_op]
                circ.append(stim.CircuitInstruction("C" + Pauli_str, [n_qubits + i, j]))
        circ += tick
    
    for i in range(len(qec_circuits)):
        circ += qec_circuits[i]

    # perfect Bell state prepared, now run T cycles

    repeated_circ = stim.Circuit()
    for i in range(len(qec_circuits)):
        repeated_circ += noisy_qec_circuits[i]
        repeated_circ += detector_circuits[i]

    circ += repeated_circ * (T//len(qec_circuits))
    
    for i in range(T%len(qec_circuits)):
        circ += noisy_qec_circuits[i]
        circ += detector_circuits[i]
    
    # final noiseless QEC rounds. Again to be safe, all the qec_circuits are run once each.
    # This can sometimes add some detectors that have no support on the noisy part of the circuit,
    #    this is ok though because it doesn't meaningfully change the dem.

    for i in range(len(qec_circuits)):
        circ += qec_circuits[(i+T)%len(qec_circuits)]
        circ += detector_circuits[(i+T)%len(qec_circuits)]

    for i in range(n_logicals):
        for j in range(len(logical_operator_basis["X"][i])):
            qubit_Pauli_op = logical_operator_basis["X"][i][j]
            if qubit_Pauli_op != 0:
                Pauli_str = ["I", "X", "Y", "Z"][qubit_Pauli_op]
                circ.append(stim.CircuitInstruction("C" + Pauli_str, [n_qubits + i, j]))
        circ += tick
    
    circ += noiseless_model.measure_x(
        [str(i) for i in range(n_qubits, n_qubits + n_logicals)]
    )
    for i in range(n_logicals):
        circ.append(
            "OBSERVABLE_INCLUDE", [stim.target_rec(i - n_logicals)], [i]
        )
    circ += tick

    for i in range(n_logicals):
        circ.append(stim.CircuitInstruction("MPP", stim.target_combined_paulis(logical_operator_basis["Z"][i])))
        circ.append(stim.CircuitInstruction("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], [i + n_logicals]))
        circ += tick
    
    return circ


def shots_to_pl(n_flips, n_shots, confidence = 0.99, T_for_scale = 1):
    #T_for_scale = 1 does NOT scale for number of rounds.
    #If you want a logical error per round, put T_for_scale to the number of rounds.
    #Error bars are calculated using a Wilson interval.
    if n_shots == 0:
        return 0, 0, 0
    alpha = 1 - confidence
    z = norm.ppf(1 - alpha/2)
    average = n_flips/n_shots
    middle = (n_flips + z**2/2) / (n_shots + z)
    diff = z/(n_shots+z**2) * np.sqrt(n_flips * (n_shots-n_flips)/n_shots + z**2/4)
    lower_p = average - (middle - diff)
    upper_p = middle+diff - average
    return 1-(1-average)**(1/T_for_scale), 1-(1-lower_p)**(1/T_for_scale), 1-(1-upper_p)**(1/T_for_scale)

def extract_data_from_files(file_names, num_circuits, collate_data = False):
    for file_name in file_names:
        to_append = {}
        with open(file_name, "r") as f:
            file_string = f.read()
        split_string = file_string.split("\n")
        to_append["d"] = int(split_string[0].split("=")[1])
        to_append["T"] = int(split_string[1].split("=")[1])
        to_append["log_p"] = np.float64(split_string[2].split("=")[1])
        to_append["x"] = np.float64(split_string[3].split("=")[1])
        append = True
        if collate_data:
            for data_point in raw_data:
                if np.all([np.abs(to_append[attr] - data_point[attr]) < 10**(-10) for attr in ["d", "T", "log_p", "x"]]):
                    for i in range(4):
                        data_point["flips"][i] += int(split_string[7+4*i].split("=")[1])
                        data_point["shots"][i] += int(split_string[8+4*i].split("=")[1])
                    append = False
                    break
        if append:
            to_append["labels"] = []
            to_append["flips"] = []
            to_append["shots"] = []
            for i in range(num_circuits):
                to_append["labels"].append(split_string[6+4*i].split("=")[1])
                to_append["flips"].append(int(split_string[7+4*i].split("=")[1]))
                to_append["shots"].append(int(split_string[8+4*i].split("=")[1]))
            raw_data.append(to_append)
    return raw_data
    
# functions relating to coordinate transformations for codes on the Loon connectivity
    
def Loon_coords_to_qubit_coords(Loon_coords):
    #Loon_coords should be a list [qubit_type, index] where qubit_type in ["L", "R", "X", "Z"] and index is in Z_28
    qubit_type = Loon_coords[0]
    if not qubit_type in ["L", "R", "X", "Z"]:
        raise Exception("Loon_coords[0] must be L, R, X, or Z!")
    x_power = Loon_coords[1] % 28
    x = 2*(x_power % 6) + {"L": 0, "R": 1, "X": 1, "Z": 0}[qubit_type]
    y = 2*(x_power // 6) + {"L": 1, "R": 0, "X": 1, "Z": 0}[qubit_type]
    #convert this to the coordinates used by my crumble circuits
    if y % 2 == 0:
        X = x + ((x+2)//4)
    else:
        X = x + (x//4) + 0.5
    Y = 5 - 0.5*y
    if X == 0:
        Y += 1
        if Y > 5:
            Y = 1
            X = 10
        else:
            X = 15
    return [X, Y]
    
def circuit_to_coords_list(coords_circuit):
    coords_list = [[] for _ in range(coords_circuit.num_qubits)]
    for instruction in coords_circuit:
        if instruction.name == "QUBIT_COORDS":
            coords_list[instruction.targets_copy()[0].qubit_value] = instruction.gate_args_copy()
    return coords_list
    
def circuit_to_Loon_coords_list(coords_circuit):
    stim_coords_list = circuit_to_coords_list(coords_circuit)
    Loon_coords_list = [[] for _ in range(coords_circuit.num_qubits)]
    for qubit_type in ["L", "R", "X", "Z"]:
        for x_power in range(28):
            qubit_coords = Loon_coords_to_qubit_coords([qubit_type, x_power])
            qubit_index = stim_coords_list.index(qubit_coords)
            Loon_coords_list[qubit_index] = [qubit_type, x_power]
    return Loon_coords_list
    
def translate_qubit(qubit_index, translation, Loon_coords_list):
    #only allows for integer translations for now
    initial_Loon_coords = Loon_coords_list[qubit_index]
    x = translation[0]
    y = translation[1]
    x_power_translation = round(2*x)//2 + round(2*y)*3
    final_Loon_coords = [initial_Loon_coords[0], (initial_Loon_coords[1] + x_power_translation) % 28]
    return Loon_coords_list.index(final_Loon_coords)