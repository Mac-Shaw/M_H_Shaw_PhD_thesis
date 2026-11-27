import numpy as np
import stim
from copy import deepcopy
from surface_sim.models import CircuitNoiseModel
from collections import Counter
from morphing_qec_circuits.misc import qec_circuit_to_XZ_memory_experiment

class SuperdenseCircuitSpecifications:
    """
    Trying to get the balance between generality and simplicity.
    For the superdense circuits, only allowing things where each face measures one stabiliser and then the next.
    
    Attributes:
        measure_pauli_types (dict(any: list(list(str or int or NoneType)):
            A dictionary with each key corresponding to the name of a face in the colour code.
            Each item of the dictionary is a list representing the QEC circuits that will be run in succession.
            Each item is a list of length 2 representing the Pauli operators that are measured in each half of the superdense circuit.
            The elements of this list can be a string "i", "x", "y" or "z".
        orderings (dict(any: list(list(list(any))))):
            A dictionary with each key corresponding to the name of a face in the colour code.
            Each item of the dictionary is a list representing the QEC circuits that will be run in succession.
            Each item is a list of length 2 representing the order in which the vertices of the face are interacted with.
            Each item of this list is itself a list of length 2 corresponding to the two ancilla qubits in each face.
            The elements of this list can be a vertex or None (skip this layer).
        num_pauli_rounds (int):
        num_orderings (int):

    18:42 04/05/2026 TO DO:
        1. Do the GitHub stuff for my morphing_qec_circuits code.
        2. Run 4 memory experiments: code capacity, phenomenological, SI1000 (alternating superdense), SI1000 (the whole shebang, perhaps this is optional).
            Maybe do MW decoding at high p and then Belief Find for low p??? Or GARI? Probs not relay, seems like a pain. Something quick in any case.
        3. Test the initialisation ideas: the yolo approach and the LPU approach. (ofc requires designing and writing code for the LPU approach)
        4. Theory to think about:
            a) Circuit-level distance proofs (alternating superdense for example shouldn't be too hard???)
            b) initialisation/measurement: any clear reason why the other methods don't work?
        
    Old TO DO's below just for historicity.
    17:27 21/08 TO DO, with a few edits in the plan at 14:18 27/08
        (All of this is just a part of point 3 in my 08/08 to do list)
            1. DONE Write all the simple methods that allow you to construct SuperdenseCircuitSpecifications and like, add vertices, faces, check properness, etc etc.
            2. DONE Write the methods that actually generate the stim circuits (get_coordinate_circuit, get_qec_circuits, get_detector_circuits, I think that's it?)
            3. DONE Tidy everything up and fix the helper_functions guy so that at this point I should be able to hard-code a superdense circuit and obtain a memory experiment using all the methods I have.
            4. DONE Write the methods of HexagonalToricColourCode that generate SuperdenseCircuitSpecifications.
            5. Set up the experiments I want to run on the hexagonal toric colour codes. The following parameters are interesting:
                Noise models:
                    a) code capacity noise - to do this need to add some model.incoming_noise() things, then use the IncomingNoise noise model from Marc
                    b) phenomenological noise
                    c) circuit-level (uniform/SI1000) noise
                For the circuit-level noise simulations, there are two interesting toggles to switch, giving rise to four different circuits:
                    a) whether or not to cycle through the checks each round (x->y->z)
                    b) whether or not to swap data and ancilla qubits - this is kinda non-trivial in the superdense circuits, was I really thinking about this right?
                There are also tricky questions about initialisation and measurement.
                    z) Just test the memory, and do ideal logical Bell state prep and measurement ("obviously" the easiest for now)
                    a) The "yolo" approach, just prepare and measure in Z and "cop" the SPAM errors and extract a logical memory error rate anyway.
                    b) The LPU approach, let's put this in the "later" bucket for now.
                    c) Do any of our other crazy ideas work? Let's put this in the "way later" bucket for now.
                Decoders:
                    a) BP-OSD (more accurate apparently?)
                    b) BeliefFind (quicker apparently?) - again, 2026 Mac here, how the heck is Union Find meant to decode the colour code???
                Also need to check circuit-level distance more. 
            6. Actually decide which of this massive list of things that I'm actually going to crank through, and get them running.
                Questions to answer that may help focus the simulations to run:
                    a) What is the threshold of the rotated colour code family, and how does it compare to standard versions of the colour code?
                        - For this I probs want to run all the noise models, for a variety of distances, but just for the best circuit and/or fastest decoder that I know.
                    b) How do the various circuit tricks affect the performance of the code? What is the circuit-distance of each of them?
                        - This can be answered with not as much numerics as you'd think. I'll need to do it before running threshold plots for the circuits I think.
                        - Maybe for small codes I can even throw it at CPLEX?
                    c) Can we still extract a logical error rate even if the initialisation and measurement isn't FT?
                        - Here I can just focus on the most experimentally-relevant circuit and code.
                    d) How does this compare to other codes on Loon?
                        - Will require a little work to get the other codes coded up, but hopefully not too bad since they're all BB codes (toric code/Loon code)
                        - 2026 Mac: not relevant for a paper on this subject.
            7. Tidy up the docs. Should do this while code is running for point 5.
        
    So the above to-do is useful because it's fairly comprehensive. But it's a bit out of order in terms of what I should do chronologically.
    The plan I think should be:
    28/08: bring my Delft laptop in and do a bunch of "boring" things that will help me keep track of everything.
        - create the GitHub for this present code base.
        - Put a bunch of my helper functions from my delft laptop on GitHub and pull onto my IBM laptop (particularly the scripts I run on the cluster and/or use for plotting)
        - One or two of these will require a little bit of tweaking. Like the "IBM" circuit extraction, I think I can write that to be more general quite easily, and then it
            should also cover the toric code which would make my life a lot easier.
        - I also want to like, just fiddle with the error bars cause I've never really felt that one standard deviation is "honest"
        - How to use the IBM cluster lol
    Once that's done, I think the focus should be on getting *some* things running, and then keep working on the coding etc to get the rest of the above questions answered.
    The first cab off the rank can probably be phenomenological noise threshold simulations. Then code capacity (this requires writing a v quick method to generate the stim circuit).
        These would also be a good sanity check that everything so far is working.
    Then I guess I've got to answer the circuit-level questions, starting with the distance, and then moving onto actual full simulations.
    While those are running (I assume it'll take a hot second or two) I can move over to write the outstanding code that I haven't written.
        - Swapping data and ancilla qubits (honestly not sure how annoying this will be)
        - Generating codes from the Loon device
    """
    
    
    def __init__(self, measure_pauli_types = {}, orderings = {}, parent_code = None, orderings_from_indices = True, ancilla_coordinate_offset = (0,0.5)):
        """
        If parent_code is None, then the orderings needs to contain actual vertices (not indices pointing to vertices)
        
        """
        self.parent_code = parent_code
        self.set_measure_pauli_types(measure_pauli_types)
        self.set_orderings(orderings, orderings_from_indices = orderings_from_indices)
        self.set_ancilla_coordinate_offset(ancilla_coordinate_offset)
            
    def set_measure_pauli_types(self, measure_pauli_types):
        if len(measure_pauli_types.values()) == 0:
            self.measure_pauli_types = measure_pauli_types
        else:
            self.num_pauli_rounds = np.lcm.reduce([len(value) for value in measure_pauli_types.values()])
            
            for value in measure_pauli_types.values():
                for qec_round_list in value:
                    if len(qec_round_list) != 2:
                        raise ValueError("Shape of nested lists in measure_pauli_types is invalid.")
                    for qec_half_round_list in qec_round_list:
                        for pauli in qec_half_round_list:
                            if not pauli in ["i", "x", "y", "z"]:
                                raise ValueError(f"Encountered invalid Pauli label {pauli} in measure_pauli_types.")
                x = len(value)
                value *= self.num_pauli_rounds // x
                
            self.measure_pauli_types = measure_pauli_types
    
    def set_orderings(self, orderings, orderings_from_indices = True):
        """
        
        """
        if len(orderings.values()) == 0:
            self.orderings = orderings
        else:
            self.num_orderings = np.lcm.reduce([len(value) for value in orderings.values()])
            
            for key, value in orderings.items():
                x = len(value)
                if x != self.num_orderings:
                    value += [deepcopy(value) for _ in range((self.num_orderings // x) - 1)]
            
            self.num_layers = [[max([len(value[i][j][k]) for value in orderings.values() for k in range(2)]) for j in range(2)] for i in range(self.num_orderings)]
            for key, value in orderings.items():
                for i in range(self.num_orderings):
                    if len(value[i]) != 2:
                        raise ValueError("Shape of nested lists in orderings is invalid.")
                    for j in range(2):
                        if len(value[i][j]) != 2:
                            raise ValueError("Shape of nested lists in orderings is invalid.")
                        for k in range(2):
                            for ell in range(self.num_layers[i][j]):
                                if ell < len(value[i][j][k]):
                                    if (orderings_from_indices) and (value[i][j][k][ell] != None):
                                        value[i][j][k][ell] = self.parent_code.faces[key].vertices[value[i][j][k][ell]]
                                else:
                                    value[i][j][k].append(None)
            
            self.orderings = orderings
            
    def set_ancilla_coordinate_offset(self, ancilla_coordinate_offset):
        if len(ancilla_coordinate_offset) == 2:
            self.ancilla_coordinate_offset = ancilla_coordinate_offset
        else:
            raise ValueError(f"ancilla_coordinate_offset must be an iterable of length 2, but instead had length {len(ancilla_coordinate_offset)}")
        
    def periodicity(self):
        return np.lcm(self.num_pauli_rounds, self.num_orderings)
        
    def is_parallel(self, verbose = False):
        interaction_lists = [[[[] for _ in range(self.num_layers[i][j])] for j in range(2)] for i in range(self.num_orderings)]
        for value in self.orderings.values():
            for i in range(self.num_orderings):
                for j in range(2):
                    for k in range(self.num_layers[i][j]):
                        interaction_lists[i][j][k].append(value[i][j][0][k])
                        interaction_lists[i][j][k].append(value[i][j][1][k])
        for i in range(self.num_orderings):
            for j in range(2):
                for k in range(self.num_layers[i][j]):
                    counter = Counter(interaction_lists[i][j][k])
                    for key, value in counter.items():
                        if value > 1 and key != None:
                            if verbose:
                                ordinal_string = ["1st", "2nd"][j]
                                print(f"Not parallel due to vertex {key} simultaneously interacting with more than one face during the {ordinal_string} half of qec round {i}.")
                            return False
        if verbose:
            print("Circuit is parallel.")
        return True
            
    def is_proper(self, verbose = False):
        """
        This assumes the checks are all commuting...
        """
        for qec_round in range(self.periodicity()):
            for i in range(2):
                for face_name in self.parent_code.faces.keys():
                    this_pauli_type = self.measure_pauli_types[face_name][qec_round % self.num_pauli_rounds][i]
                    this_ordering = [vertex for half_ordering in self.orderings[face_name][qec_round % self.num_orderings][i] for vertex in half_ordering]
                    if this_pauli_type == "i":
                        continue
                    adjacent_face_names = self.parent_code.adjacent_faces(face_name)
                    for adjacent_face_name in adjacent_face_names:
                        adjacent_pauli_type = self.measure_pauli_types[adjacent_face_name][qec_round % self.num_pauli_rounds][i]
                        adjacent_ordering = [vertex for half_ordering in self.orderings[adjacent_face_name][qec_round % self.num_orderings][i] for vertex in half_ordering]
                        if adjacent_pauli_type in [this_pauli_type, "i"]:
                            pass
                        else:
                            overlapping_vertices = self.parent_code.overlapping_vertices(face_name, adjacent_face_name)
                            count_1 = 0
                            count_2 = 0
                            for overlapping_vertex in overlapping_vertices:
                                this_layer = this_ordering.index(overlapping_vertex) % (len(this_ordering)//2)
                                adjacent_layer = adjacent_ordering.index(overlapping_vertex) % (len(adjacent_ordering)//2)
                                if this_layer == adjacent_layer:
                                    if verbose:
                                        ordinal_string = ["1st", "2nd"][i]
                                        print(f"While checking properness, the circuit was found not to be parallel due to vertex {overlapping_vertex}"
                                         + f"simultaneously interacting with two faces {face_name} and {adjacent_face_name} during the {ordinal_string} half of qec round {qec_round}.")
                                    return False
                                elif this_layer < adjacent_layer:
                                    count_1 += 1
                                else:
                                    count_2 += 1
                            if count_1 % 2 == 1 or count_2 % 2 == 1:
                                if verbose:
                                    ordinal_string = ["1st", "2nd"][i]
                                    print(f"Not proper due to the {this_pauli_type}-check of {face_name} and the {adjacent_pauli_type}-check of {adjacent_face_name} during the"
                                     + f" {ordinal_string} half of qec round {qec_round}:\n"
                                     + f"{count_1} overlapping vertices interacted first with {face_name}, and {count_2} overlapping vertices interacted first with {adjacent_face_name}.")
                                return False
        if verbose:
            print("Circuit is proper.")
        return True
        
    def is_compatible(self, parent_code = None, verbose = False):
        """
        Need to check for: all vertices and faces are in the colour code, all the faces measure the entirety of the stabiliser
        """
        if parent_code == None:
            parent_code = self.parent_code
        parent_face_names = parent_code.faces.keys()
        for face_name in self.measure_pauli_types.keys():
            if not face_name in parent_face_names:
                if verbose:
                    print(f"Incompatible due to {face_name} in self.measure_pauli_types not being in parent code.")
                return False
        for face_name in self.orderings.keys():
            if not face_name in parent_face_names:
                if verbose:
                    print(f"Incompatible due to {face_name} in self.orderings not being in parent code.")
                return False
        
        for face_name in parent_face_names:
            if not face_name in self.measure_pauli_types.keys():
                if verbose:
                    print(f"Incompatible due to {face_name} in parent code not being in self.measure_pauli_types.")
                return False
            all_measured_paulis = [pauli for qec_round_list in self.measure_pauli_types[face_name] for pauli in qec_round_list]
            paulis_to_measure = parent_code.faces[face_name].base_pauli_types
            for measured_pauli in all_measured_paulis:
                if not measured_pauli in ["i", "x", "y", "z"]:
                    if verbose:
                        print(f"While checking for compatibility, I found an invalid measure_pauli_type {measured_pauli}.")
                    return False
                if len(paulis_to_measure) <= 1:
                    if not measured_pauli in (["i"] + paulis_to_measure):
                        if verbose:
                            print(f"Incompatible due to measure_pauli_type {measured_pauli} of face {face_name} not being in the base_pauli_types {paulis_to_measure} of the parent code face.")
                        return False
                else:
                    non_trivial_measured_paulis = set([pauli for pauli in all_measured_paulis if pauli != "i"])
                    if len(non_trivial_measured_paulis) < 2:
                        if verbose:
                            print(f"Incompatible due to not all pauli types being measured in {face_name} with base_pauli_types {paulis_to_measure} (only {non_trivial_measured_paulis} is measured).")
                        return False
            
            if not face_name in self.orderings.keys():
                if verbose:
                    print(f"Incompatible due to {face_name} in parent code not being in self.orderings.")
                return False
                
            for i in range(len(self.orderings[face_name])):
                for j in range(2):
                    non_trivial = False
                    for x in range(self.periodicity()//self.num_orderings):
                        if self.measure_pauli_types[face_name][(i + x*self.num_orderings) % self.num_pauli_rounds][j] != "i":
                            non_trivial = True
                            break
                    if non_trivial:
                        measured_vertices = [vertex for ancilla_vertices in self.orderings[face_name][i][j] for vertex in ancilla_vertices if vertex != None]
                        counter = Counter(measured_vertices)
                        for vertex, count in counter.items():
                            if not count == 1:
                                if verbose:
                                    ordinal_string = ["1st", "2nd"][j]
                                    print(f"Incompatible due to the same vertex {vertex} being interacted with more than once in the same measurement of face {face_name}"
                                     + f" during the {ordinal_string} half of qec round {i}.")
                                return False
                        for measured_vertex in measured_vertices:
                            if not measured_vertex in parent_code.faces[face_name].vertices:
                                if verbose:
                                    ordinal_string = ["1st", "2nd"][j]
                                    print(f"Incompatible due to {measured_vertex} being measured"
                                     + f" during the {ordinal_string} half of qec round {i} not being in the parent face {face_name}.")
                                return False
                        for vertex in parent_code.faces[face_name].vertices:
                            if not vertex in measured_vertices:
                                if verbose:
                                    ordinal_string = ["1st", "2nd"][j]
                                    print(f"Incompatible due to {vertex} that is in the parent face {face_name} not being measured"
                                     + f" during the {ordinal_string} half of qec round {i}.")
                                return False
        if verbose:
            print("Circuit is compatible with parent code.")
        return True
            
        
    def is_valid(self, verbose = False):
        """
        
        """
        if self.is_compatible(verbose = verbose):
            if self.is_parallel(verbose = verbose):
                return self.is_proper(verbose = verbose)
        return False
            
    def add_face(self, face_name, face_measure_pauli_types = [["i", "i"]], face_orderings = [[[[],[]],[[],[]]]], orderings_from_indices = True):
        """
        
        """
        measure_pauli_types = self.measure_pauli_types
        measure_pauli_types[face_name] = face_measure_pauli_types
        orderings = self.orderings
        orderings[face_name] = face_orderings
        self.set_measure_pauli_types(measure_pauli_types)
        self.set_orderings(orderings, orderings_from_indices = orderings_from_indices)
            
    
    def remove_face(self, face_name):
        self.measure_pauli_types.pop(face_name)
        self.orderings.pop(face_name)
        
    def set_face(self, face_name, face_measure_pauli_types = None, face_orderings = None, orderings_from_indices = True):
        """
        Coincidentally the code to change the measure_pauli_types and orderings of a face is the same as to add a new face...
        """
        if face_measure_pauli_types == None:
            face_measure_pauli_types = self.measure_pauli_types[face_name]
        if face_orderings == None:
            face_orderings = self.face_orderings[face_name]
        self.add_face(face_name, face_measure_pauli_types = face_measure_pauli_types, face_orderings = face_orderings, orderings_from_indices = orderings_from_indices)
        
    def add_vertex(self, vertex, face_names = set()):
        """
        Ofc this will make the circuit incompatible with the parent code when applied...
        """
        pass
        
    def remove_vertex(self, vertex):
        """
        Ofc this could make the circuit improper...
        """
        for key, value in orderings.items():
            for i in range(self.num_orderings):
                for j in range(2):
                    for k in range(2):
                        for ell in range(self.num_layers[i][j]):
                            if value[i][j][k][ell] == vertex:
                                value[i][j][k][ell] = None
        
        
    def insert_layer(self, after_layer):
        """
        Really can't be bothered to do this... after all, I need to remember that one has to specify which parts of the circuit to insert the layer to...
        """
        raise NotImplementedError()
        
    def remove_layer(self, layer):
        """
        Really can't be bothered to do this... after all, I need to remember that one has to specify which parts of the circuit to remove the layer from...
        """
        raise NotImplementedError()
        
    def get_coordinate_circuit(self):
        """
        
        """
        circuit = stim.Circuit()
        vertex_list = list(self.parent_code.vertices.keys())
        face_list = list(self.parent_code.faces.keys())
        for i in range(len(vertex_list)):
            circuit.append("QUBIT_COORDS", i, self.parent_code.vertex_coordinates[vertex_list[i]])
        for j in range(len(face_list)):
            ancilla_coords_1 = tuple(self.ancilla_coordinate_offset[i] + self.parent_code.face_coordinates[face_list[j]][i] for i in range(2))
            ancilla_coords_2 = tuple(-self.ancilla_coordinate_offset[i] + self.parent_code.face_coordinates[face_list[j]][i] for i in range(2))
            circuit.append("QUBIT_COORDS", j+len(vertex_list), ancilla_coords_1)
            circuit.append("QUBIT_COORDS", j+len(vertex_list)+len(face_list), ancilla_coords_2)
        return circuit
            
    def get_qec_detector_circuits(self):
        """
        Need to add variant that swaps data and ancilla qubits
        """
        vertex_list = list(self.parent_code.vertices.keys())
        face_list = list(self.parent_code.faces.keys())
        bell_cnot_list = [len(vertex_list) + i//2 + (i%2)*len(face_list) for i in range(2*len(face_list))]
        bell_cnot_circuit = stim.Circuit()
        bell_cnot_circuit.append("CNOT", bell_cnot_list)
        bell_prep_circuit = stim.Circuit()
        bell_prep_circuit.append("RX", [i + len(vertex_list) for i in range(len(face_list))])
        bell_prep_circuit.append("RZ", [i + len(vertex_list) + len(face_list) for i in range(len(face_list))])
        bell_prep_circuit.append("TICK")
        bell_prep_circuit += bell_cnot_circuit
        bell_prep_circuit.append("TICK")
        bell_meas_circuit = stim.Circuit()
        bell_meas_circuit += bell_cnot_circuit
        bell_meas_circuit.append("TICK")
        bell_meas_circuit.append("MX", [i + len(vertex_list) for i in range(len(face_list))])
        bell_meas_circuit.append("MZ", [i + len(vertex_list) + len(face_list) for i in range(len(face_list))])
        bell_meas_circuit.append("TICK")
        gate_layers = [[[stim.Circuit() for _ in range(self.num_layers[i%self.num_orderings][j])] for j in range(2)] for i in range(self.periodicity())]
        for face_name in face_list:
            for i in range(self.periodicity()):
                for j in range(2):
                    control_pauli = ["z","x"][j]
                    base_target_pauli = self.measure_pauli_types[face_name][i % self.num_pauli_rounds][j]
                    if base_target_pauli != "i":
                        for k in range(2):
                            control_qubit = face_list.index(face_name) + k*len(face_list) + len(vertex_list)
                            for ell in range(self.num_layers[i%self.num_orderings][j]):
                                target_vertex = self.orderings[face_name][i % self.num_orderings][j][k][ell]
                                if target_vertex != None:
                                    target_qubit = vertex_list.index(target_vertex)
                                    target_pauli = self.parent_code.faces[face_name].vertex_pauli_type(target_vertex, base_target_pauli)
                                    gate_layers[i][j][ell].append(control_pauli.upper() + "C" + target_pauli.upper(), [control_qubit, target_qubit])
        gate_circuits = [stim.Circuit() for i in range(self.periodicity())]
        gate_half_circuits = [[stim.Circuit() for j in range(2)] for i in range(self.periodicity())]
        for i in range(self.periodicity()):
            for j in range(2):
                for ell in range(self.num_layers[i%self.num_orderings][j]):
                    gate_circuits[i] += gate_layers[i][j][ell]
                    gate_circuits[i].append("TICK")
                    gate_half_circuits[i][j] += gate_layers[i][j][ell]
                    gate_half_circuits[i][j].append("TICK")
        qec_circuits = [(bell_prep_circuit + gate_circuits[i]) + bell_meas_circuit for i in range(self.periodicity())]
        
        """
        So for simplicity, for now I'm going to REQUIRE that every stabiliser is measured every round. So every face has two measure_pauli_types every round.
        Loosening this should be possible by tracking how to propagate a stabiliser through a round (without it being contracted or expanded) and modifying the
            search for how to construct the detectors.
        The method works as follows.
        For expanding stabilisers, you begin by expanding the stabiliser half-way through the QEC round.
            On the data qubits you're guaranteed that this is a stabiliser (or possibly nothing at all) due to properness,
            but because of the superdense structure of the circuit you might have accumulated onto another ancilla Bell pair.
            To remove this Bell pair we include additional resets in the detector, which will cancel out with this accumulation in the first half of the QEC round.
            Now that we have the correct resets, we propagate this through the entire QEC round. We are now guaranteed to have a stabiliser on the face of interest
            and nothing else on the data qubits, but we may have a bunch of measurements. These are all included in the detector.
        Note from future Mac, this is all lovely and makes sense, but why do I need to do this weird back and forth thing? Why can't I just directly go from the
            mid-cycle stabiliser that we already know? Or maybe you can and for whatever reason I decided that that was the easiest way to construct said
            mid-cycle stabiliser.
        For the contracting stabilisers, we do the time-reversed version of the above. Conveniently because the detectors do not need to know what resets are involved,
            only the first half of the above algorithm is necessary.
        To form a full detector we simply take the measurements from an expanding and a contracting stabiliser of the same pauli type in consecutive rounds.
            (The consecutive rounds thing is enabled by my assumption above)
            I have a small helper function that then turns this into the correct stim.target_rec objects.
        """
        for key, value in self.measure_pauli_types.items():
            for el in value:
                if len([i for i in el if i != "i"]) != 2:
                    raise NotImplementedError("detector_circuits can currently only be generated for superdense circuits where two Pauli types of stabilisers are measured for each face.")
        
        def xor(a, b):
            to_return = []
            for el in (a + b):
                if (el in a)^(el in b):
                    to_return.append(el)
            return to_return
            
        def project_onto_ancillas(pauli_string):
            projected_pauli = stim.PauliString(len(vertex_list) + 2*len(face_list))
            for i in range(len(vertex_list), len(vertex_list) + 2*len(face_list)):
                projected_pauli[i] = pauli_string[i]
            return projected_pauli
            
        def contracting_measurements(face, qec_round, pauli_type):
            """
            
            """
            this_measure_pauli_types = self.measure_pauli_types[face][qec_round%self.num_pauli_rounds]
            measure_pauli = stim.PauliString(len(vertex_list) + 2*len(face_list))
            if pauli_type in this_measure_pauli_types:
                measure_type = ["X","Z"][this_measure_pauli_types.index(pauli_type)]
                measure_index = len(vertex_list) + face_list.index(face) + len(face_list) * [0,1][this_measure_pauli_types.index(pauli_type)]
                measure_pauli[measure_index] = measure_type
            else:
                measure_pauli[face_list.index(face) + len(vertex_list)] = "X"
                measure_pauli[face_list.index(face) + len(vertex_list) + len(face_list)] = "Z"
            #measure_pauli is currently JUST the measurements that are in the face of interest.
            measure_pauli = measure_pauli.before(bell_cnot_circuit)
            measure_pauli = measure_pauli.before(gate_half_circuits[qec_round%self.periodicity()][1])
            #measure_pauli is currently the mid-cycle stabiliser, but might have support on some extra ancilla qubits that we need to cancel out.
            measure_pauli = measure_pauli.before(bell_cnot_circuit)
            measure_pauli = project_onto_ancillas(measure_pauli)
            #measure_pauli is now the TRUE set of measurements that we need to have ended with, designed such that the previous mid-cycle stabiliser is correct.
            #as noted above, no need to figure out the preceding resets because stim does not need this information.
            
            return measure_pauli.pauli_indices()
            
        def expanding_measurements(face, qec_round, pauli_type):
            """
            
            """
            this_measure_pauli_types = self.measure_pauli_types[face][qec_round%self.num_pauli_rounds]
            reset_pauli = stim.PauliString(len(vertex_list) + 2*len(face_list))
            if pauli_type in this_measure_pauli_types:
                reset_type = ["X","Z"][this_measure_pauli_types.index(pauli_type)]
                reset_index = len(vertex_list) + face_list.index(face) + len(face_list) * [0,1][this_measure_pauli_types.index(pauli_type)]
                reset_pauli[reset_index] = reset_type
            else:
                reset_pauli[face_list.index(face) + len(vertex_list)] = "X"
                reset_pauli[face_list.index(face) + len(vertex_list) + len(face_list)] = "Z"
            #reset_pauli is currently JUST the resets that are in the face of interest.
            reset_pauli = reset_pauli.after(bell_cnot_circuit)
            reset_pauli = reset_pauli.after(gate_half_circuits[qec_round%self.periodicity()][0])
            #reset_pauli is currently the mid-cycle stabiliser, but might have support on some extra ancilla qubits that we need to cancel out.
            reset_pauli = reset_pauli.after(bell_cnot_circuit)
            reset_pauli = project_onto_ancillas(reset_pauli)
            #reset_pauli is now the TRUE set of resets that we need to begin with, designed such that the mid-cycle stabiliser is correct.
            #we propagate this pauli through the whole circuit, and that's how we get the measurements that we need to include.
            measure_pauli = reset_pauli.after(bell_cnot_circuit)
            measure_pauli = measure_pauli.after(gate_circuits[qec_round%self.periodicity()])
            measure_pauli = measure_pauli.after(bell_cnot_circuit)
            measure_pauli = project_onto_ancillas(measure_pauli)
            return measure_pauli.pauli_indices()
            
        def measurement_to_rec(qubit_index, detector_round, measurement_round):
            """
            Takes a qubit index
            should return a stim.target_rec thingy
            Uses assumptions about the fact that each face measures two stabilisers each round.
            """
            measurement_index = qubit_index - len(vertex_list)
            offset = -2*(detector_round+1-measurement_round)*len(face_list)
            return stim.target_rec(offset + measurement_index)
        
        detector_circuits = [stim.Circuit() for i in range(self.periodicity())]
        for face in self.parent_code.faces.keys():
            for i in range(self.periodicity()):
                for pauli_type in self.measure_pauli_types[face][i%self.num_pauli_rounds]:
                    final_measurements = contracting_measurements(face, i, pauli_type)
                    initial_measurements = expanding_measurements(face, i-1, pauli_type)
                    recs = [measurement_to_rec(final_measurement, i, i) for final_measurement in final_measurements]
                    recs += [measurement_to_rec(inital_measurement, i, i-1) for inital_measurement in initial_measurements]
                    detector_circuits[i].append("DETECTOR", recs)
        return qec_circuits, detector_circuits
        
    def num_qubits(self):
        return len(self.parent_code.vertices.keys()) + 2*len(self.parent_code.faces.keys())
        
    def get_symplectic_logical_pauli_strings(self):
        parent_logical_basis = self.parent_code.get_symplectic_logical_basis()
        logical_operator_basis = {}
        for key, value in parent_logical_basis.items():
            numpy_array = np.array(value, dtype = np.bool_)
            new_value = []
            n_data_qubits = numpy_array.shape[1]//2
            for i in range(numpy_array.shape[0]):
                xs = np.zeros(self.num_qubits(), dtype = np.bool_)
                xs[:n_data_qubits] = numpy_array[i, :n_data_qubits]
                zs = np.zeros(self.num_qubits(), dtype = np.bool_)
                zs[:n_data_qubits] = numpy_array[i, n_data_qubits:]
                new_value.append(stim.PauliString.from_numpy(xs = xs, zs = zs, num_qubits = self.num_qubits()))
            logical_operator_basis[key.upper()] = new_value
        return logical_operator_basis
        
    def get_XZ_memory_circuit(self, noise_setup, T, noise_model_generator=lambda qubit_dictionary, noise_setup: CircuitNoiseModel(qubit_dictionary, noise_setup)):
        qec_circuits, detector_circuits = self.get_qec_detector_circuits()
        coordinate_circuit = self.get_coordinate_circuit()
        logical_operator_basis = self.get_symplectic_logical_pauli_strings()
        
        return qec_circuit_to_XZ_memory_experiment(
            qec_circuits,
            coordinate_circuit,
            detector_circuits,
            logical_operator_basis,
            noise_setup,
            T,
            noise_model_generator = noise_model_generator
            )
