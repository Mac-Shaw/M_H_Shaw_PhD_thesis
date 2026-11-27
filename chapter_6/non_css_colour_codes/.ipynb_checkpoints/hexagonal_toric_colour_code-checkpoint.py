import numpy as np
from non_css_colour_codes.lattice_functions import all_closest_points, relevant_vectors
from non_css_colour_codes.colour_pauli_transformation import ColourPauliTransformation
from non_css_colour_codes.superdense_circuit_specifications import SuperdenseCircuitSpecifications
from non_css_colour_codes.flagged_circuit_specifications import FlaggedCircuitSpecifications
from non_css_colour_codes.coffee_bean_circuit_specifications import CoffeeBeanCircuitSpecifications
from non_css_colour_codes.colour_code import ColourCode

class HexagonalToricColourCode(ColourCode):
    """
    TO DO: docs
    """
    def __init__(self, periodicity_generator, input_basis = "lattice", grid = "hex"):
        """
        Seems to work? I checked the domain wall versions up to and including distance 13, and the non-domain
            wall ones up to and including distance 12.
            
        to do: comment this so I remember how it works lol
        """
        input_basis = input_basis.lower()
        periodicity_generator = np.array(periodicity_generator)
        if periodicity_generator.shape != (2,2):
            raise ValueError("periodicity_generator should have shape (2,2)")
        
        hex_lattice_generator = np.array([[1.0,0.0],[-0.5,np.sqrt(0.75)]])
        
        def face_lattice_to_cartesian(i,j):
            return np.array([i,j]) @ hex_lattice_generator
            
        def face_cartesian_to_lattice(vector):
            coordinates = vector @ np.linalg.inv(hex_lattice_generator)
            return int(np.round(coordinates[0])), int(np.round(coordinates[1]))
            
        def vertex_lattice_to_cartesian(i, j, direction):
            if type(direction) == "str":
                try:
                    direction_index = ["N", "NE", "SE", "S", "SW", "NW"].index(direction)
                except ValueError as value_error:
                    raise ValueError("direction must be N, NE, SE, S, SW or NW")
            else:
                direction_index = direction
            
            face_vector = face_lattice_to_cartesian(i, j)
            direction_vector = np.array([[0.0,1/np.sqrt(3)],[0.5,1/np.sqrt(12)],[0.5,-1/np.sqrt(12)],[0.0,-1/np.sqrt(3)],[-0.5,-1/np.sqrt(12)],[-0.5,1/np.sqrt(12)]][direction_index])
            return face_vector + direction_vector
            
        def vertex_cartesian_to_lattice(vector):
            i,j = face_cartesian_to_lattice(vector + np.array([0.5,0.0]))
            face_vector = face_lattice_to_cartesian(i,j)
            direction = "NW" if (vector - face_vector)[1] > 0 else "SW"
            return i, j, direction
            
        if input_basis == "cartesian":
            periodicity_generator_cartesian = np.copy(periodicity_generator)
            periodicity_generator_lattice = np.array([face_cartesian_to_lattice(periodicity_generator[i,:]) for i in range(2)])
        elif input_basis == "lattice":
            periodicity_generator_cartesian = np.array([face_lattice_to_cartesian(periodicity_generator[i,0], periodicity_generator[i,1]) for i in range(2)])
            periodicity_generator_lattice = np.copy(periodicity_generator).astype(int)
        else:
            raise ValueError(f"input_basis should be cartesian or lattice, not {input_basis}")
            
        def face_to_unit_cell(i, j, include_transformation = True):
            vector = face_lattice_to_cartesian(i,j)
            
            closest_vectors = all_closest_points(periodicity_generator_cartesian, vector, allow_same_point = True)
            if len(closest_vectors) == 1:
                closest_vector = closest_vectors[0]
            else:
                closest_vector = closest_vectors[0]
                max_so_far = face_cartesian_to_lattice(closest_vector)
                for k in range(1, len(closest_vectors)):
                    to_compare = face_cartesian_to_lattice(closest_vectors[k])
                    if (to_compare[0] < max_so_far[0]) or (to_compare[0] == max_so_far[0] and to_compare[1] < max_so_far[1]):
                        closest_vector = closest_vectors[k]
                        max_so_far = to_compare
                        
            i_unit, j_unit = face_cartesian_to_lattice(vector - closest_vector)
            if include_transformation:
                i_closest, j_closest = face_cartesian_to_lattice(closest_vector)
                transformation_str = ["", "gryx", "rgxy"][(i_closest + j_closest) % 3]
                return i_unit, j_unit, ColourPauliTransformation(transformation_str)
            else:
                return i_unit, j_unit
        
        def vertex_to_unit_cell(i, j, direction, include_transformation = True):
            vector = vertex_lattice_to_cartesian(i,j,direction)
            
            closest_vectors = all_closest_points(periodicity_generator_cartesian, vector, allow_same_point = True)
            if len(closest_vectors) == 1:
                closest_vector = closest_vectors[0]
            else:
                closest_vector = closest_vectors[0]
                max_so_far = face_cartesian_to_lattice(closest_vector)
                for k in range(1, len(closest_vectors)):
                    to_compare = face_cartesian_to_lattice(closest_vectors[k])
                    if (to_compare[0] < max_so_far[0]) or (to_compare[0] == max_so_far[0] and to_compare[1] < max_so_far[1]):
                        closest_vector = closest_vectors[k]
                        max_so_far = to_compare
                        
            i_unit, j_unit, direction = vertex_cartesian_to_lattice(vector - closest_vector)
            if include_transformation:
                i_closest, j_closest = face_cartesian_to_lattice(closest_vector)
                transformation_str = ["", "gryx", "rgxy"][(i_closest + j_closest) % 3]
                return i_unit, j_unit, direction, ColourPauliTransformation(transformation_str)
            else:
                return i_unit, j_unit, direction
                
        rel_vectors_cartesian = relevant_vectors(periodicity_generator_cartesian)
        rel_vectors_lattice = np.array([face_cartesian_to_lattice(rel_vectors_cartesian[i]) for i in range(len(rel_vectors_cartesian))])
        
        max_i = np.max(np.abs(rel_vectors_lattice[:,0]))
        max_j = np.max(np.abs(rel_vectors_lattice[:,1]))
        
        super().__init__()
        
        for i in range(2*max_i):
            for j in range(2*max_j):
                i_unit, j_unit, base_transformation = face_to_unit_cell(i,j)
                if not (i_unit, j_unit) in self.faces.keys():
                    vertex_transformation_list = [vertex_to_unit_cell(i_unit, j_unit, k) for k in range(6)]
                    vertices = [(item[0], item[1], item[2]) for item in vertex_transformation_list]
                    transformations = [item[3] for item in vertex_transformation_list]
                    base_colour = ["r", "g", "b"][(i_unit+j_unit)%3]
                    self.add_new_face(base_colour, vertices = vertices, transformations = transformations, name = (i_unit, j_unit))
                    
        if grid != None:
            self.compile_coordinates(grid)
                    
    def compile_coordinates(self, grid = "hex"):
        if not grid in ["hex", "sq", "crumble"]:
            raise ValueError(f"grid must either be hex, sq or crumble, but is {grid}")
        elif grid == "hex":
            face_coordinates = {face: (face[0] - face[1]/2, np.sqrt(3)/2 * face[1]) for face in self.faces.keys()}
            vertex_coordinates = {vertex: (vertex[0] - vertex[1]/2 -1/2, np.sqrt(3)/2 * vertex[1] + {"NW": 1, "SW": -1}[vertex[2]]/np.sqrt(12)) for vertex in self.vertices.keys()}
        elif grid == "sq":
            face_coordinates = {face: (face[0] - face[1]/2, 3/2 * face[1]) for face in self.faces.keys()}
            vertex_coordinates = {vertex: (vertex[0] - vertex[1]/2 -1/2, 3/2 * vertex[1] + {"NW": 1, "SW": -1}[vertex[2]]/4) for vertex in self.vertices.keys()}
        elif grid == "crumble":
            ancilla_x_coords = [face[0] - 1.5*face[1]+0.5*i for face in self.faces.keys() for i in range(1,3)]
            vertex_x_coords = [vertex[0] - 1.5*vertex[1]+{"NW":0,"SW":0.5}[vertex[2]] for vertex in self.vertices.keys()]
            ancilla_y_coords = [-face[0]-0.5*face[1] - 0.5*i for face in self.faces.keys() for i in range(2)]
            vertex_y_coords = [-vertex[0]-0.5*vertex[1] + {"NW":0,"SW":0.5}[vertex[2]] for vertex in self.vertices.keys()]
            x_offset = np.min(ancilla_x_coords + vertex_x_coords)
            y_offset = np.min(ancilla_y_coords + vertex_y_coords) 
            y_offset += - (np.round((y_offset+x_offset)*2)%2)/2
            
            face_coordinates = {face: (-x_offset + face[0] - 1.5*face[1]+0.75, -y_offset - face[0] - 0.5*face[1] - 0.25) for face in self.faces.keys()}
            vertex_coordinates = {vertex: (-x_offset+vertex[0]-1.5*vertex[1]+{"NW":0,"SW":0.5}[vertex[2]], -y_offset-vertex[0]-0.5*vertex[1]+{"NW":0,"SW":0.5}[vertex[2]]) for vertex in self.vertices.keys()}
        self.set_vertex_coordinates(vertex_coordinates)
        self.set_face_coordinates(face_coordinates)
        self.grid = grid
        
        
        
    def compile_superdense_circuit(self, measure_pauli_types = None, orderings = None, alternating = False):
        """
        This currently presumes an orientation of the circuit.
        Also does not swap pauli measurements between cycles.
        Also does not swap data and ancilla qubits.
        """
        if not self.grid in ["hex", "sq", "crumble"]:
            raise ValueError(f"HexagonalToricColourCode.grid must either be hex, sq or crumble, but is {self.grid}")
        cpt1 = ColourPauliTransformation("d")
        cpt2 = ColourPauliTransformation("xy") * cpt1
        if measure_pauli_types == None:
            measure_pauli_types = {key: [[cpt1(value.base_colour), cpt2(value.base_colour)]] for key, value in self.faces.items()}
        if orderings == None:
            orderings = {key: [[[[5,0,1],[4,3,2]],[[1,0,5],[2,3,4]]]] for key in self.faces.keys()}
        if alternating:
            raise NotImplementedError()
        ancilla_coordinate_offset = {"hex": (0.0,1/np.sqrt(27)), "sq": (0,1/4), "crumble": (-1/4,-1/4)}[self.grid]
        superdense_circuit = SuperdenseCircuitSpecifications(
                                                            measure_pauli_types = measure_pauli_types,
                                                            orderings = orderings,
                                                            parent_code = self,
                                                            orderings_from_indices = True,
                                                            ancilla_coordinate_offset = ancilla_coordinate_offset,
                                                            )
        self.add_circuit_specification(superdense_circuit)
    
    def compile_flagged_circuit(self, measure_pauli_types = None, orderings = None, alternating = False):
        """
        This currently presumes an orientation of the circuit.
        Also does not swap pauli measurements between cycles.
        Also does not swap data and ancilla qubits.
        """
        if not self.grid in ["hex", "sq", "crumble"]:
            raise ValueError(f"HexagonalToricColourCode.grid must either be hex, sq or crumble, but is {self.grid}")
        cpt1 = ColourPauliTransformation("d")
        cpt2 = ColourPauliTransformation("xy") * cpt1
        if measure_pauli_types == None:
            measure_pauli_types = {key: [[cpt1(value.base_colour), cpt2(value.base_colour)]] for key, value in self.faces.items()}
        if orderings == None:
            orderings = {key: [[[[5,0,1],[4,3,2]],[[1,0,5],[2,3,4]]]] for key in self.faces.keys()}
        if alternating:
            raise NotImplementedError()
        ancilla_coordinate_offset = {"hex": (0.0,1/np.sqrt(27)), "sq": (0,1/4), "crumble": (-1/4,-1/4)}[self.grid]
        flagged_circuit = FlaggedCircuitSpecifications(
            measure_pauli_types = measure_pauli_types,
            orderings = orderings,
            parent_code = self,
            orderings_from_indices = True,
            ancilla_coordinate_offset = ancilla_coordinate_offset,
        )
        self.add_circuit_specification(flagged_circuit)

    def compile_coffee_bean_circuit(self, measure_pauli_types = None, orderings = None, alternating = False):
        """
        This currently presumes an orientation of the circuit.
        Also does not swap pauli measurements between cycles.
        Also does not swap data and ancilla qubits.
        """
        if not self.grid in ["hex", "sq", "crumble"]:
            raise ValueError(f"HexagonalToricColourCode.grid must either be hex, sq or crumble, but is {self.grid}")
        cpt1 = ColourPauliTransformation("d")
        cpt2 = ColourPauliTransformation("xy") * cpt1
        if measure_pauli_types == None:
            measure_pauli_types = {key: [[cpt1(value.base_colour), cpt2(value.base_colour)]] for key, value in self.faces.items()}
        if orderings == None:
            orderings = {key: [[[[None, 0, 1], [5, None, 2], [4, 3, None]],[[None, 0, 1], [5, None, 2], [4, 3, None]]]] for key in self.faces.keys()}
        if alternating:
            measure_pauli_types_2 = {key: [list(reversed(blah)) for blah in reversed(value)] for key, value in measure_pauli_types.items()}
            measure_pauli_types = {key: measure_pauli_types[key] + measure_pauli_types_2[key] for key in self.faces.keys()}
            orderings_2 = {
                key: 
                [
                    [
                        [
                            list(reversed(ancilla_qubit_interaction_order)) for ancilla_qubit_interaction_order in half_circuit_list
                        ] for half_circuit_list in reversed(circuit_list)
                    ] for circuit_list in reversed(value)
                ] for key, value in orderings.items()
            }
            orderings = {key: orderings[key] + orderings_2[key] for key in self.faces.keys()}
            
        ancilla_coordinate_offset = {"hex": (1/6,1/np.sqrt(12)), "sq": (0,1/4), "crumble": (-1/4,-1/4)}[self.grid]
        coffee_bean_circuit = CoffeeBeanCircuitSpecifications(
                                                            measure_pauli_types = measure_pauli_types,
                                                            orderings = orderings,
                                                            parent_code = self,
                                                            orderings_from_indices = True,
                                                            ancilla_coordinate_offset = ancilla_coordinate_offset,
                                                            )
        self.add_circuit_specification(coffee_bean_circuit)