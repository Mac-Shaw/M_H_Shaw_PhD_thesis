import numpy as np
from collections import defaultdict
from galois import GF
#from cplex_distance.distance_CPLEX import CPLEX_distance
F2 = GF(2)
from non_css_colour_codes.colour_code_face import ColourCodeFace


class ColourCode:
    """
    Class for a colour code. Contains a dictionary of (labelled) faces, and a dictionary of vertices.
    
    Attributes:
        faces (dict(any: ColourCodeFace)): A dictionary containing all the faces in the code. Each item contains as its key the name of the face, and the value is the face itself.
        vertices (defaultdict(any: set(any))): A dictionary containing the vertices in the code. Each item contains as its key the name of the vertex, and the value is a set of the faces the vertex is contained within.
        
    TO DO:
        22:04 8/8 I'm done for today, successfully have hand-checked that the [[18,4,4]] and [[14,2,5]] codes give the
            correct nkd parameters, so a lot is working as intended. A bit of a priority list:
            1. DONE Tidy up this class (docs) and the one above (I now have like four different methods for setting transformations that
                take trivially-different arguments, would be good to tidy that up a tad)
            2. DONE Make the subclass for hexagonal colour codes on a sheared torus, with domain walls, and test the distance.
            3. IN PROGRESS Figure out how to get the superdense circuits and proper ordering thereof to work. (obviously this would then lead
                to generating the QEC_circuit etc)
            4. Write the code that finds sublattices of BB code connectivity graphs and outputs the toric and colour codes,
                along with their nkd parameters.
            5. If I want to go nuts in a different direction, I think it would be fun to do two things:
                (a) generate and test my own stellated colour codes, or even just the 4.8.8 variants of the twisted colour codes,
                (b) write methods for doing lattice manipulations like adding boundaries, punctures, domain walls, twists etc.
            6. At some point I might want to get serious about subsystem codes (thinking about dropouts).
    """
    def __init__(self, faces = [], circuit_specifications = [], face_coordinates = None, vertex_coordinates = None):
        """
        Initializes ColourCode.

        Args:
            faces (list(ColourCodeFace)): A list of the faces in the code. Each face will be added as an item to self.faces with its key given by face.name.
        """
        self.faces = dict()
        self.vertices = defaultdict(set)
        self.face_coordinates = dict()
        self.vertex_coordinates = dict()
        self.circuit_specifications = []
        self.add_faces(faces)
        self.add_circuit_specifications(circuit_specifications)
        if face_coordinates != None:
            self.set_face_coordinates(face_coordinates)
        if vertex_coordinates != None:
            self.set_vertex_coordinates(vertex_coordinates)
        
    def add_faces(self, faces, face_coordinates = None, vertex_coordinates = None):
        """
        Adds a list of faces to the code.
        
        Args:
            faces (list(ColourCodeFace)): A list of the faces to add to the code. Each face will be added as an item to self.faces with its key given by face.name.
            coordinates
        """
        if face_coordinates == None:
            face_coordinates = [None for _ in range(len(faces))]
        if vertex_coordinates == None:
            vertex_coordinates = [None for _ in range(len(faces))]
        for i in range(len(faces)):
            self.add_face(faces[i], face_coordinates[i], vertex_coordinates[i])
    
    def add_face(self, face, face_coordinates = None, vertex_coordinates = None):
        """
        Adds a face to the code.
        
        Args:
            face (ColourCodeFace): A face to add to the code. Will be added as an item to self.faces with its key given by face.name.
            face_coordinates
            vertex_coordinates (dict)
        """
        if face.name == None:
            face.name = len(self.faces.keys())
        for vertex in face.vertices:
            self.vertices[vertex].add(face.name)
        for circuit_specification in self.circuit_specifications:
            circuit_specification.add_face(face)
        if face_coordinates == None:
            face_coordinates = (len(self.face_coordinates),1)
        
        for vertex in face.vertices:
            if vertex_coordinates == None:
                if not vertex in self.vertex_coordinates.keys():
                    self.set_vertex_coordinate(vertex, (len(self.vertex_coordinates),0))
            else:
                self.set_vertex_coordinate(vertex, vertex_coordinates[vertex])
        self.faces[face.name] = face
        self.face_coordinates[face.name] = face_coordinates
        
    def add_new_face(self, base_colour, face_coordinates = None, vertex_coordinates = None, **kwargs):
        """
        Creates a new face and adds it to the code.
        
        Args:
            base_colour (str): The base colour of the face. Must take the value "r", "g", or "b".
            face_coordinates
            vertex_coordinates
            kwargs: These are passed into the __init__ method of ColourCodeFace.
        """
        new_face = ColourCodeFace(base_colour, **kwargs)
        self.add_face(new_face, face_coordinates = face_coordinates, vertex_coordinates = vertex_coordinates)
        
    def remove_faces(self, faces):
        """
        Removes a list of faces from the code.
        
        Args:
            faces (list): A list of the faces to remove from the code. Each face may be identified either by its name or by the ColourCodeFace object itself. 
        """
        for face in faces:
            self.remove_face(face)
    
    def remove_face(self, face):
        """
        Removes a face from the code.
        
        Args:
            face (any): A face to remove from the code. May be identified either by its name or by the ColourCodeFace object itself. 
        """
        if type(face) == ColourCodeFace:
            face_key = face.name
        else:
            face_key = face
        self.faces.pop(face_key)
        self.face_coordinates.pop(face_key)
        for vertex_support in self.vertices.values():
            vertex_support.discard(face_key)
        for circuit_specification in circuit_specifications:
            circuit_specification.remove_face(face)
    
    def add_vertices(self, vertices, vertex_coordinates = None):
        """
        Adds a dictionary of vertices to the code.
        
        Args:
            vertices (dict(any: set(any))): A dictionary of the vertices to add to the code. Takes the same format as self.vertices.
        """
        if vertex_coordinates == None:
            vertex_coordinates = {vertex: None for vertex in vertices.keys()}
        for vertex, face_names in vertices.items():
            self.add_vertex(vertex, face_names = face_names, vertex_coorinates = vertex_coordinates[vertex])
    
    def add_vertex(self, vertex, face_names = set(), vertex_coordinates = None):
        """
        Adds a vertex to the code.
        
        Args:
            vertex (any): The name of the vertex to add to the code.
            face_names (set): A set of face_names representing the faces the vertex is a part of.
        """
        self.vertices[vertex] = face_names
        for face_name in face_names:
            self.faces[face_name].append_vertex(vertex)
        for circuit_specification in circuit_specifications:
            circuit_specification.add_vertex(vertex, face_names = face_names)
        if vertex_coordinates == None:
            vertex_coordinates = (len(self.vertex_coordinates),0)
        self.set_vertex_coordinate(vertex, vertex_coordinates)
    
    def remove_vertices(self, vertices):
        """
        Removes a list of vertices from the code.
        
        Args:
            vertices (list): A list of the vertices to remove from the code.
        """
        for vertex in vertices:
            self.remove_vertex(vertex)
        
    
    def remove_vertex(self, vertex):
        """
        Removes a vertex from the code.
        
        Args:
            vertex (any): The vertex to remove from the code.
        """
        self.vertices.pop(vertex)
        self.vertex_coordinates.pop(vertex)
        for face in self.faces.values():
            if vertex in face.vertices:
                face.remove_vertex(vertex)
        for circuit_specification in circuit_specifications:
            circuit_specification.remove_vertex(vertex)
                
    def add_circuit_specifications(self, circuit_specifications):
        for circuit_specification in circuit_specifications:
            self.add_circuit_specification(circuit_specification)
    
    def add_circuit_specification(self, circuit_specification):
        if circuit_specification.is_compatible(parent_code = self):
            self.circuit_specifications.append(circuit_specification)
            
    def set_vertex_coordinates(self, vertex_coordinates):
        for vertex in vertex_coordinates.keys():
            if not vertex in self.vertices.keys():
                raise ValueError(f"vertex_coordinates contains a vertex {vertex} that is not a vertex in the colour code.")
        for vertex in self.vertices.keys():
            if not vertex in vertex_coordinates.keys():
                raise ValueError(f"vertex_coordinates doesn't have a coordinate for vertex {vertex} in the colour code.")
            self.set_vertex_coordinate(vertex, vertex_coordinates[vertex])
        
    def set_vertex_coordinate(self, vertex, vertex_coordinate):
        if not type(vertex_coordinate) == tuple:
            raise TypeError(f"vertex_coordinate {vertex_coordinate} must be a tuple but is instead {type(vertex_coordinate)}")
        elif not len(vertex_coordinate) == 2:
            raise ValueError(f"vertex_coordinate {vertex_coordinate} must be a length-2 tuple but instead has length {len(vertex_coordinate)}")
        else:
            self.vertex_coordinates[vertex] = vertex_coordinate
        
    def set_face_coordinates(self, face_coordinates):
        for face in face_coordinates.keys():
            if not face in self.faces.keys():
                raise ValueError(f"face_coordinates contains a face {face} that is not a face in the colour code.")
        for face in self.faces.keys():
            if not face in face_coordinates.keys():
                raise ValueError(f"face_coordinates doesn't have a coordinate for face {face} in the colour code.")
            self.set_face_coordinate(face, face_coordinates[face])
    
    def set_face_coordinate(self, face, face_coordinate):
        if not type(face_coordinate) == tuple:
            raise TypeError(f"face_coordinate {face_coordinate} must be a tuple but is instead {type(face_coordinate)}")
        elif not len(face_coordinate) == 2:
            raise ValueError(f"face_coordinate {face_coordinate} must be a length-2 tuple but instead has length {len(face_coordinate)}")
        else:
            self.face_coordinates[face] = face_coordinate
    
    def overlapping_vertices(self, face_name_1, face_name_2):
        """
        
        """
        overlapping_vertices = []
        for vertex in self.faces[face_name_1].vertices:
            if face_name_2 in self.vertices[vertex]:
                if not vertex in overlapping_vertices:
                    overlapping_vertices.append(vertex)
        return overlapping_vertices
            
    def adjacent_faces(self, face_name):
        """
        Returns the names of the faces that overlap on at least one vertex with the face labelled by face_name.
        
        Args:
            face_name (any): a name of a face in the ColourCode.
        """
        adjacent_faces = []
        for vertex in self.faces[face_name].vertices:
            for adjacent_face in self.vertices[vertex]:
                if adjacent_face in adjacent_faces:
                    pass
                elif adjacent_face == face_name:
                    pass
                else:
                    adjacent_faces.append(adjacent_face)
        return adjacent_faces
        
    def is_colourable(self):
        """
        Checks that each vertex is connected to at most one face of each colour.
        Takes into account any transformations that each face has been applied with.
        If this is satisfies returns True, otherwise returns False.
        """
        for vertex, face_names in self.vertices.items():
            test1 = len(face_names) <= 3
            colours = [self.faces[face_name].vertex_colour(vertex) for face_name in face_names]
            test2 = len(colours) == len(set(colours))
            if not (test1 and test2):
                return False
        return True
        
    def non_colourable_vertices(self):
        """
        Returns a list of vertices that are connected to more than one face of a given colour.
        """
        non_colourable_vertices = []
        for vertex, face_names in self.vertices.items():
            test1 = len(face_names) <= 3
            colours = [self.faces[face_name].vertex_colour(vertex) for face_name in face_names]
            test2 = len(colours) == len(set(colours))
            if not (test1 and test2):
                non_colourable_vertices.append(vertex)
        return non_colourable_vertices
        
    def is_commuting(self):
        """
        Checks that the stabilisers defined by the base_pauli_types of the faces are commuting.
        If this is satisfied returns True, otherwise returns False.
        """
        parity_check_matrix = self.get_parity_check_matrix(method = "faces")
        omega = self.get_omega_matrix()
        to_check = parity_check_matrix @ omega @ parity_check_matrix.T
        test = bool(np.all(to_check == 0))
        return test
    
    def check_properness(self):
        raise NotImplementedError()
    
    def add_domain_wall(self, left_vertices, right_vertices, domain_wall_type, **kwargs):
        raise NotImplementedError()
    
    def add_pauli_domain_wall(self, left_vertices, right_vertices, domain_wall_type):
        raise NotImplementedError()
        
    def get_omega_matrix(self):
        """
        Returns the canonical symplectic bilinear form matrix over F_2^(2n), where n is the number of vertices in the ColourCode.
        omega = [[0, I],[I, 0]] in block form.
        """
        n_qubits = len(self.vertices)
        zero_block = np.zeros((n_qubits, n_qubits)).astype(int)
        identity_block = np.eye(n_qubits).astype(int)
        omega = F2(np.block([[zero_block, identity_block], [identity_block, zero_block]]))
        return omega
        
    def num_qubits(self):
        """
        Returns the number of physical qubits in the colour code.
        """
        return len(self.vertices)
        
    def num_logicals(self):
        """
        Returns the number of encoded logical qubits in the colour code.
        """
        gauge_matrix = self.get_gauge_matrix()
        omega = self.get_omega_matrix()
        gauge_centraliser = (gauge_matrix @ omega).null_space()
        size_centraliser = gauge_centraliser.row_space().shape[0]
        to_intersect = F2(np.block([[gauge_matrix.T, gauge_centraliser.T]]))
        to_multiply = to_intersect.null_space()
        gauge_centre = to_multiply[:,:(gauge_matrix.shape[0])] @ gauge_matrix
        size_centre = gauge_centre.row_space().shape[0]
        assert (size_centraliser - size_centre) % 2 == 0
        return (size_centraliser - size_centre) // 2

    def get_symplectic_logical_basis(self):
        """
        Adapted from Andrew's code
        """
        gauge_matrix = self.get_gauge_matrix()
        omega = self.get_omega_matrix()
        n_qubits = len(self.vertices)
        gauge_centraliser = (gauge_matrix@omega).null_space()
        
        """
        Adapted from Andrew's code. Yes I respelled center -> centre because I'm a fucking wanker.
        """
        
        pairs1=[]
        pairs2=[]
        centre=[]
        C = gauge_centraliser@omega@(gauge_centraliser.T)
        marked=np.zeros(gauge_centraliser.shape[0])
        for i in range(gauge_centraliser.shape[0]):
            if marked[i]==1 or np.count_nonzero(gauge_centraliser[i,:])==0:
                continue
            if np.count_nonzero(C[i,:])==0:
                centre.append(gauge_centraliser[i,:])
            else:
                pairs1.append(gauge_centraliser[i,:])
                nonzeros = np.nonzero(C[i,:])[0]
                j = nonzeros[0] # first noncommuting
                pairs2.append(gauge_centraliser[j,:])
                for k in nonzeros[1:]:
                    gauge_centraliser[k,:]=gauge_centraliser[k,:]+gauge_centraliser[j,:]
                    C[k,:]=C[k,:]+C[j,:]
                    C[:,k]=C[:,k]+C[:,j]
                nonzeros = np.nonzero(C[j,:])[0]
                assert i in nonzeros
                for k in nonzeros:
                    if k!=i:
                        gauge_centraliser[k,:]=gauge_centraliser[k,:]+gauge_centraliser[i,:]
                        C[k,:]=C[k,:]+C[i,:]
                        C[:,k]=C[:,k]+C[:,i]
                marked[j]=1
            marked[i]=1
        return {"x": F2(pairs1), "z": F2(pairs2)}
        
    def nkd_params(self, solver = "CPLEX", **kwargs):
        """
        Returns the [[n,k,d]] parameters of the colour code, where n is the number of physical qubits, k is the number of logical qubits, and d is the distance.
        """
        gauge_matrix = self.get_gauge_matrix()
        n = len(self.vertices)
        k = self.num_logicals()
        if solver == "gurobi":
            raise NotImplementedError()
        elif solver == "CPLEX":
            d = int(np.round(CPLEX_distance(np.array(gauge_matrix), **kwargs)))
        else:
            raise ValueError("solver must be gurobi or CPLEX")
        return n, k, d
        
    def nk_params(self):
        """
        Returns the [[n,k]] parameters of the colour code, where n is the number of physical qubits and k is the number of logical qubits.
        """
        n = len(self.vertices)
        k = self.num_logicals()
        return n, k
    
    def get_parity_check_matrix(self, method = "faces"):
        """
        Returns the parity check matrix [HX, HZ] with stabilisers as rows and qubits represented by two columns (one for X and one for Z).
        
        Args:
            method (str): The method used to obtain the parity check matrix.
                "faces" uses the base_pauli_types of each face.
                "gauge_checks" uses the gauge_pauli_types of each face to first construct the gauge check matrix, and then the center of the gauge group.
        """
        if method == "faces":
            return self.get_parity_check_matrix_from_faces()
        elif method == "gauge_checks":
            return self.get_parity_check_matrix_from_gauge_checks()
        else:
            raise ValueError("method must be faces or gauge_checks")
        
    def get_parity_check_matrix_from_faces(self):
        
        vertex_list = list(self.vertices.keys())
        n_qubits = len(vertex_list)
        face_list = self.faces.values()
        parity_check_matrix = []
        for face in face_list:
            base_pauli_type_list = list(face.base_pauli_types)
            base_pauli_type_list.sort()
            for base_pauli_type in base_pauli_type_list:
                new_row = np.zeros((2*n_qubits)).astype(int)
                pauli_types = face.all_pauli_types(base_pauli_type)
                for i in range(len(face.vertices)):
                    vertex = face.vertices[i]
                    vertex_index = vertex_list.index(vertex)
                    if pauli_types[i] != "z":
                        new_row[vertex_index] = 1
                    if pauli_types[i] != "x":
                        new_row[vertex_index + n_qubits] = 1
                parity_check_matrix.append(new_row)
        return F2(np.array(parity_check_matrix).astype(int))
        
    def get_parity_check_matrix_from_gauge_checks(self):
        gauge_matrix = self.get_gauge_matrix()
        omega = self.get_omega_matrix()
        gauge_centraliser = (gauge_matrix @ omega).null_space()
        to_intersect = F2(np.block([[gauge_matrix.T, gauge_centraliser.T]]))
        to_multiply = to_intersect.null_space()
        gauge_centre = to_multiply[:,:(gauge_matrix.shape[0])] @ gauge_matrix
        return gauge_centre.row_space()
        
    def get_gauge_matrix(self):
        """
        Returns the gauge matrix [GX, GZ] with gauge checks as rows and qubits represented by two columns (one for X and one for Z).
        A gauge check is generated for each gauge_pauli_type in face.gauge_pauli_types for each face in the code.
        """
        vertex_list = list(self.vertices.keys())
        n_qubits = len(vertex_list)
        face_list = self.faces.values()
        gauge_matrix = []
        for face in face_list:
            for gauge_pauli_type in face.gauge_pauli_types:
                new_row = np.zeros((2*n_qubits)).astype(int)
                pauli_types = face.all_pauli_types(gauge_pauli_type)
                for i in range(len(face.vertices)):
                    vertex = face.vertices[i]
                    vertex_index = vertex_list.index(vertex)
                    if pauli_types[i] != "z":
                        new_row[vertex_index] = 1
                    if pauli_types[i] != "x":
                        new_row[vertex_index + n_qubits] = 1
                gauge_matrix.append(new_row)
        return F2(np.array(gauge_matrix).astype(int))
