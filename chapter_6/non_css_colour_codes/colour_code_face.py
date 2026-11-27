from non_css_colour_codes.colour_pauli_transformation import ColourPauliTransformation

class ColourCodeFace:
    """
    Stores a face of a colour code. Each face has a base_colour, a set of base_pauli_types, and a set of gauge_pauli_types.
    The base_pauli_types describes the stabilisers on the face; the gauge_pauli_types describes gauge operators on the face.
    base_pauli_types should logically be contained within gauge_pauli_types although this is not enforced.
    If the face has multiple colours or Pauli types due to the presence of domain walls, the base_colour on each vertex can be altered by a ColourPauliTransformation stored in self.transformations.
    
    Attributes:
        vertices (list): List of the vertices in the face.
        transformations (list(ColourPauliTransformations)): List of the ColourPauliTransformations applied to each vertex in the face.
        base_colour (str): The base colour of the face. Must take the value "r", "g", or "b".
        base_pauli_types (set(str)): The base pauli types of the stabilisers on this face. Each element of base_pauli_types must take the value "x", "y", or "z".
        gauge_pauli_types (set(str)): The gauge pauli types of the gauge checks on this face. Each element of base_pauli_types must take the value "x", "y", or "z".
        name: The name of the face.
    """
    def __init__(self, base_colour, base_pauli_types = set(["x", "z"]), gauge_pauli_types = set(["x", "z"]), vertices = [], transformations = "", name = None):
        """
        Initializes ColourCodeFace.

        Args:
            base_colour (str): The base colour of the face. Must take the value "r", "g", or "b".
            vertices (list): List of the vertices in the face.
            transformations (list(ColourPauliTransformations)): List of the ColourPauliTransformations applied to each vertex in the face.
            base_pauli_types (set(str)): The base pauli types of the stabilisers on this face. Each element of base_pauli_types must take the value "x", "y", or "z".
            gauge_pauli_types (set(str)): The gauge pauli types of the gauge checks on this face. Each element of base_pauli_types must take the value "x", "y", or "z".
            name: The name of the face.
        
        """
        self.vertices = []
        self.transformations = []
        
        if base_colour in ["r", "g", "b"]:
            self.base_colour = base_colour
        else:
            raise Exception("base colour is not a valid colour")
        self.set_gauge_pauli_types(gauge_pauli_types)
        self.set_base_pauli_types(base_pauli_types)
        self.append_vertices(vertices)
        self.name = name
        self.set_transformations(vertices, transformations)
        
    def append_vertices(self, vertices):
        """
        Appends vertices to the face.
        
        Args:
            vertices (list): List of vertices to append to the face.
        """
        self.vertices += vertices
        self.transformations += [ColourPauliTransformation() for _ in range(len(vertices))]
    
    def append_vertex(self, vertex):
        """
        Appends a vertex to the face.
        
        Args:
            vertex (any): Vertex to append to the face.
        """
        self.vertices.append(vertex)
        self.transformations.append(ColourPauliTransformation())
        
    def remove_vertices(self, vertices):
        """
        Removes vertices from the face.
        
        Args:
            vertices (list): List of vertices to remove from the face. Each element of vertices must be contained in self.vertices.
        """
        for vertex in vertices:
            self.remove_vertex(vertex)
    
    def remove_vertex(self, vertex):
        """
        Removes a vertex from the face.
        
        Args:
            vertex (any): Vertex to remove from the face. Vertex must be contained in self.vertices.
        """
        index_to_remove = self.vertices.index(vertex)
        self.vertices.pop(index_to_remove)
        self.transformations.pop(index_to_remove)
        
    def reorder_vertices(self, new_vertex_order):
        """
        Reorders the vertices in a face. Also reorders the transformations accordingly.
        
        Args:
            new_vertex_order (list): List of vertices in the new order. new_vertex_order should contain the same elements as self.vertices.
        """
        old_indices = []
        for new_vertex in new_vertex_order:
            old_indices.append(self.vertices.index(new_vertex))
        self.vertices = [self.vertices[old_indices[i]] for i in range(len(self.vertices))]
        self.transformations = [self.transformations[old_indices[i]] for i in range(len(self.vertices))]
        
    def set_base_pauli_types(self, base_pauli_types):
        """
        Sets the base_pauli_types attribute of the face.
        
        Args:
            base_pauli_types (list(str)): List of the base pauli types of the face. Each element of base_pauli_types must be "x", "y", or "z".
        """
        if all([base_pauli_type in ["x", "y", "z"] for base_pauli_type in base_pauli_types]):
            self.base_pauli_types = base_pauli_types
        else:
            raise Exception("base pauli types is not a valid set of pauli types")
    
    def set_gauge_pauli_types(self, gauge_pauli_types):
        """
        Sets the gauge_pauli_types attribute of the face.
        
        Args:
            gauge_pauli_types (list(str)): List of the gauge pauli types of the face. Each element of gauge_pauli_types must be "x", "y", or "z".
        """
        if all([gauge_pauli_type in ["x", "y", "z"] for gauge_pauli_type in gauge_pauli_types]):
            self.gauge_pauli_types = gauge_pauli_types
        else:
            raise Exception("gauge pauli types is not a valid set of pauli types")
    
    def set_transformations(self, vertices, transformations):
        """
        Sets the transformation of a vertex in the face.
        
        Args:
            vertices (list): List of vertices whose transformation is being set. vertex must be an element of self.vertices.
            transformation (ColourPauliTransformation or str or list): Transformations that are to be applied to each vertex.
                If given as a string, the transformation applied is ColourPauliTransformation(transformations).
                If transformations is a list, it must have the same length as vertices,
                and each transformation is applied to the corresponding vertex.
        """
        if type(transformations) == list:
            if not len(transformations) == len(vertices):
                raise ValueError("len(transformations) must be the same as len(vertices)!")
            for i in range(len(vertices)):
                self.set_transformation(vertices[i], transformations[i])
        else:
            for i in range(len(vertices)):
                self.set_transformation(vertices[i], transformations)
    
    def set_transformation(self, vertex, transformation):
        """
        Sets the transformation of a vertex in the face.
        
        Args:
            vertex (any): The vertex whose transformation is being set. vertex must be an element of self.vertices.
            transformation (ColourPauliTransformation or str): Transformation that is to be applied to the vertex.
                If given as a string, the transformation applied is ColourPauliTransformation(transformation).
        """
        if type(transformation) == str:
            self.set_index_transformation(self.vertices.index(vertex), ColourPauliTransformation(transformation))
        else:
            self.set_index_transformation(self.vertices.index(vertex), transformation)
        
    def set_index_transformation(self, vertex_index, transformation):
        """
        Sets the transformation of a vertex in the face.
        
        Args:
            vertex_index (int): The index of the vertex in self.vertices whose transformation is being set.
            transformation (ColourPauliTransformation): Transformation that is to be applied to the vertex.
        """
        self.transformations[vertex_index] = transformation
    
    def vertex_colour(self, vertex):
        """
        Returns the colour of the face on a given vertex.
        If the transformation corresponding to the vertex is the identity, then this will return self.base_colour.
        Otherwise, it will apply the transformation to self.base_colour and return the result.
        
        Args:
            vertex (any): The vertex whose transformation is being set. vertex must be an element of self.vertices.
            
        Returns:
            colour (str): The colour of the face acting on the vertex. Will be either "r", "g", or "b".
        """
        return self.index_colour(self.vertices.index(vertex))
    
    def index_colour(self, vertex_index):
        """
        Returns the colour of the face on a given vertex.
        If the transformation corresponding to the vertex is the identity, then this will return self.base_colour.
        Otherwise, it will apply the transformation to self.base_colour and return the result.
        
        Args:
            vertex_index (int): The index of the vertex in self.vertices whose transformation is being set.
            
        Returns:
            colour (str): The colour of the face acting on the vertex. Will be either "r", "g", or "b".
        """
        return self.transformations[vertex_index](self.base_colour)
        
    def all_colours(self):
        """
        Returns the colour of the face on each of the vertices.
        If the transformation corresponding to every vertex is the identity, then this will return [self.base_colour] * len(self.indices).
        Otherwise, for each vertex in self.vertices, it will apply the corresponding transformation to self.base_colour and return the result.
            
        Returns:
            colours (list(str)): A list containing the colour of the face acting on each of its vertices. Each element in the list will be either "r", "g", or "b".
        """
        return [self.index_colour(i) for i in range(len(self.vertices))]
    
    def vertex_pauli_type(self, vertex, base_pauli_type):
        """
        Given a Pauli operator of type base_pauli_type relative to the "base" pauli frame, returns the pauli type of the operator of the face on a given vertex.
        If the transformation corresponding to the vertex is the identity, then this will return base_pauli_type.
        Otherwise, it will apply the transformation to base_pauli_type and return the result.
        
        Args:
            vertex (any): The vertex whose transformation is being set. Must be an element of self.vertices.
            base_pauli_type (str): The base pauli type of the Pauli operator to apply on the face. Must be either "x", "y", or "z".
            
        Returns:
            pauli_type (str): The pauli type of the operator acting on the vertex. Will be either "x", "y", or "z".
        """
        return self.index_pauli_type(self.vertices.index(vertex), base_pauli_type)
        
    def index_pauli_type(self, vertex_index, base_pauli_type):
        """
        Given a Pauli operator of type base_pauli_type relative to the "base" pauli frame, returns the pauli type of the operator of the face on a given vertex.
        If the transformation corresponding to the vertex is the identity, then this will return base_pauli_type.
        Otherwise, it will apply the transformation to base_pauli_type and return the result.
        
        Args:
            vertex_index (int): The index of the vertex in self.vertices whose transformation is being set.
            base_pauli_type (str): The base pauli type of the Pauli operator to apply on the face. Must be either "x", "y", or "z".
            
        Returns:
            pauli_type (str): The pauli type of the operator acting on the vertex. Will be either "x", "y", or "z".
        """
        return self.transformations[vertex_index](base_pauli_type)
        
    def all_pauli_types(self, base_pauli_type):
        """
        Given a Pauli operator of type base_pauli_type relative to the "base" pauli frame, returns the pauli type of the operator of the face on each of its vertices.
        If the transformation corresponding to each vertex is the identity, then this will return [base_pauli_type] * len(self.vertices).
        Otherwise, for each vertex in self.vertices, it will apply the corresponding transformation to base_pauli_type and return the result.
        
        Args:
            base_pauli_type (str): The base pauli type of the Pauli operator to apply on the face. Must be either "x", "y", or "z".
            
        Returns:
            pauli_types (list(str)): A list containing the pauli type of the operator acting on each vertex. Each element will be either "x", "y", or "z".
        """
        return [self.index_pauli_type(i, base_pauli_type) for i in range(len(self.vertices))]
  