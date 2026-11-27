class ColourPauliTransformation:
    """
    Stores a colour/pauli transformation. When called upon, transforms a colour-pauli string by the transformation.
    Any colour/pauli transformation can be described as a composition of a colour transformation, pauli transformation and domino transformation.
    By convention, the domino transformation is applied last in the above composition.

    Attributes:
        transformation (dict): Dictionary describing the colour-Pauli transformation.
        
    Note to self:
        Due to poor foresight this is stored in a very annoying way. It would be 20x easier if it was just stored as a dictionary that tells you where rgbxyz goes.
        So if I feel like rewriting this to be more readable then I could do it that way instead. But for now, cbf.
    """
    def __init__(self, input_transformation = ""):
        """
        Initializes ColourPauliTransformation based on an input string.

        Args:
            input_transformation (str or dict): Either:
                a string describing a symmetry transformation of the colour code, as in arXiv:1806.02820; or
                a dictionary describing the how each colour/pauli label is transformed.
        """
        if type(input_transformation) == str:
            self.transformation = self.str_to_dict(input_transformation)
        elif type(input_transformation) == dict:
            if self.transformation_dict_is_valid(input_transformation):
                self.transformation = input_transformation
            else:
                raise ValueError(f"Input transformation {input_transformation} is not valid!")
        else:
            raise TypeError(f"Input transformation must have type str or dict but instead was {type(input_transformation)}")
            
        """
        
        Everything below here is old
        """
        
    def __call__(self, input_string):
        """
        Applies ColourPauliTransformation to a string of colour/pauli labels.
        
        Args:
            input_string (str): A string of colour/pauli labels. Each character must take a value in ["r", "g", "b", "x", "y", "z"].
        """
        output_string = ""
        for letter in input_string.lower():
            if not letter in self.transformation.keys():
                raise ValueError(f"Encountered an invalid colour/pauli letter {letter}")
            output_string += self.transformation[letter]
        return output_string
        
    def __mul__(self, other):
        """
        Composes two ColourPauliTransformations. Follows standard ordering of composition; that is, self * other applies other first and then self.
        """
        all_colour_pauli_labels = ["r","g","b","x","y","z"]
        new_dict = {label: self.transformation[other.transformation[label]] for label in all_colour_pauli_labels}
        return ColourPauliTransformation(new_dict)
        
    def __pow__(self, other):
        """
        The order of any ColourPauliTransformation is 1, 2, 3, 4, or 6.
        This can be checked in Gap by computing the order of each element in the group WreathProduct(SymmetricGroup(3),  CyclicGroup(IsPermGroup,2))).
        Therefore we self**12 is always identity, can take the power mod 12 and it will return the same result.
        """
        if int(other) != other:
            raise TypeError(f"ColourPauliTransformations can only be raised to integer powers, but was attempted to be raised to the power of {other}.")
        
        other = round(other)
        if other%12 == 0:
            return ColourPauliTransformation()
        
        to_raise = self
        to_return = ColourPauliTransformation()
        
        for i in range(other%12):
            to_return = to_return * to_raise
        
        return to_return
        
    def __repr__(self):
        return f"""ColourPauliTransformation('{self.dict_to_str(self.transformation)}')"""
        
    def str_to_dict(self, transformation_str):
        transformation_str = transformation_str.lower()
        letter_category = {"r": "c", "g": "c", "b": "c", "x": "p", "y": "p", "z": "p", "d": "d"}
        all_colour_pauli_labels = ["r","g","b","x","y","z"]
        if transformation_str in ["", "i"]:
            return {label: label for label in all_colour_pauli_labels}
        to_split = ""
        split_categories = ""
        for i in range(len(transformation_str)):
            if not transformation_str[i] in letter_category.keys():
                raise ValueError(f"transformation_str has an invalid letter {transformation_str[i]}")
            if i == 0:
                split_categories += letter_category[transformation_str[i]]
            if i > 0:
                condition1 = letter_category[transformation_str[i]] != letter_category[transformation_str[i-1]]
                condition2 = letter_category[transformation_str[i]] == "d"
                if condition1 or condition2:
                    to_split += ","
                    split_categories += letter_category[transformation_str[i]]
            to_split += transformation_str[i]
        
        split_transformations = to_split.split(",")
        transformation_dict = {label: label for label in all_colour_pauli_labels}
        for i in range(len(split_transformations)-1, -1, -1):
            assert split_categories[i] in ["c", "p", "d"]
            if split_categories[i] == "c":
                to_compose = self.colour_dict_from_str(split_transformations[i])
            elif split_categories[i] == "p":
                to_compose = self.pauli_dict_from_str(split_transformations[i])
            else:
                to_compose = {"r": "x", "g": "y", "b": "z", "x": "r", "y": "g", "z": "b"}
            transformation_dict = {key: to_compose[value] for key, value in transformation_dict.items()}
                
        return transformation_dict
        
    def dict_to_str(self, transformation_dict):
        transformation_str = ""
        colour_labels = ["r", "g", "b"]
        pauli_labels = ["x", "y", "z"]
        domino = not (transformation_dict["r"] in colour_labels)
        if domino:
            transformation_str += "d"
            domino_dict = {"r": "x", "g": "y", "b": "z", "x": "r", "y": "g", "z": "b"}
            transformation_dict = {key: domino_dict[value] for key, value in transformation_dict.items()}
        
        colour_static = [colour_label == transformation_dict[colour_label] for colour_label in colour_labels]
        num_colour_static = colour_static.count(True)
        assert num_colour_static in [0,1,3]
        if num_colour_static == 1:
            transformation_str += colour_labels[colour_static.index(True)]
        elif num_colour_static == 0:
            transformation_str += "r" + transformation_dict["r"]
            
        pauli_static = [pauli_label == transformation_dict[pauli_label] for pauli_label in pauli_labels]
        num_pauli_static = pauli_static.count(True)
        assert num_pauli_static in [0,1,3]
        if num_pauli_static == 1:
            transformation_str += pauli_labels[pauli_static.index(True)]
        elif num_pauli_static == 0:
            transformation_str += "x" + transformation_dict["x"]
            
        return transformation_str
        
    def transformation_dict_is_valid(self, transformation_dict, verbose = False):
        """
        
        """
        all_colour_pauli_labels = set(["r","g","b","x","y","z"])
        keys_set = set(transformation_dict.keys())
        values_set = set(transformation_dict.values())
        if (len(keys_set) != len(transformation_dict.keys())) or (keys_set != all_colour_pauli_labels):
            if verbose:
                print(f"The keys {str(transformation_dict.keys())} of transformation_dict are not valid")
            return False
        
        if (len(values_set) != len(transformation_dict.values())) or (values_set != all_colour_pauli_labels):
            if verbose:
                print(f"The items {str(transformation_dict.items())} of transformation_dict are not valid")
            return False
            
        colour_labels = ["r", "g", "b"]
        pauli_labels = ["x", "y", "z"]
        domino = not (transformation_dict["r"] in colour_labels)
            
        for colour_label in colour_labels:
            if not transformation_dict[colour_label] in {False: colour_labels, True: pauli_labels}[domino]:
                if verbose:
                    print(f"transformation_dict is not valid because it does not consistently apply the same domino transformation:")
                    blah = transformation_dict["r"]
                    blah_blah = transformation_dict[colour_label]
                    print(f"r was mapped to {blah}, but {colour_label} was mapped to {blah_blah}")
                return False
        
        for pauli_label in pauli_labels:
            if not transformation_dict[pauli_label] in {False: pauli_labels, True: colour_labels}[domino]:
                if verbose:
                    print(f"transformation_dict is not valid because it does not consistently apply the same domino transformation:")
                    blah = transformation_dict["r"]
                    blah_blah = transformation_dict[pauli_label]
                    print(f"r was mapped to {blah}, but {pauli_label} was mapped to {blah_blah}")
                return False
        
        if verbose:
            print("transformation_dict is valid")
        return True
        
    def inverse(self):
        """
        Returns the inverse of the ColourPauliTransformation.
        """
        new_dict = {value: key for key, value in self.transformation.items()}
        return ColourPauliTransformation(new_dict)
                
    def pauli_dict_from_str(self, string):
        string = string.lower()
        colour_dict = {"r": "r", "g": "g", "b": "b"}
        if len(string) == 0 or string in ["i"]:
            return {"x": "x", "y": "y", "z": "z", **colour_dict}
        elif len(string) == 1:
            if not string in ["x", "y", "z"]:
                raise Exception(f"Pauli transformation {string} is not valid")
            dictionary = {}
            dictionary[string] = string
            other_colours = ["x", "y", "z"]
            other_colours.remove(string)
            dictionary[other_colours[0]] = other_colours[1]
            dictionary[other_colours[1]] = other_colours[0]
            return {**dictionary, **colour_dict}
        elif len(string) == 2:
            for i in range(len(string)):
                if not string[i] in ["x", "y", "z"]:
                    raise Exception(f"Pauli transformation {string} is not valid")
            if string in ["xy", "yz", "zx"]:
                return {"x": "y", "y": "z", "z": "x", **colour_dict}
            elif string in ["xz", "yx", "zy"]:
                return {"x": "z", "y": "x", "z": "y", **colour_dict}
            else:
                raise Exception(f"Pauli transformation {string} is not valid")
        else:
            raise Exception(f"Pauli transformation {string} is not valid")
        
    def colour_dict_from_str(self, string):
        string = string.lower()
        pauli_dict = {"x": "x", "y": "y", "z": "z"}
        if len(string) == 0 or string in ["i"]:
            return {"r": "r", "g": "g", "b": "b", **pauli_dict}
        elif len(string) == 1:
            if not string in ["r", "g", "b"]:
                raise Exception(f"colour transformation {string} is not valid")
            dictionary = {}
            dictionary[string] = string
            other_colours = ["r", "g", "b"]
            other_colours.remove(string)
            dictionary[other_colours[0]] = other_colours[1]
            dictionary[other_colours[1]] = other_colours[0]
            return {**dictionary, **pauli_dict}
        elif len(string) == 2:
            for i in range(len(string)):
                if not string[i] in ["r", "g", "b"]:
                    raise Exception(f"colour transformation {string} is not valid")
            if string in ["rg", "gb", "br"]:
                return {"r": "g", "g": "b", "b": "r", **pauli_dict}
            elif string in ["rb", "gr", "bg"]:
                return {"r": "b", "g": "r", "b": "g", **pauli_dict}
            else:
                raise Exception(f"colour transformation {string} is not valid")
        else:
            raise Exception(f"colour transformation {string} is not valid")