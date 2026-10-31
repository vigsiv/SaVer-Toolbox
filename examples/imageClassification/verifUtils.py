import numpy as np


def define_classification_polytope_w_b(logits, class_index):
    """
    Defines the polytope for a given class index in a neural network classification
    based on the output logits and returns the normals and offsets of its inequalities.

    Parameters:
    logits (list or np.array): The output logits from the neural network.
    class_index (int): The index of the class whose polytope we want to define.

    Returns:
    (W, B): the normals w_i (list of arrays) and offsets b_i (list of floats) of the inequalities
    w_i^T z + b_i > 0, one for each other class.
    """
    W = []
    B = []
    n_classes = len(logits)
    
    # For the given class_index, create inequalities z_class_index > z_j for all j != class_index
    for j in range(n_classes):
        if j != class_index:
            # Define w_i for the inequality z[class_index] - z[j] > 0
            w = np.zeros(n_classes)
            w[class_index] = 1  # coefficient for z[class_index]
            w[j] = -1  # coefficient for z[j]
            b = 0  # No bias term in these inequalities

            W.append(w)
            B.append(b)

    return W,B


