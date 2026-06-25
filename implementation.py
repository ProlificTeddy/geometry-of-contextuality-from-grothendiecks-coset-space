import numpy as np
import torch
from torch import tensor
from itertools import product

def commutator(A, B):
    """
    Compute the commutator [A, B] = AB - BA for two matrices A and B.
    """
    return torch.matmul(A, B) - torch.matmul(B, A)

def is_commuting(A, B):
    """
    Check if two matrices commute, i.e., [A, B] = 0.
    """
    return torch.allclose(commutator(A, B), torch.zeros_like(A), atol=1e-6)

def generate_pauli_operators():
    """
    Generate the Pauli matrices and the identity matrix.
    """
    I = torch.eye(2, dtype=torch.complex64)
    X = tensor([[0, 1], [1, 0]], dtype=torch.complex64)
    Y = tensor([[0, -1j], [1j, 0]], dtype=torch.complex64)
    Z = tensor([[1, 0], [0, -1]], dtype=torch.complex64)
    return [I, X, Y, Z]

def generate_n_qubit_pauli(n):
    """
    Generate all n-qubit Pauli operators as tensor products of single-qubit Pauli operators.
    """
    single_qubit_paulis = generate_pauli_operators()
    pauli_operators = []
    for indices in product(range(4), repeat=n):
        op = single_qubit_paulis[indices[0]]
        for idx in indices[1:]:
            op = torch.kron(op, single_qubit_paulis[idx])
        pauli_operators.append(op)
    return pauli_operators

def check_contextuality(n):
    """
    Check for contextuality in n-qubit Pauli operators.
    """
    pauli_operators = generate_n_qubit_pauli(n)
    num_operators = len(pauli_operators)
    commutation_matrix = torch.zeros((num_operators, num_operators), dtype=torch.bool)

    # Build the commutation matrix
    for i in range(num_operators):
        for j in range(num_operators):
            commutation_matrix[i, j] = is_commuting(pauli_operators[i], pauli_operators[j])

    # Check for contextuality
    # Contextuality is indicated by the existence of a set of operators that commute pairwise
    # but do not have a common eigenstate (Mermin's square/pentagram-like structures).
    contextual = False
    for i in range(num_operators):
        for j in range(i + 1, num_operators):
            for k in range(j + 1, num_operators):
                if commutation_matrix[i, j] and commutation_matrix[j, k] and commutation_matrix[i, k]:
                    # Check if the triple forms a contextual set
                    if not (is_commuting(pauli_operators[i], pauli_operators[j]) and
                            is_commuting(pauli_operators[j], pauli_operators[k]) and
                            is_commuting(pauli_operators[i], pauli_operators[k])):
                        contextual = True
                        break
            if contextual:
                break
        if contextual:
            break

    return contextual

if __name__ == '__main__':
    # Test the implementation with 2-qubit and 3-qubit systems
    print("Checking contextuality for 2-qubit system:")
    is_contextual_2q = check_contextuality(2)
    print(f"Contextual: {is_contextual_2q}")

    print("\nChecking contextuality for 3-qubit system:")
    is_contextual_3q = check_contextuality(3)
    print(f"Contextual: {is_contextual_3q}")