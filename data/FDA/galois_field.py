import torch
import numpy as np
import sympy as sp
from sympy import Matrix, symbols, solve, mod_inverse, pprint, zeros
from pprint import pprint

########################################################################################
########################################################################################

def matrix_rank_mod_p(matrix, p):
    """
    Computes the rank of a matrix over the finite field Z/pZ (integers modulo a prime p).

    Parameters:
    ----------
    matrix : list of list of int
        A 2D list representing the matrix in Z/pZ^{m x n}, where each element is an integer.
    p : int
        A prime number representing the modulus for the field Z/pZ.

    Returns:
    -------
    int
        The rank of the matrix in the field Z/pZ.

    Notes:
    -----
    This function converts the input matrix into SymPy's Matrix form, applies the modulo operation to each element,
    performs row reduction (RREF) modulo p, and counts the number of non-zero rows to determine the rank.
    """

    # Create the matrix in SymPy and apply modulo p to all entries
    mod_matrix = sp.Matrix(matrix).applyfunc(lambda x: x % p)
    
    # Perform row reduction modulo p
    mod_matrix_rref, _ = mod_matrix.rref(iszerofunc=lambda x: x % p == 0)
    
    # Count the non-zero rows to get the rank
    rank = sum(1 for row in mod_matrix_rref.tolist() if any(x != 0 for x in row))
    
    return rank

if __name__ == "__main__":
    p = 5
    # Test case 1: A_{ij} = (i + j) mod p
    A = [[(i + j) % p for j in range(p)] for i in range(p)]
    r1 = matrix_rank_mod_p(A, p)
    r2 = np.linalg.matrix_rank(A)
    print(f"Rank of matrix with A_ij = (i + j) mod {p}: {r1} {r2}")

    # Test case 2: A_{ij} = (i * j) mod p
    A = [[(i * j) % p for j in range(p)] for i in range(p)]
    r1 = matrix_rank_mod_p(A, p)
    r2 = np.linalg.matrix_rank(A)
    print(f"Rank of matrix with A_ij = (i * j) mod {p}: {r1} {r2}")

    d = 10
    u = np.random.randint(low=0, high=p, size=(d, 1)) # (d, 1)
    A = (u @ u.T) % p
    r1 = matrix_rank_mod_p(A, p)
    r2 = np.linalg.matrix_rank(A)
    print(f"Rank of matrix with A = u u^T mod {p}: {r1} {r2}")

########################################################################################
########################################################################################

def is_ZpZ_solution(lambda_coords:list):
    lambda_coords = torch.tensor(lambda_coords).round(decimals=2)
    return torch.equal(lambda_coords.int().float(), lambda_coords)

def verify_solution(A, x, b, p):
    # Calculate Ax and apply modulo p to Ax
    Ax = A * x
    Ax_mod = Ax.applyfunc(lambda elem: elem % p)
    # Apply modulo p to b (in case it's not already reduced)
    b_mod = b.applyfunc(lambda elem: elem % p)
    # Check if Ax_mod is equal to b_mod
    return Ax_mod == b_mod

def solve_modular_system(A, b, p):
    """
    Solve Ax=b in Z/pZ
    A ~ Matrix (torch) of shape (n, m)
    b ~ Vector (torch) of shape (n,)
    """
    # 
    A = Matrix(A.int().tolist())
    b = Matrix(b.int().tolist())
        
    # Ensure A and b are matrices/vectors in Z/pZ
    A_mod = A.applyfunc(lambda x: x % p)
    b_mod = b.applyfunc(lambda x: x % p)

    #solution = A.LUsolve(b).subs('p', p)
    #solution = A_mod.LUsolve(b_mod)

    # Define the required number of symbolic variables based on A's number of columns
    variables = symbols(f'x1:{A.shape[1]+1}')  # Generates x1, x2, ..., xm if A has m columns
    
    # Set up the equation Ax - b = 0
    equation = A_mod * Matrix(variables) - b_mod

    # Solve the system of equations modulo p
    solution_dict = solve(equation, variables)
    # Populate the solution vector
    non_integer_solution = False
    try :
        # Create a vector to store the solution in order of variables
        solution_vector = zeros(A.shape[1], 1)  # Initialize a column vector
        for i, var in enumerate(variables):
            if var in solution_dict:
                if solution_dict[var].is_Rational:
                    # Find the modular inverse of the denominator modulo p and adjust the solution
                    inv_q_mod = mod_inverse(solution_dict[var].q, p)
                    solution_vector[i] = (solution_dict[var].p * inv_q_mod) % p
                else:
                    # Ensure solution is expressed modulo p
                    solution_vector[i] = solution_dict[var] % p
            else:
                # If no solution for a variable, it's free (could be set to zero or a parameter)
                solution_vector[i] = 0  # or any other default value or parameter
    except ValueError: #inverse of ? (mod p) does not exist (for example 3 (mod 3))
        # Create a vector to store the solution in order of variables
        non_integer_solution = True
        solution = A_mod.LUsolve(b_mod)
        # solution_vector = zeros(A.shape[1], 1)  # Initialize a column vector
        # for i, var in enumerate(variables):
        #     if var in solution_dict:
        #         if solution_dict[var].is_Rational:
        #             solution_vector[i] = solution_dict[var].p / solution_dict[var].q
        #         else:
        #             solution_vector[i] = solution_dict[var] #% p
        #     else:
        #         # If no solution for a variable, it's free (could be set to zero or a parameter)
        #         solution_vector[i] = 0  # or any other default value or parameter

    # pprint(solution_vector)

    is_correct = verify_solution(A, solution_vector, b, p)
    if not is_correct :
        print("Warning: The computed solution does not satisfy Ax = b in Z/pZ.")
        print("A = "); pprint(A)
        print("b = "); pprint(b)
        print("Computed solution = "); pprint(solution_vector)
    assert is_correct

    return solution_dict, solution_vector, non_integer_solution

if __name__ == "__main__":
    # Example usage
    n, p = 2, 3

    A = [ [1, 2], [2, 1], [2, 1], [1, 2], [1, 2], [2, 1], [2, 1], [1, 2] ]
    b = [1, 0, 0, 1, 1, 0, 0, 1]
    A = torch.tensor(A, dtype=torch.int32)
    b = torch.tensor(b, dtype=torch.int32)
    solution_dict, solution_vector, non_integer_solution = solve_modular_system(A, b, p)


########################################################################################
########################################################################################

import torch
import itertools

def construct_linear_system(X, Y, Z, p):
    """
    Construct the linear system A * vec(C) = z for all samples i.
    X, Y, Z are of shape (N, n) where N is the number of samples, n is the dimension.
    p is the modulus for Z/pZ.
    """
    N, n = X.shape
    num_unknowns = n ** 3  # Number of unknowns in C

    # Initialize A matrix and z vector
    A = torch.zeros((N * n, num_unknowns), dtype=torch.float32)
    z = Z.reshape(-1).float()  # (N * n,)
    # Fill in A matrix row by row for each i, j, k
    for i in range(N):
        for k in range(n):
            row_idx = i * n + k
            for j1 in range(n):
                for j2 in range(n):
                    col_idx = j1 * n * n + j2 * n + k
                    A[row_idx, col_idx] = X[i, j1] * Y[i, j2] 

    return A  % p, z % p

def count_solutions(A, z, p):
    """
    Count the number of valid solutions for C in Z/pZ given A * vec(C) = z.
    """
    # Solve the linear system modulo p
    # First, check if the system is consistent using rank comparison
    A_augmented = torch.cat([A, z.unsqueeze(1)], dim=1)  # Augmented matrix

    rank_A = torch.linalg.matrix_rank(A)
    rank_A_augmented = torch.linalg.matrix_rank(A_augmented)

    if rank_A != rank_A_augmented:
        return 0  # No solution if the system is inconsistent

    # If the system is consistent, the number of free variables is the difference between n^3 and the rank of A
    num_unknowns = A.shape[1]
    num_free_vars = num_unknowns - rank_A

    # The number of solutions is p raised to the number of free variables
    num_solutions = p ** num_free_vars
    return num_solutions

# if __name__ == "__main__":
#     # Example usage
#     n, N, p = 2, 5, 3
#     X = torch.randint(low=0, high=p, size=(N, n), dtype=torch.float32) # (N, n)
#     Y = torch.randint(low=0, high=p, size=(N, n), dtype=torch.float32) # (N, n)
#     C = torch.randint(low=0, high=p, size=(n, n, n), dtype=torch.float32) # (n, n, n)
#     Z = torch.einsum('ijk,ni,nj->nk', C, X, Y) % p # (N, n)

#     A, z = construct_linear_system(X, Y, Z, p)
#     num_solutions = count_solutions(A, z, p)
#     print("Number of solutions for C:", num_solutions)




