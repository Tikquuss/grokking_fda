from sympy import Matrix
from tqdm import tqdm

########################################################################################
########################################################################################

"""
The following functions implement linear algebra over finite fields Z/pZ (integers mod a prime p).
We did that to be compatible with older SymPy versions that do not support the `modulus` argument in `Matrix.rref()`.
We were getting the error:
    TypeError: rref() got an unexpected keyword argument 'modulus'
When doing, for example:
    R, _ = Matrix(A).rref(modulus=p)
or
    R, _ = Matrix(A).applyfunc(lambda x: int(x) % p).rref(modulus=p)
"""


def _modinv(a, p):
    """Modular inverse a^{-1} (mod p). Assumes p is prime and a != 0 mod p."""
    a = int(a) % p
    if a == 0:
        raise ZeroDivisionError("No inverse for 0 modulo p.")
    # Python 3.8+: pow(a, -1, p) works; use extended Euclid for portability if you prefer.
    return pow(a, -1, p)

def modular_rref(M, p):
    """
    Gauss–Jordan elimination over Z/pZ.
    Returns (R, pivots) where R is the reduced matrix mod p, and pivots a tuple of pivot col indices.
    Compatible with old SymPy versions (does not use rref(modulus=...)).
    """
    A = Matrix(M)  # copy
    m, n = A.shape
    # reduce entries mod p
    A = A.applyfunc(lambda x: int(x) % p)

    pivots = []
    row = 0
    #for col in range(n):
    for col in tqdm(range(n), total=n, desc="Modular RREF"):
        # find a pivot row with a non-zero in (r, col)
        pivot = None
        for r in range(row, m):
            if A[r, col] % p != 0:
                pivot = r
                break
        if pivot is None:
            continue

        # swap pivot row to 'row'
        if pivot != row:
            A.row_swap(pivot, row)

        # normalize pivot row
        inv = _modinv(A[row, col], p)
        A.row_op(row, lambda v, j: (v * inv) % p)

        # eliminate all other rows in this column
        for r in range(m):
            if r != row and A[r, col] % p != 0:
                factor = A[r, col] % p
                A.row_op(r, lambda v, j, rr=row: (v - factor * A[rr, j]) % p)

        pivots.append(col)
        row += 1
        if row == m:
            break

    return A.applyfunc(lambda x: x % p), tuple(pivots)

########################################################################################
########################################################################################

def rank_mod_p(A, p):
    """
    Compute the rank of a matrix over the finite field Z/pZ.

    Overview
    --------
    The rank of a matrix over Z/pZ is the dimension of its row (or column) space,
    where arithmetic is carried out modulo p. This may differ from the usual
    rank over the reals, since linear dependencies are judged in the finite field.

    Method
    ------
    1. Reduce all entries of A modulo p.
    2. Perform row-reduction to reduced row echelon form (RREF) using SymPy’s
       `Matrix.rref(modulus=p)` to ensure elimination is done in Z/pZ.
    3. Count the number of non-zero rows in the reduced form.
       This equals the rank in Z/pZ.

    Parameters
    ----------
    A : list[list[int]] | torch.Tensor | sympy.Matrix
        An m×n matrix with integer entries.
    p : int
        A prime modulus (so that Z/pZ is a field).

    Returns
    -------
    rank : int
        The rank of A considered as a matrix over Z/pZ.

    Example
    -------
    >>> from sympy import Matrix
    >>> A = Matrix([[1, 2], [2, 4]])   # rank 1 over R
    >>> rank_mod_p(A, 5)
    1
    >>> rank_mod_p(A, 2)
    2   # because mod 2, [1,2] = [1,0] and [2,4] = [0,0] → rank 1
        # Wait: mod 2, matrix = [[1,0],[0,0]], rank = 1
    """

    # R, _ = Matrix(A).applyfunc(lambda x: int(x) % p).rref(modulus=p)
    # return sum(any(R[i, j] % p != 0 for j in range(R.cols)) for i in range(R.rows))

    """
    TypeError: rref() got an unexpected keyword argument 'modulus'
    """
    
    # Compute the rank of a matrix over the finite field Z/pZ (version-agnostic).
    R, _ = modular_rref(A, p)
    # Count non-zero rows
    rank = 0
    for i in range(R.rows):
        if any(R[i, j] % p != 0 for j in range(R.cols)):
            rank += 1
    return rank

########################################################################################
########################################################################################

def verify_solution_modp(A, x, b, p):
    """
    Verify whether a candidate solution x satisfies A x = b in Z/pZ.

    Overview
    --------
    After solving a linear system modulo p, it is important to check that the
    proposed solution really works in the finite field. Floating-point or symbolic
    computations can produce misleading results if not reduced properly.

    Method
    ------
    1. Reduce A, b, and x modulo p.
    2. Compute A x modulo p.
    3. Compare with b modulo p.
       If equal, the solution is valid in Z/pZ.

    Parameters
    ----------
    A : list[list[int]] | torch.Tensor | sympy.Matrix
        An m×n matrix with integer entries.
    x : list[int] | torch.Tensor | sympy.Matrix
        An n×1 candidate solution vector.
    b : list[int] | torch.Tensor | sympy.Matrix
        An m×1 right-hand side vector.
    p : int
        A prime modulus.

    Returns
    -------
    is_valid : bool
        True if A x ≡ b (mod p), False otherwise.

    Example
    -------
    >>> from sympy import Matrix
    >>> A = Matrix([[1, 2], [2, 1]])
    >>> b = Matrix([0, 0])
    >>> x = Matrix([0, 0])
    >>> verify_solution_modp(A, x, b, p=3)
    True

    >>> x = Matrix([1, 1])
    >>> verify_solution_modp(A, x, b, p=3)
    False
    """
    if hasattr(A, 'tolist'): A = Matrix(A.tolist())
    else: A = Matrix(A)
    if hasattr(b, 'tolist'): b = Matrix(b.tolist())
    else: b = Matrix(b)

    A = A.applyfunc(lambda t: int(t) % p)
    b = b.reshape(A.rows, 1).applyfunc(lambda t: int(t) % p)
    x = Matrix(x).reshape(A.cols, 1).applyfunc(lambda t: int(t) % p)

    return (A * x - b).applyfunc(lambda t: t % p) == Matrix.zeros(A.rows, 1)

########################################################################################
########################################################################################

def solve_modular_system_modp(A, b, p):
    """
    Solve the linear system A x = b over the finite field Z/pZ (integers modulo a prime p).

    Overview
    --------
    In ordinary linear algebra over the reals, one can solve Ax = b using Gaussian elimination
    or LU decomposition. But over Z/pZ (a finite field), arithmetic must be done modulo p.
    This means:
        - All additions and multiplications are done mod p.
        - Division is replaced by multiplying with the modular inverse.
    SymPy provides a convenient method `Matrix.rref(modulus=p)` that row-reduces a matrix
    directly over Z/pZ. This ensures that every pivoting step is carried out in the finite field.

    Method
    ------
    1. Reduce A and b modulo p.
    2. Form the augmented matrix [A | b].
    3. Perform row-reduction to reduced row-echelon form (RREF) using `modulus=p`.
    4. If any row becomes [0 ... 0 | nonzero], the system is inconsistent (no solution).
    5. Otherwise:
        - Identify pivot variables (determined uniquely).
        - Identify free variables (if any). To return one *particular* solution,
          we set all free variables to 0.
    6. Construct the solution vector x in Z/pZ.
    7. Verify explicitly that A x ≡ b (mod p).
       If verification fails, return None.

    Parameters
    ----------
    A : torch.Tensor | list[list[int]] | sympy.Matrix
        An m×n matrix with integer entries, representing coefficients.
    b : torch.Tensor | list[int] | sympy.Matrix
        An m×1 vector with integer entries, representing the RHS.
    p : int
        A prime modulus (ensures Z/pZ is a field).

    Returns
    -------
    solution_dict : dict | None
        A dictionary { "x1": val1, ..., "xn": valn } with values in {0,...,p-1},
        representing one valid solution. None if no solution exists or verification fails.
    solution_vector : sympy.Matrix | None
        A column vector (n×1) with entries in Z/pZ, or None if inconsistent.
    info : dict
        {
          "consistent": bool,          # False if no solution
          "verified": bool,            # True only if A x == b mod p
          "pivot_cols": tuple[int],    # indices of pivot columns
          "free_cols": tuple[int],     # indices of free columns
          "rank": int,                 # rank of A in Z/pZ
          "num_vars": int              # number of variables (columns of A)
        }

    Example
    -------
    >>> from sympy import Matrix
    >>> A = Matrix( [ [1, 2], [2, 1], [2, 1], [1, 2], [1, 2], [2, 1], [2, 1], [1, 2] ] )
    >>> b = Matrix([1, 0, 0, 1, 1, 0, 0, 1])
    >>> solve_modular_system_modp(A, b, p=3)
    ({'x1': 2, 'x2': 2}, Matrix([[2],[2]]), {'consistent': True, 'verified': True, ...})

    Notes
    -----
    - This method always returns at most one particular solution (by fixing free variables = 0).
      If you need the entire solution space, compute the nullspace of A over Z/pZ and add it.
    - Because it explicitly verifies the result, you will never get back a "wrong" solution.
    """


    # Convert to sympy Matrices and reduce mod p
    if hasattr(A, 'tolist'): A = Matrix(A.tolist())
    else: A = Matrix(A)
    if hasattr(b, 'tolist'): b = Matrix(b.tolist())
    else: b = Matrix(b)

    A = A.applyfunc(lambda t: int(t) % p)
    b = b.reshape(A.rows, 1).applyfunc(lambda t: int(t) % p)

    # Form augmented matrix and do modular RREF
    Ab = A.row_join(b)
    #R, pivots = Ab.rref(modulus=p) # TODO
    R, pivots = modular_rref(Ab, p)

    m, n = A.rows, A.cols
    rank = len(pivots)
    
    # Check inconsistency: a row with all zeros in A-part but non-zero in aug col
    # Inconsistency: [0 ... 0 | nonzero]
    for i in range(m):
        if all(R[i, j] % p == 0 for j in range(n)) and (R[i, n] % p != 0):
            return None, None, {
                "consistent": False, "verified": False,
                "pivot_cols": pivots,
                "free_cols": tuple(j for j in range(n) if j not in pivots),
                "rank": rank, "num_vars": n,
            }
        
    # Build one particular solution (set free vars = 0)
    x = Matrix.zeros(n, 1)
    # In RREF, pivot rows are 0..len(pivots)-1 in order
    for pivot_row, pivot_col in enumerate(pivots):
        # First version: SymPy handles pivots, so no need for the guard
        #x[pivot_col] = R[pivot_row, n] % p 

        # Second version: Our own elimination code on [A|b] → guard ensures 
        # we only assign values for actual variables, not the augmented column.
        if pivot_col < n: x[pivot_col] = R[pivot_row, n] % p

    # Verify A x == b (mod p)
    #ok = (A*x - b).applyfunc(lambda t: t % p) == Matrix.zeros(m, 1)
    ok = verify_solution_modp(A, x, b, p)

    if not ok:
        # Don’t return a wrong solution
        return None, None, {
            "consistent": True, "verified": False,
            "pivot_cols": pivots,
            "free_cols": tuple(j for j in range(n) if j not in pivots),
            "rank": rank, "num_vars": n,
        }

    sol_dict = {f"x{j+1}": int(x[j]) for j in range(n)}
    return sol_dict, x.applyfunc(lambda t: t % p), {
        "consistent": True, "verified": True,
        "pivot_cols": pivots,
        "free_cols": tuple(j for j in range(n) if j not in pivots),
        "rank": rank, "num_vars": n,
    }

########################################################################################
########################################################################################

if __name__ == "__main__":

    # Matrix with two identical rows over the reals
    A = Matrix([ [1, 2, 3], [1, 2, 3], [2, 4, 6]])
    print("A =", A)
    print("Rank over R:", A.rank()) 
    
    p=2 # 5
    print(f"Rank over Z/{p}Z:", rank_mod_p(A, p))  
    R, _ = modular_rref(A, p)   # uses the version-agnostic routine we wrote
    print("RREF mod", p, "=", R)


if __name__ == "__main__":

    # Example usage
    n, p = 2, 3

    A = [ [1, 2], [2, 1], [2, 1], [1, 2], [1, 2], [2, 1], [2, 1], [1, 2] ]
    b = [1, 0, 0, 1, 1, 0, 0, 1]
    A = Matrix(A)
    b = Matrix(b)
    p = 7
    sol_dict, x, info = solve_modular_system_modp(A, b, p)
    print(f"p = {p}")
    print("info:", info)
    print("solution_dict:", sol_dict)
    print("x:\n", x)

    print(A @ x % p, b % p)


