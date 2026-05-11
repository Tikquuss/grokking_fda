import torch
import numpy as np
from sympy import Matrix
import random

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from FDA.galois_field_v2 import rank_mod_p
from FDA.utils import mode_unfolding, mode_folding

########################################################################################
########################################################################################

def _mat_mod(M, p):
    """Reduce all entries of M modulo p (returns sympy.Matrix)."""
    return Matrix(M).applyfunc(lambda x: int(x) % p)

def _rand_mat(n, m, p):
    """Random n x m matrix over Z/pZ (uniform i.i.d. entries)."""
    return Matrix([[random.randrange(p) for _ in range(m)] for __ in range(n)])

def _is_invertible(M, p, rank_tester):
    """
    Check invertibility over Z/pZ using rank (safer than det for large sizes).
    rank_tester: callable (A, p) -> rank over Z/pZ, e.g. your rank_mod_p.
    """
    n, m = M.shape
    if n != m:
        return False
    return rank_tester(M, p) == n

def random_invertible(n, p, rank_tester, max_tries=10_000):
    """
    Sample an n x n invertible matrix over Z/pZ by rejection sampling.
    """
    for _ in range(max_tries):
        M = _rand_mat(n, n, p)
        if _is_invertible(M, p, rank_tester):
            return _mat_mod(M, p)
    raise RuntimeError(f"Failed to sample an invertible {n}x{n} matrix over Z/{p}Z after {max_tries} tries.")

########################################################################################
########################################################################################

def matrix_of_rank(n1, n2, r, p, rank_tester=rank_mod_p, seed=None):
    """
    Construct an n1 x n2 matrix over Z/pZ with EXACT rank r.

    Parameters
    ----------
    n1, n2 : int
        Target shape.
    r : int
        Desired rank. Must satisfy 0 <= r <= min(n1, n2).
    p : int
        A prime (so Z/pZ is a field).
    rank_tester : callable
        Function (A, p) -> rank over Z/pZ. Use your `rank_mod_p`.

    Returns
    -------
    A : sympy.Matrix (n1 x n2)
        A matrix with rank r over Z/pZ.

    Method
    ------
    1) Build A0 = [[I_r, 0], [0, 0]] padded to (n1 x n2).
    2) Sample P in GL(n1, p), Q in GL(n2, p).
    3) Return A = P * A0 * Q (mod p). Rank is preserved under left/right
       multiplication by invertible matrices, hence rank(A) = r.

    Notes
    -----
    - The distribution is NOT uniform over the set of rank-r matrices; it’s a simple,
      reliable generator.
    - For r=0, this returns the zero matrix; for r=min(n1,n2), you get a full-rank matrix.
    """
    assert 0 <= r <= min(n1, n2), f"r must be between 0 and min(n1, n2)={min(n1,n2)}"

    if seed is not None : 
        #old_state_torch = torch.random.get_rng_state()
        #old_state_np = np.random.get_state(legacy=True)
        old_state_random = random.getstate()

        #torch.manual_seed(seed)
        #np.random.seed(seed)
        random.seed(seed)

    # Canonical rank-r block
    A0 = Matrix.zeros(n1, n2)
    for i in range(r):
        A0[i, i] = 1
    A0 = _mat_mod(A0, p)

    if r == 0:
        return A0  # all zeros

    # Random invertible left/right multipliers
    P = random_invertible(n1, p, rank_tester)
    Q = random_invertible(n2, p, rank_tester)

    A = (P * A0 * Q)
    A = _mat_mod(A, p)  # reduce mod p

    # (Paranoia) verify rank
    rk = rank_tester(A, p)
    if rk != r:
        # Extremely unlikely with the construction above; retry if it happens.
        return matrix_of_rank(n1, n2, r, p, rank_tester)
    
    if seed is not None :
        #torch.set_rng_state(old_state_torch)
        #np.random.set_state(old_state_np)
        random.setstate(old_state_random)

    return A

########################################################################################
########################################################################################

def matrix_of_rank_via_factorization(n1, n2, r, p, rank_tester=rank_mod_p, max_tries=10_000, seed=None):
    """
    Construct an n1 x n2 matrix over the finite field Z/pZ with EXACT rank r
    using a factorization method.

    Problem
    -------
    Given integers n1, n2, and a target rank r, the task is to generate a matrix
    A ∈ (Z/pZ)^{n1 x n2} such that rank_p(A) = r, where rank_p denotes the matrix
    rank computed over the field Z/pZ (arithmetic modulo a prime p). As in linear
    algebra over the reals, the rank over Z/pZ is the dimension of the row (or
    column) space, and it always satisfies 0 ≤ r ≤ min(n1, n2).

    Method
    ------
    The construction relies on the fact that if U ∈ (Z/pZ)^{n1 x r} has full
    column rank r, and V ∈ (Z/pZ)^{r x n2} has full row rank r, then the product
    A = U·V ∈ (Z/pZ)^{n1 x n2} has rank exactly r.  
    We therefore:
    1. Sample U uniformly at random until rank_p(U) = r.
    2. Sample V uniformly at random until rank_p(V) = r.
    3. Form A = (U·V) mod p.
    4. Verify rank_p(A) = r (guaranteed by the construction, checked for safety).

    Parameters
    ----------
    n1 : int
        Number of rows of the resulting matrix A.
    n2 : int
        Number of columns of the resulting matrix A.
    r : int
        Desired rank of the matrix. Must satisfy 0 ≤ r ≤ min(n1, n2).
    p : int
        A prime modulus (so that Z/pZ is a finite field).
    rank_tester : callable
        Function (M, p) -> int that computes the rank of a matrix M modulo p.
        Example: use the provided `rank_mod_p`.
    max_tries : int, optional
        Maximum number of attempts for finding U and V with full rank. Defaults to 10_000.

    Returns
    -------
    A : sympy.Matrix (n1 x n2)
        A matrix over Z/pZ with exact rank r.

    Notes
    -----
    - For r = 0, the zero matrix of size n1 x n2 is returned.
    - This method produces a distribution of rank-r matrices induced by random
      factorization U·V. It is not uniform over all rank-r matrices.
    - Since Z/pZ is a field, linear algebra behaves analogously to the reals:
      rank is well-defined, and the inequality rank ≤ min(n1, n2) always holds.

    Example
    -------
    >>> A = matrix_of_rank_via_factorization(5, 4, 2, 7, rank_tester=rank_mod_p)
    >>> rank_mod_p(A, 7)
    2
    """
    assert 0 <= r <= min(n1, n2)
    if r == 0:
        return Matrix.zeros(n1, n2)
    
    if seed is not None :
        #old_state_torch = torch.random.get_rng_state()
        #old_state_np = np.random.get_state(legacy=True)
        old_state_random = random.getstate()

        #torch.manual_seed(seed)
        #np.random.seed(seed)
        random.seed(seed)

    # Sample U (n1 x r) with full column rank
    for _ in range(max_tries):
        U = _rand_mat(n1, r, p)
        if rank_tester(U, p) == r:
            U = _mat_mod(U, p)
            break
    else:
        raise RuntimeError("Could not find full-column-rank U")

    # Sample V (r x n2) with full row rank
    for _ in range(max_tries):
        V = _rand_mat(r, n2, p)
        if rank_tester(V, p) == r:
            V = _mat_mod(V, p)
            break
    else:
        raise RuntimeError("Could not find full-row-rank V")

    A = _mat_mod(U * V, p)
    assert rank_tester(A, p) == r

    if seed is not None :
        #torch.set_rng_state(old_state_torch)
        #np.random.set_state(old_state_np)
        random.setstate(old_state_random)

    return A

########################################################################################
########################################################################################

def generate_structure_tensor_mode3_rank(
    n, p, r, rank_tester=rank_mod_p, 
    method="factorization", max_tries=10_000, return_unfolding=False, 
    seed=None
):
    """
    Generate a structure tensor C ∈ (Z/pZ)^{n x n x n} whose mode-3 unfolding C_(3)
    has EXACT rank r over Z/pZ, using one of the two available matrix generators.

    Problem
    -------
    We want to control the rank (over Z/pZ) of the mode-3 unfolding of a tensor
    C of shape (n, n, n). The unfolding C_(3) has shape (n, n^2), so its rank is
    bounded by n. By choosing the construction method, we can reuse either:
      - `matrix_of_rank_via_factorization` (U·V factorization, efficient and simple),
      - `matrix_of_rank` (canonical block with invertible multipliers).

    Parameters
    ----------
    n : int
        Tensor side length; C has shape (n, n, n).
    r : int
        Desired rank of the mode-3 unfolding C_(3). Must satisfy 0 ≤ r ≤ n.
    p : int
        A prime modulus; computations are performed in the finite field Z/pZ.
    rank_tester : callable, default: rank_mod_p
        Function (M, p) -> int returning the rank of matrix M over Z/pZ.
    method : {"factorization", "canonical"}, default="factorization"
        Which matrix generator to use for building the unfolding:
        - "factorization": calls `matrix_of_rank_via_factorization`.
        - "canonical": calls `matrix_of_rank`.
    max_tries : int, default: 10_000
        Maximum attempts to sample full-rank factors (only used in factorization).
    return_unfolding : bool, default: False
        If True, also return the constructed unfolding C_(3) as a torch.Tensor.

    Returns
    -------
    C : torch.Tensor
        Tensor of shape (n, n, n) with entries in {0, …, p-1} (dtype=torch.int64),
        such that mode-3 unfolding has rank r over Z/pZ.
    C3 : torch.Tensor, optional
        If `return_unfolding=True`, returns the mode-3 unfolding (n x n^2) used
        to build C.

    Notes
    -----
    - Mode-3 unfolding shape: (n x n^2), so rank is at most n.
    - "factorization" is generally faster and scales better, but both methods
      produce correct rank-r unfoldings.
    - This does not enforce algebraic axioms (associativity, identity, etc.)
      for C; it only enforces a rank property on the unfolding.
    - Distributional bias: both methods generate rank-r matrices, but not with
      uniform probability over the set of all such matrices.

    Example
    -------
    >>> C, C3 = generate_structure_tensor_mode3_rank(
    ...     n=5, r=3, p=101, method="factorization", return_unfolding=True
    ... )
    >>> assert rank_mod_p(Matrix(C3.tolist()), 101) == 3
    >>> C.shape
    torch.Size([5, 5, 5])
    """
    assert 0 <= r <= n, f"Mode-3 rank must satisfy 0 ≤ r ≤ n; got {r}."

    n1, n2 = n, n * n  # unfolding shape (n x n^2)

    if method == "factorization":
        C3_sym = matrix_of_rank_via_factorization(n1, n2, r, p, rank_tester, max_tries=max_tries, seed=seed)
    elif method == "canonical":
        C3_sym = matrix_of_rank(n1, n2, r, p, rank_tester, seed=seed)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'factorization' or 'canonical'.")

    # Convert to torch (int64) and fold back to (n, n, n)
    C3_torch = torch.tensor(C3_sym.tolist(), dtype=torch.int64)
    C_torch = mode_folding(C3_torch, mode=3, shape=(n, n, n))

    return (C_torch, C3_torch) if return_unfolding else C_torch

########################################################################################
########################################################################################

def generate_tensor_CP_rank(
    n_1, n_2, n_3, p, r, rank_tester=rank_mod_p, 
    method="factorization", max_tries=10_000,
    seed=None
):
    """
    Generate a structure tensor C ∈ (Z/pZ)^{n_1 x n_2 x n_3} whose CP rank r
    over Z/pZ, using one of the two available matrix generators.
    The CP rank is the minimal r such that
        C = sum_{l=1}^r A[:,l] ◦ B[:,l] ◦ C[:,l]  (mod p), i.e. C[i,j,k] = sum_{l=1}^r A[i,l] * B[j,l] * C[k,l]  (mod p)
        with A ∈ (Z/pZ)^{n_1 x r}, B ∈ (Z/pZ)^{n_2 x r}, C ∈ (Z/pZ)^{n_3 x r}
        and ◦ denotes the vector outer product.
    The CP rank is always at most min(n_1 n_2, n_2 n_3, n_1 n_3).

    We have C_(1) = A (C ⋆ B)^T, C_(2) = B (C ⋆ A)^T, C_(3) = C (B ⋆ A)^T
    where ⋆ is the Khatri-Rao product (column-wise Kronecker product).
    """
    assert r >= 0, f"CP rank must be non-negative; got {r}."
    assert r <= min(n_1 * n_2, n_2 * n_3, n_1 * n_3), f"CP rank must satisfy r ≤ min(n_1*n_2, n_2*n_3, n_1*n_3)={min(n_1*n_2, n_2*n_3, n_1*n_3)}; got {r}."
    if r == 0:
        return torch.zeros((n_1, n_2, n_3), dtype=torch.int64)
    # Generate r rank-1 components and sum them
    if seed is not None : 
        #old_state_torch = torch.random.get_rng_state()
        #old_state_np = np.random.get_state(legacy=True)
        old_state_random = random.getstate()

        #torch.manual_seed(seed)
        #np.random.seed(seed)
        random.seed(seed)

    A = matrix_of_rank(n_1, r, r, p, rank_tester, seed=seed)  # (n_1 x r)
    B = matrix_of_rank(n_2, r, r, p, rank_tester, seed=seed)  # (n_2 x r)
    C = matrix_of_rank(n_3, r, r, p, rank_tester, seed=seed)  # (n_3 x r)

    # Compute the CP decomposition (sum of r rank-1 tensors, efficiently)
    C = sum(A[:, l] * B[:, l] * C[:, l] for l in range(r)) % p

    if seed is not None :
        #torch.set_rng_state(old_state_torch)
        #np.random.set_state(old_state_np)
        random.setstate(old_state_random)

    return C

########################################################################################
########################################################################################

# ---------------------------
# Example / quick self-check:
# ---------------------------
if __name__ == "__main__":
    # Paste your rank_mod_p and modular_rref above, then:
    seed = 42
    p = 7
    n1, n2 = 5, 3

    n=4
    n1, n2 = n*n, n
    for r in range(min(n1, n2)+1):
        A = matrix_of_rank(n1, n2, r, p, rank_tester=rank_mod_p, seed=seed)
        A = matrix_of_rank_via_factorization(n1, n2, r, p, rank_tester=rank_mod_p, seed=seed)
        print(f"Shape {n1}x{n2}, target rank {r}, computed rank:", rank_mod_p(A, p))
        #print(A)
