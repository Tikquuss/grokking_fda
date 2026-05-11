import torch
import numpy as np
from sympy import Matrix, symbols, solve, mod_inverse, pprint, zeros

import itertools

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from FDA.galois_field import solve_modular_system
from FDA.galois_field_v2 import rank_mod_p, verify_solution_modp, solve_modular_system_modp

########################################################################################
########################################################################################

def matricization_3D(C, mode:int):
    """
    C ~ (n, m, p)
    return the mode matricization, lexical ordering
    """
    assert mode in [1, 2, 3]
    n, m, p = C.shape
    if mode==1:
        # C_mode_1[:,i*p + j] = C[:,i,j] for i in range(m) and j in range(p)
        # RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
        return C.contiguous().view(n, -1) # (n, m*p)
    elif mode==2:
        # C_mode_2[:,i*p + j] = C[i,:,j] for i in range(n) and j in range(p)
        return C.permute(1, 0, 2).reshape(m, -1) # (m, n*p)
    elif mode==3 :
        # C_mode_3[:,i*m + j] = C[i,j,:] for i in range(n) and j in range(m)
        return C.permute(2, 0, 1).reshape(p, -1) # (p, n*m)


def mode_unfolding(T: torch.Tensor, mode: int) -> torch.Tensor:
    """
    Mode-n unfolding (matricization) for a 3D tensor T ∈ R^{d1×d2×d3}
    using column-wise vectorization as defined by:
        T_(1)[i, (j-1)*d3 + k] = T[i, j, k], i.e T_(1)[i] = colum_wise_vectorization(T[i,:,:]^T)
        T_(2)[j, (k-1)*d1 + i] = T[i, j, k], i.e T_(2)[j] = colum_wise_vectorization(T[:,j,:])
        T_(3)[k, (j-1)*d1 + i] = T[i, j, k], i.e T_(3)[k] = colum_wise_vectorization(T[:,:,k])

    Args:
        T    : torch.Tensor with shape (d1, d2, d3)
        mode : int in {1, 2, 3}

    Returns:
        torch.Tensor with shape:
            mode=1 -> (d1, d2*d3)
            mode=2 -> (d2, d1*d3)
            mode=3 -> (d3, d1*d2)
    """
    if T.ndim != 3:
        raise ValueError("T must have shape (d1, d2, d3).")
    d1, d2, d3 = T.shape
    # if numpy array, convert to torch tensor, and return to numpy array at the end
    was_numpy = False
    if isinstance(T, np.ndarray):
        was_numpy = True
        T = torch.from_numpy(T)

    if mode == 1:
        # (i,j,k) -> (i,k,j), then flatten (k,j) with k fastest
        # For each i: col-wise vec of T[i,:,:].T
        # For each i: col-wise vec of T[i,:,:]^T  ⇒ swap (j,k) → (k,j) before flattening
        # A = T.permute(0, 2, 1).contiguous().reshape(d1, d2 * d3)
        A = T.reshape(d1, d2 * d3)
    elif mode == 2:
        # (i,j,k) -> (j,k,i), then flatten (k,i) with i fastest
        # For each j: col-wise vec of T[:,j,:]
        # For each j: col-wise vec of T[:,j,:]   ⇒ (i,k) already in (i,k) order after (1,2,0)
        A = T.permute(1, 2, 0).reshape(d2, d1 * d3)
    elif mode == 3:
        # (i,j,k) -> (k,j,i), then flatten (j,i) with i fastest
        # For each k: col-wise vec of T[:,:,k]
        # For each k: col-wise vec of T[:,:,k]   ⇒ swap (i,j) → (j,i) before flatten after (2,1,0)
        A = T.permute(2, 1, 0).reshape(d3, d1 * d2)
    else:
        raise ValueError("mode must be in {1, 2, 3}")
    
    if was_numpy:
        return A.numpy()
    return A
    

def mode_folding(T_folded: torch.Tensor, mode: int, shape: tuple[int, int, int]) -> torch.Tensor:
    """
    Inverse of mode-n unfolding (matricization) for a 3D tensor T ∈ R^{d1×d2×d3}
    using column-wise vectorization as defined by:
        T[i, j, k] = T_(1)[i, (j-1)*d3 + k], i.e T[i,:,:] = colum_wise_matrixization(T_(1)[i])^T
        T[i, j, k] = T_(2)[j, (k-1)*d1 + i], i.e T[:,j,:] = colum_wise_matrixization(T_(2)[j])
        T[i, j, k] = T_(3)[k, (j-1)*d1 + i], i.e T[:,:,k] = colum_wise_matrixization(T_(3)[k])
    Args:
        T_folded : torch.Tensor with shape (d1, d2*d3) if mode=1, (d2, d1*d3) if mode=2, (d3, d1*d2) if mode=3
        mode     : int in {1, 2, 3}
        shape    : (d1, d2, d3) — original tensor shape (needed to disambiguate factors)
    Returns:
        torch.Tensor with shape (d1, d2, d3)
    """

    if T_folded.ndim != 2:
        raise ValueError("T_folded must be a 2D matrix.")
    d1, d2, d3 = shape

    if mode == 1:
        if T_folded.shape != (d1, d2 * d3):
            raise ValueError(f"Expected T_folded.shape={(d1, d2*d3)} for mode=1, got {T_folded.shape}.")
        # # Inverse of: permute(0,2,1) then flatten (k,j) with k fastest
        # # So reshape to (d1, d3, d2) (k,j), then swap back → (d1, d2, d3)
        # return T_folded.reshape(d1, d3, d2).permute(0, 2, 1).contiguous()

        # Inverse of T.reshape(d1, d2 * d3)
        return T_folded.reshape(d1, d2, d3)

    elif mode == 2:
        if T_folded.shape != (d2, d1 * d3):
            raise ValueError(f"Expected T_folded.shape={(d2, d1*d3)} for mode=2, got {T_folded.shape}.")
        
        # Inverse of: permute(1,2,0) then flatten (k,i) with k fastest
        # So reshape to (d2, d3, d1) (k,i), then permute → (i,j,k) = (d1,d2,d3)
        return T_folded.reshape(d2, d3, d1).permute(2, 0, 1).contiguous()
    
    elif mode == 3:
        if T_folded.shape != (d3, d1 * d2):
            raise ValueError(f"Expected T_folded.shape={(d3, d1*d2)} for mode=3, got {T_folded.shape}.")
        # Inverse of: permute(2,1,0) then flatten (j,i) with i fastest
        # So reshape to (d3, d2, d1) (j,i), then permute → (i,j,k) = (d1,d2,d3)
        return T_folded.reshape(d3, d2, d1).permute(2, 1, 0).contiguous()

    else:
        raise ValueError("mode must be in {1, 2, 3}.")
    
########################################################################################
# Examples of C
########################################################################################

def ZpZ_random_structure(n, p, seed=None):
    """
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    if seed is not None:
        np_state = np.random.get_state()
        np.random.seed(seed)
    #C = torch.from_numpy(np.random.randint(low=0, high=p, size=(n, n, n), dtype='int')).float()
    C = torch.randint(low=0, high=p, size=(n, n, n)).float()
    if seed is not None:
        np.random.set_state(np_state)
    return C

def residual_complex_number_structure_tensor(p=None):
    """
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    n=2
    return torch.tensor([ [[1, 0], [0, 1]], [[0, 1], [-1 if p is None else p-1, 0]] ]).float()

def residual_dual_number_structure_tensor(p=None):
    """
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    n=2
    return torch.tensor([ [[1, 0], [0, 1]], [[0, 1], [0, 0]] ]).float()

def indentity_structure_tensor(n, p=None):
    """
    C[i,j,k] = 1 iff i=j=k, and 0 otherwise
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    indices = torch.arange(n)
    C = (indices[:, None, None] == indices[None, :, None]) & (indices[:, None, None] == indices[None, None, :])
    if p is None : return C.float()
    return C.float() % p

def residual_polynomial_structure_tensor(n, p=None):
    """
    C[i,j,k] = 1 iff k=(i+j)%n, and 0 otherwise
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    indices = torch.arange(n)
    C = indices[None, None, :] == ((indices[:, None, None] + indices[None, :, None]) % n )
    if p is None : return C.float()
    return C.float() % p

def square_matrices_structure_tensor(n, p=None):
    """
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    C = torch.zeros((n*n, n*n, n*n))
    for q1 in range(n):
        for r1 in range(n):
            for q2 in range(n):
                for r2 in range(n):
                    q3, r3 = q1, r2
                    # condition for delta_{q2r1}
                    if r1 == q2: C[q1 * n + r1, q2 * n + r2, q3 * n + r3] = 1
    if p is None : return C
    return C.float() % p


def upper_triangular_matrices_structure_tensor(n, p=None, return_basis=False):
    """
    Structure tensor of UT_n(F), the algebra of upper triangular n x n matrices
    over F, in the canonical basis B = {E_(q,r) : 0 <= q <= r < n}, 
    ordered lexicographically by (q,r).

    Product:
        E_(q1,r1) E_(q2,r2) = delta_{r1,q2} E_(q1,r2)

    Therefore:
        C[(q1,r1),(q2,r2),(q3,r3)] = delta_{r1,q2} delta_{q1,q3} delta_{r2,r3}.

    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    # Canonical basis of UT_n(F): pairs (q,r) with q <= r
    basis = [(q, r) for q in range(n) for r in range(q, n)]
    d = len(basis)
    pair_to_idx = {pair: idx for idx, pair in enumerate(basis)}

    C = torch.zeros((d, d, d))

    for q1, r1 in basis:
        i1 = pair_to_idx[(q1, r1)]
        for q2, r2 in basis:
            i2 = pair_to_idx[(q2, r2)]
            if r1 == q2:
                q3, r3 = q1, r2
                i3 = pair_to_idx[(q3, r3)]
                C[i1, i2, i3] = 1

    if p is not None:
        C = C.float() % p
    
    if return_basis : 
        return C, basis
    else:
        return C
    
def lie_algebra_structure_tensor(n, p=None):
    """
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    C = torch.zeros((n*n, n*n, n*n))
    for q1 in range(n):
        for r1 in range(n):
            for q2 in range(n):
                for r2 in range(n):
                    # condition for delta_{q2r1} delta_{q1q3} delta_{r2r3}
                    q3, r3 = q1, r2
                    if r1 == q2: C[q1 * n + r1, q2 * n + r2, q3 * n + r3] += 1
                    # condition for -delta_{q1r2} delta_{q2q3} delta_{r1r3}
                    q3, r3 = q2, r1
                    if r2 == q1:  C[q1 * n + r1, q2 * n + r2, q3 * n + r3] -= 1
    if p is None : return C
    return C.float() % p


def modular_addition_structure_tensor(n, p):
    """
    C[i,j,k] = 1 iff k=(i+j)%n, and 0 otherwise
    The field is Z/pZ.
    """
    return residual_polynomial_structure_tensor(n, p)

def dihedral_structure_tensor(t: int, p: int = None, dtype=np.int64) -> np.ndarray:
    """
    Build the structure tensor C for the group algebra F[D_t] in the canonical basis.

    Indexing:
      - 0 .. t-1  ↔ r_0, ..., r_{t-1} (rotations)
      - t .. 2t-1 ↔ s_0, ..., s_{t-1} (reflections)

    Multiplication rules (i,j in [0..t-1]):
      r_i * r_j = r_{(i + j) mod t}
      r_i * s_j = s_{(i + j) mod t}
      s_i * r_j = s_{(i - j) mod t}
      s_i * s_j = r_{(i - j) mod t}

    Returned tensor:
      C[i, j, k] = 1  iff  g_k = g_i ∘ g_j  (else 0).
      If p is provided, values are returned modulo p (still {0,1} when p>1).

    Parameters
    ----------
    t : int
        Number of polygon vertices; |D_t| = 2t and dim = n = 2t.
    p : int | None
        Optional modulus; if given, reduce entries mod p.
    dtype : numpy dtype
        Integer dtype for the tensor (default int64).

    Returns
    -------
    C : np.ndarray, shape (2t, 2t, 2t), dtype = dtype
    """
    n = 2 * t
    C = np.zeros((n, n, n), dtype=dtype)

    for i in range(n):
        if i < t:  # r_i
            ii = i
            for j in range(n):
                if j < t:  # r_j
                    k = (ii + j) % t  # r_{i+j}
                else:  # s_{j-t}
                    k = t + ((ii + (j - t)) % t)  # s_{i+(j-t)}
                C[i, j, k] = 1
        else:  # s_{i-t}
            ii = i - t
            for j in range(n):
                if j < t:  # r_j
                    k = t + ((ii - j) % t)  # s_{i-j}
                else:  # s_{j-t}
                    k = ((ii - (j - t)) % t)  # r_{i-(j)}
                C[i, j, k] = 1

    if p is not None:
        C %= p
    return C

########################################################################################
# Using of C
########################################################################################

def C_x_y_np(C, x, y, p):
    """
    C : numpy array of shape (m, n, s)
    x : list of shape (m,)
    y : list of shape (n,)

    Return a vecor of shape (s,), defined by (modulo p) :
        z = C \times_1 x \times_2 y
        z_k = sum_{i=1}^m sum_{j=1}^n C_{ijk} x_i y_i = x^{T} C_{:,:,k} y
    """
    # x = np.array([x]).T # (m, 1)
    # y = np.array([y]).T # (n, 1)
    # z = [(x.T @ C[:,:,k] @ y)[0][0] % p for k in range(C.shape[-1])] # (s,)
    # #z = np.array(z) # (s,)

    x = np.array(x) # (m,)
    y = np.array(y) # (n,)
    z =  np.einsum('ijk,i,j->k', C, x, y) # (s,)
    if p is not None : z = z % p
    return z.tolist()


def C_x_y_batch_np(C, x, y, p):
    """
    C : numpy array of shape (m, n, s)
    x : numpy array of shape (batch_size, m)
    y : numpy array of shape (batch_size, n)

    Return a vecor of shape (batch_size, s) :
        z = C \times_1 x \times_2 y
        z_k = sum_{i=1}^m sum_{j=1}^n C_{ijk} x_i y_i = x^{T} C_{:,:,k} y
    """
    z = np.einsum('ijk,bi,bj->bk', C, x, y) # (batch_size, s)
    if p is not None : z = z % p
    return z

########################################################################################

def C_x_y_torch(C, x, y, p):
    """
    C : torch array of shape (m, n, s)
    x : list of shape (m,)
    y : list of shape (n,)

    Return a vecor of shape (s,), defined by (modulo p) :
        z = C \times_1 x \times_2 y
        z_k = sum_{i=1}^m sum_{j=1}^n C_{ijk} x_i y_i = x^{T} C_{:,:,k} y
    """
    # x = np.array([x]).T # (m, 1)
    # y = np.array([y]).T # (n, 1)
    # z = [(x.T @ C[:,:,k] @ y)[0][0] % p for k in range(C.shape[-1])] # (s,)
    # #z = np.array(z) # (s,)

    x = torch.tensor(x) # (m,)
    y = torch.tensor(y) # (n,)
    z =  torch.einsum('ijk,i,j->k', C, x, y) # (s,)
    if p is not None : z = z % p
    return z#.tolist()

def C_x_y_batch_torch(C, x, y, p):
    """
    C : torch array of shape (m, n, s)
    x : torch array of shape (batch_size, m)
    y : torch array of shape (batch_size, n)

    Return a vecor of shape (batch_size, s) :
        z = C \times_1 x \times_2 y
        z_k = sum_{i=1}^m sum_{j=1}^n C_{ijk} x_i y_i = x^{T} C_{:,:,k} y
    """
    z = torch.einsum('ijk,bi,bj->bk', C, x, y) # (batch_size, s)
    if p is not None : z = z % p
    return z

########################################################################################
# Properties of C (commutative, associative, unital)
########################################################################################

def generate_all_vectors(n, p):
    """
    Generate all possible vectors of length n in F^n.
    Returns a tensor of shape (p^n, n).
    """
    return torch.tensor(list(itertools.product(range(p), repeat=n)))

def is_commutative_algebra_brute_force(C, p):
    """
    C ~ (n, n, n)
    Test commutativity for all x, y in F^n.
    C is the structure tensor of shape (n, n, n).
    p is the modulus for Z/pZ.

    Return True if C(x, y) == C(y, x) for all x, y in F^n.
    """
    ####################################
    vectors = list(itertools.product(range(p), repeat=C.shape[0])) # (p**n, n)   
    for x in vectors:
        for y in vectors:
            if not np.array_equal(C_x_y_np(C, x, y, p), C_x_y_np(C, y, x, p)):
                return False
    return True
    ####################################

    # All vectors in F^n
    vectors = list(itertools.product(range(p), repeat=C.shape[0])) # (p**n, n)
    # Use itertools.product to generate all pairs of vectors (x, y)
    combinations = list(itertools.product(vectors, vectors)) # (p**2n, 2, n)
    # Convert combinations to tensors
    combinations = torch.tensor(combinations) # (p**2n, 2, n)
    # Split the combinations into x and y
    x, y = combinations[:,0], combinations[:,1]
    # Batch the operation C(x, y) and C(y, x)
    C_xy = C_x_y_batch_torch(C, x, y, p)
    C_yx = C_x_y_batch_torch(C, y, x, p)
    # Check if C(x, y) == C(y, x) for all pairs
    return torch.equal(C_xy, C_yx)

def is_commutative_algebra(C, p=None, check_brute_force=False):
    """
    C ~ (n, n, n)
    Test if $\mathcal{C}_{::k}^{\top} = \mathcal{C}_{::k} \forall k \in [n]$.
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    if 'numpy' in str(type(C)) : C = torch.from_numpy(C)
    # Initialize a tensor to hold the comparison results
    n = C.shape[0]
    is_symmetric = torch.empty(n, dtype=torch.bool)
    # Check each slice for symmetry
    for k in range(n):
        a, b = C[:, :, k], C[:, :, k].T
        is_symmetric[k] = torch.equal(a, b) if p is not None else torch.allclose(a, b, rtol=1e-5, atol=1e-8)
    # Check if all slices are symmetric
    r = is_symmetric.all().item()
    if check_brute_force : 
        assert r == is_commutative_algebra_brute_force(C, p)
    return r

########################################################################################
 
def is_associative_algebra_brute_force(C, p):
    """
    C ~ (n, n, n)
    Test associativity for all x, y, z in F^n.
    C is the structure tensor of shape (n, n, n).
    p is the modulus for Z/pZ.
    
    Return True if C(C(x, y), z) == C(x, C(y, z)) for all x, y, z in F^n.
    """

    ####################################
    vectors = list(itertools.product(range(p), repeat=C.shape[0])) # (p**n, n)   
    for x in vectors:
        for y in vectors:
            for z in vectors:
                if not np.array_equal(C_x_y_np(C, C_x_y_np(C, x, y, p), z, p), C_x_y_np(C, x, C_x_y_np(C, y, z, p), p)):
                    return False
    return True
    ####################################

    # Generate all vectors in F^n
    vectors = list(itertools.product(range(p), repeat=C.shape[0]))  # (p**n, n)
    # Use itertools.product to generate all triples of vectors (x, y, z)
    combinations = list(itertools.product(vectors, vectors, vectors))  # (p**3n, 3, n)
    # Convert combinations to tensor
    combinations = torch.tensor(combinations)  # (p**3n, 3, n)
    # Split the combinations into x, y, z, each of shape (p**3n, n)
    x = combinations[:, 0]  # (p**3n, n)
    y = combinations[:, 1]  # (p**3n, n)
    z = combinations[:, 2]  # (p**3n, n)
    # Compute C(C(x, y), z) and C(x, C(y, z)) in a batch
    C_Cxy_z = C_x_y_batch_torch(C, C_x_y_batch_torch(C, x, y, p), z, p)  # (p**3n, n)
    C_x_Cyz = C_x_y_batch_torch(C, x, C_x_y_batch_torch(C, y, z, p), p)  # (p**3n, n)
    # Check if C(C(x, y), z) == C(x, C(y, z)) for all triples
    return torch.equal(C_Cxy_z, C_x_Cyz)

def is_associative_algebra(C, p=None, check_brute_force=False):
    """
    C ~ (n, n, n)
    Test if 
        $
        \sum_{k=1}^n \mathcal{C}_{ijk} \mathcal{C}_{klm} = \sum_{k=1}^n \mathcal{C}_{ikm} \mathcal{C}_{jlk} 
        \quad \forall i, j, l, m \in [n]
        $
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """
    if 'numpy' in str(type(C)) : C = torch.from_numpy(C)
    # First sum: Sum[C_ijk * C_klm, k] resulting in a tensor of shape (n, n, n, n)
    sum1 = torch.einsum('ijk,klm->ijlm', C, C)
    # Second sum: Sum[C_ikm * C_jlk, k] resulting in a tensor of shape (n, n, n, n)
    sum2 = torch.einsum('ikm,jlk->ijlm', C, C)
    # # Check if all elements are equal 
    if p is not None : 
        # Z/pZ
        sum1 = sum1 % p
        sum2 = sum2 % p
        #r = torch.all(sum1 == sum2).item()
        r = torch.equal(sum1, sum2)
    else :
        r = torch.allclose(sum1, sum2, rtol=1e-5, atol=1e-8)
    if check_brute_force : 
        assert r == is_associative_algebra_brute_force(C, p)
    return r

########################################################################################

def is_unital_algebra_brute_force(C, p):
    """
    C ~ (n, n, n)
    Test unitality by brute force:
    Check if there exists an element e such that C(x, e) = x and C(e, x) = x for all x in F^n.
    
    If a unit element is found, return True and the unit element e.
    Otherwise, return False and None.
    """

    ####################################  
    vectors = list(itertools.product(range(p), repeat=C.shape[0])) # (p**n, n)    
    for e in vectors:
        if all(np.array_equal(C_x_y_np(C, x, e, p), x) and np.array_equal(C_x_y_np(C, e, x, p), x) for x in vectors):
            return True, torch.tensor(e)
    return False, None
    ####################################

    # Generate all vectors in F^n
    vectors = list(itertools.product(range(p), repeat=C.shape[0]))  # (p**n, n)
    vectors = torch.tensor(vectors)  # (p**n, n)
    
    # Test all potential unit elements e
    for e in vectors:
        #e = e.unsqueeze(0).repeat(vectors.shape[0], 1)  # Repeat to match the batch size (p**n, n)
        e = e.unsqueeze(0)  # Reshape to batch size (1, n)
        # Compute C(x, e) and C(e, x) for all x in F^n
        C_x_e = C_x_y_batch_torch(C, vectors, e, p)  # Should be equal to vectors (all x)
        C_e_x = C_x_y_batch_torch(C, e, vectors, p)  # Should be equal to vectors (all x)
        # Check if C(x, e) == x and C(e, x) == x for all x
        if torch.equal(C_x_e, vectors) and torch.equal(C_e_x, vectors):
            return True, e.squeeze()  # Found a unit element
    return False, None  # No unit element found


def is_unital_algebra(C, get_unital=False, p=None, check_brute_force=False):
    """C ~ (n, n, n)
    Test if the C defined a unital algebra.
    If p is None, then the field is R, otherwise, it is Z/pZ.
    """

    n = C.shape[0]
    C = C.float()

    ## Combining C_{(1)} and C_{(2)} to form A

    # C_mode_1_T = C.permute(1, 2, 0).reshape(n**2, n) # Reshape C_kji to [C_{(1)}]_ij
    # C_mode_2_T = C.permute(0, 2, 1).reshape(n**2, n) # Reshape C_ikj to [C_{(2)}]_ij
    # A = torch.cat([C_mode_1_T, C_mode_2_T], dim=0) # (2n^2, n) 

    C_mode_1 = matricization_3D(C, mode=1) # (n, n^2), C_mode_1[:,i*n + j] = C[:,i,j]
    C_mode_2 = matricization_3D(C, mode=2) # (n, n^2), C_mode_2[:,i*n + j] = C[i,:,j]
    A = torch.cat([C_mode_1, C_mode_2], dim=1).T # (2n^2, n)

    ## Building b from a flattened the identity matrix
    vecI_n = torch.eye(n).reshape(-1) # (n^2,)
    b = torch.cat([vecI_n, vecI_n], dim=0) # (2n^2,)
    
    ## Augment A with b
    A_augmented = torch.cat([A, b.unsqueeze(1)], dim=1) # (2n^2, n+1)

    ########################################################################
    ########################################################################

    if check_brute_force : 
        r_brute_force, lambda_solution_brute_force = is_unital_algebra_brute_force(C, p)

    # Check if the system is consistent (rank check)
    if p is None :
        # solve in R
        consistent = torch.linalg.matrix_rank(A) == torch.linalg.matrix_rank(A_augmented)
        r = consistent.item()
    else :
        # TODO : rank in ZpZ
        consistent = rank_mod_p(A, p) == rank_mod_p(A_augmented, p)
        r = consistent
    
    if check_brute_force :
        assert r == r_brute_force
    
    if not get_unital : 
        return r

    if consistent:
        if p is None :
            # solve in R
            lambda_solution = torch.linalg.lstsq(A, b).solution
            r = True
        else :
            # solve in Zp/Z

            # solution_dict, solution_vector, non_integer_solution = solve_modular_system(A, b, p)
            # # print(solution_dict, solution_vector)
            # lambda_solution = torch.Tensor(solution_vector.tolist()).squeeze()
            # r = non_integer_solution == False

            # info = {"consistent": bool, "verified": bool, "pivot_cols": tuple, "free_cols": tuple, "rank": int, "num_vars": int}
            solution_dict, solution_vector, info  = solve_modular_system_modp(A, b, p)
            # # print(solution_dict, solution_vector)
            lambda_solution = torch.Tensor(solution_vector.tolist()).squeeze()
            r = info["verified"]

        if check_brute_force : 
            assert torch.allclose(lambda_solution.float(), lambda_solution_brute_force.float(), rtol=1e-5, atol=1e-8)
    else:
        r, lambda_solution = False, None

        if check_brute_force : 
            assert lambda_solution == lambda_solution_brute_force

    ########################################################################
    ########################################################################
    
    # # Use least squares to find a solution
    # if p is None :
    #     # solve in R
    #     # Check if the system is consistent (rank check)
    #     consistent = torch.linalg.matrix_rank(A) == torch.linalg.matrix_rank(A_augmented)
    #     r = consistent.item()
    #     if not get_unital : 
    #         return r
    #     if consistent:
    #         lambda_solution = torch.linalg.lstsq(A, b).solution
    #     else :
    #         lambda_solution = None
    # else :
    #     # solve in Zp/Z
    #     if check_brute_force : 
    #         r_brute_force, lambda_solution_brute_force = is_unital_algebra_brute_force(C, p)
    #     # Check if the system is consistent (rank check)
    #     # TODO : rank in ZpZ
    #     consistent = torch.linalg.matrix_rank(A) == torch.linalg.matrix_rank(A_augmented)
    #     r = consistent.item()
    #     if check_brute_force :
    #         assert r == r_brute_force
    #     if not get_unital : 
    #         return r
    #     if consistent:
    #         solution_dict, solution_vector, non_integer_solution = solve_modular_system(A, b, p)
    #         # print(solution_dict, solution_vector)
    #         lambda_solution = torch.Tensor(solution_vector.tolist()).squeeze()
    #         r = non_integer_solution == False
    #         if check_brute_force : 
    #             assert torch.allclose(lambda_solution.float(), lambda_solution_brute_force.float(), rtol=1e-5, atol=1e-8)
    #     else :
    #         lambda_solution = None
    #         if check_brute_force : 
    #             assert lambda_solution == lambda_solution_brute_force

    ########################################################################
    ########################################################################
    
    return r, lambda_solution

########################################################################################
# Complexities of C
########################################################################################

def mutilinear_rank(C):
    r_1 = torch.linalg.matrix_rank(matricization_3D(C, mode=1))
    r_2 = torch.linalg.matrix_rank(matricization_3D(C, mode=2))
    r_3 = torch.linalg.matrix_rank(matricization_3D(C, mode=3))
    return r_1.item(), r_2.item(), r_3.item()

def measure_multilinear_rank(C):
    return sum(mutilinear_rank(C))

def measure_sparsity(C):
    """Sparsity (Count of Zero Elements)"""
    return np.count_nonzero(C == 0)

def measure_entropy(C):
    elements = C.flatten()
    values, counts = np.unique(elements, return_counts=True)
    probabilities = counts / counts.sum()
    entropy = -np.sum(probabilities * np.log(probabilities))
    return entropy

def measure_spectral_complexity(C):
    complexities = []
    # Singular values of the matricizations
    for mode in range(1, C.dim()+1) :
        _, Lambda, _ = torch.svd(matricization_3D(C, mode))
        complexities.append(torch.var(Lambda).item())
    # Aggregating the variances
    #return np.max(complexities)   # Maximum variance
    #return np.sum(complexities)   # Sum of variances
    return np.mean(complexities)  # Average of variances

########################################################################################
########################################################################################

if __name__ == "__main__":
    
    p=5

    n=2
    C = residual_complex_number_structure_tensor(p=p).to(torch.int64)
    #print(C)

    # n = 3
    # C = ZpZ_random_structure(n, p, seed=None).to(torch.int64)
    # C = indentity_structure_tensor(n, p).to(torch.int64)
    # C = residual_polynomial_structure_tensor(n, p).to(torch.int64)
    # C = square_matrices_structure_tensor(n, p).to(torch.int64)
    # C = lie_algebra_structure_tensor(n, p).to(torch.int64)
    
    print(is_commutative_algebra(C, p, check_brute_force=False))
    print(is_associative_algebra(C, p, check_brute_force=False))
    is_consistent, lambda_solution = is_unital_algebra(C, True, p, check_brute_force=False)
    ##lambda_solution = lambda_solution.reshape(n, n)
    print(is_consistent, lambda_solution)
