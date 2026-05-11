# ============================================================
# Reuse-friendly additions for pair-coherence sampling over Z/pZ
# (assumes modular_rref, rank_mod_p, verify_solution_modp, solve_modular_system_modp
#  already exist in the same module as in your message)
# ============================================================

from sympy import Matrix
import numpy as np
import os, hashlib

# Set the working directory to the parent directory of your top-level package
import os, sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from FDA.galois_field_v2 import rank_mod_p, modular_rref, verify_solution_modp, solve_modular_system_modp
# mode_unfolding(T = C, mode=3), mode_folding(T_folded=C_3, mode=3, shape=(n,n,n))
from FDA.utils import mode_unfolding, mode_folding


# =====================================================================
# Basis of the column space over F_p
# =====================================================================

def colspace_basis_modp(A, p):
    """
    Compute a basis of the column space of a matrix A over the finite field F_p.

    Parameters
    ----------
    A : array-like or sympy.Matrix, shape (m, n)
        Input matrix with integer entries. All entries are reduced modulo p.
    p : int
        A prime modulus defining the finite field F_p.

    Returns
    -------
    B : sympy.Matrix, shape (m, r)
        Matrix whose columns form a basis of the column space of A over F_p.
    pivots : tuple of int
        Indices of pivot columns obtained during modular row reduction.
    r : int
        Rank of A over F_p.
    """
    A_sym = Matrix(A) if not isinstance(A, Matrix) else A.copy()
    A_sym = A_sym.applyfunc(lambda x: int(x) % p)
    _, pivots = modular_rref(A_sym, p)
    if not pivots:
        return Matrix.zeros(A_sym.rows, 0), tuple(), 0
    B = A_sym[:, list(pivots)]
    return B, pivots, len(pivots)


# =====================================================================
# Pairwise coherence weights from C_(3)^T over F_p
# =====================================================================


def _basis_cache_key(C, p, cache_tag=None):
    """
    Deterministic key for the colspace basis of C_(3)^T over F_p.
    Depends ONLY on (C, p) plus optional tag.
    """
    C_arr = np.asarray(C, dtype=np.int64) % int(p)
    h = hashlib.sha256()
    h.update(b"colbasis-v1")  # bump if algorithm changes
    h.update(np.int64(p).tobytes())
    h.update(np.asarray(C_arr.shape, dtype=np.int64).tobytes())
    h.update(C_arr.tobytes(order="C"))
    if cache_tag is not None:
        h.update(str(cache_tag).encode("utf-8"))
    return h.hexdigest()

def colspace_basis_cached(C, p, cache_dir=None, cache_tag=None, force_recompute=False):
    """
    Returns (B_sym, r) where columns of B_sym form a basis of colspace(C_(3)^T) over F_p.
    If cache_dir is provided, saves/loads a cached version keyed ONLY by (C, p, cache_tag).
    """
    # no cache requested → compute directly
    if cache_dir is None:
        # build C_(3)^T
        C3 = mode_unfolding(C, mode=3)                    # (n, n^2)
        C3T = Matrix(np.asarray(C3, dtype=np.int64).T.tolist())  # (n^2, n)
        B_sym, _, r = colspace_basis_modp(C3T, p)
        return B_sym, int(r)

    os.makedirs(cache_dir, exist_ok=True)
    key = _basis_cache_key(C, p, cache_tag)
    path = os.path.join(cache_dir, f"colbasis_{key}.npz")

    if (not force_recompute) and os.path.exists(path):
        data = np.load(path, allow_pickle=False)
        B_int = data["B"]             # shape (n^2, r), int64
        r = int(data["r"])
        B_sym = Matrix(B_int.tolist())
        return B_sym, r

    # compute and save
    C3 = mode_unfolding(C, mode=3)
    C3T = Matrix(np.asarray(C3, dtype=np.int64).T.tolist())
    B_sym, _, r = colspace_basis_modp(C3T, p)

    B_int = np.asarray(B_sym.tolist(), dtype=np.int64)
    np.savez(path, B=B_int, r=np.int64(r))
    return B_sym, int(r)


def pair_coherence_weights(C, p, temperature=1.0, cache_dir=None, cache_tag=None, force_recompute=False):
    """
    Compute pairwise coherence weights for all (u, v) pairs from the
    column space of C_(3)^T over F_p.

    The method computes the column-space basis of the unfolded tensor
    C_(3)^T (shape n^2 × n) over F_p, lifts it to the reals, performs a
    QR decomposition, and uses the squared row norms of Q as leverage scores.

    Parameters
    ----------
    C : np.ndarray, shape (n, n, n), dtype int
        Structure tensor over F_p.
    p : int
        Prime modulus defining the finite field F_p.
    temperature : float, default=1.0
        Temperature scaling for smoothing the coherence weights:
        w <- w^(1 / temperature).

    Returns
    -------
    W : np.ndarray, shape (n, n)
        Non-negative coherence weights W[v, u], corresponding to pair (u, v).
    r : int
        Rank of the column space of C_(3)^T over F_p.
    """
    if not isinstance(C, np.ndarray):
        C = np.asarray(C, dtype=np.int64)
    C = C % p
    n = C.shape[0]


    # # Mode-3 unfolding and transpose: (n^2, n)
    # C3 = mode_unfolding(C, mode=3)
    # C3T = Matrix(np.asarray(C3, dtype=np.int64).T.tolist())

    # # TODO : If exist, cached it, otherwise compute it
    # B_sym, _, r = colspace_basis_modp(C3T, p)
    # if r == 0:
    #     return np.ones((n, n), dtype=float), 0

    # --- load / compute the basis B_sym, r (depends only on (C, p)) ---
    B_sym, r = colspace_basis_cached(C, p, cache_dir=cache_dir, cache_tag=cache_tag, force_recompute=force_recompute)
    if r == 0:
        return np.ones((n, n), dtype=float), 0
    

    # Lift to reals and compute QR decomposition
    B = np.asarray(B_sym.tolist(), dtype=float)
    Q, _ = np.linalg.qr(B, mode='reduced')

    # Leverage scores = squared row norms of Q
    row_sq = np.sum(Q ** 2, axis=1)
    W = row_sq.reshape(n, n)

    if temperature != 1.0:
        eps = 1e-12
        W = np.power(np.maximum(W, 0.0) + eps, 1.0 / temperature)

    return W, r


# =====================================================================
# Dataset construction: coherence-guided and uniform sampling
# =====================================================================

def build_pair_dataset(
        C, p, N, alpha=0.5, temperature=1.0, seed=0,
        return_torch=False,
        cache_dir=None, cache_tag=None, force_recompute=False
        ):
    """
    Construct (X_train, y_train, X_test, y_test) over F_p using a mixture
    of coherence-guided and uniform sampling.

    The total number of pairs is q = n^2. Among the N training pairs:
    - a fraction α is drawn without replacement using coherence weights
      computed from the column space of C_(3)^T over F_p;
    - the remaining pairs are drawn uniformly without replacement
      from the remaining pool.

    The targets are defined as y = C[:, v, u] (mod p).

    Parameters
    ----------
    C : np.ndarray, shape (n, n, n)
        Structure tensor over F_p.
    p : int
        Prime modulus.
    N : int
        Number of training pairs to select (0 ≤ N ≤ n^2).
    alpha : float, default=0.5
        Fraction of training pairs drawn using coherence-based sampling.
    temperature : float, default=1.0
        Temperature parameter for smoothing coherence weights.
    seed : int, default=0
        Random seed.
    return_torch : bool, default=False
        If True, return tensors as torch.LongTensor.

    Returns
    -------
    X_train : (N, 2) ndarray of int
        Each row is a pair (u, v), with u, v ∈ [0, n−1].
    y_train : (N, n) ndarray of int
        Output vectors y = C[:, v, u] (mod p).
    X_test : ((n^2 − N), 2) ndarray of int
        Test pairs.
    y_test : ((n^2 − N), n) ndarray of int
        Corresponding outputs for the test set.
    info : dict
        Metadata including {"rank_fp": r, "alpha": α, "temperature": temperature}.
    """
    rng = np.random.default_rng(seed)
    if not isinstance(C, np.ndarray):
        C = np.asarray(C, dtype=np.int64)
    C = C % p
    n = C.shape[0]
    q = n * n
    if N < 0 or N > q:
        raise ValueError(f"N must be in [0, {q}], got {N}.")

    all_idx = np.arange(q, dtype=np.int64)
    n_coh = int(np.floor(alpha * N))
    n_uni = N - n_coh

    # --- Skip coherence computation if alpha == 0 or n_coh == 0 ---
    if n_coh == 0:
        train_idx = rng.choice(all_idx, size=N, replace=False)
        r = 0  # no coherence rank computed
    else:
        # Compute coherence weights only when needed
        W, r = pair_coherence_weights(C, p, temperature=temperature, cache_dir=cache_dir, cache_tag=cache_tag, force_recompute=force_recompute)
        P = W.reshape(-1).astype(float)
        P = P / (P.sum() + 1e-12)

        # Coherence-guided sampling
        coh_idx = rng.choice(all_idx, size=n_coh, replace=False, p=P)

        # Uniform sampling from remaining pairs
        mask = np.ones(q, dtype=bool)
        mask[coh_idx] = False
        remaining = all_idx[mask]
        uni_idx = rng.choice(remaining, size=n_uni, replace=False)
        train_idx = np.concatenate([coh_idx, uni_idx])

    rng.shuffle(train_idx)
    test_mask = np.ones(q, dtype=bool)
    test_mask[train_idx] = False
    test_idx = all_idx[test_mask]

    # Decode indices → (u, v)
    def decode_pairs(idxs):
        v = idxs // n
        u = idxs % n
        return np.stack([u, v], axis=1)

    X_train = decode_pairs(train_idx)
    X_test = decode_pairs(test_idx)

    # Targets y = C[:, v, u] (mod p)
    def gather_y(X):
        out = np.empty((X.shape[0], n), dtype=np.int64)
        for t, (u, v) in enumerate(X):
            out[t] = C[:, v, u]
        return out % p

    y_train = gather_y(X_train)
    y_test = gather_y(X_test)

    if return_torch:
        import torch
        X_train = torch.as_tensor(X_train, dtype=torch.long)
        y_train = torch.as_tensor(y_train, dtype=torch.long)
        X_test = torch.as_tensor(X_test, dtype=torch.long)
        y_test = torch.as_tensor(y_test, dtype=torch.long)

    info = {"rank_fp": int(r), "alpha": float(alpha), "temperature": float(temperature)}
    return X_train, y_train, X_test, y_test, info


# =====================================================================
# Convenience wrapper for dynamic sampling
# =====================================================================

def build_pair_dataset_dynamic(C_current, p, N, alpha=0.5, temperature=1.0,
                               seed=0, return_torch=False, cache_dir=None, cache_tag=None, force_recompute=False):
    """
    Convenience wrapper for constructing a dataset from a current estimate
    of the structure tensor (e.g., during training).

    Parameters
    ----------
    C_current : np.ndarray, shape (n, n, n)
        Current tensor (can be the ground truth or an estimate).
    p : int
        Prime modulus.
    N : int
        Number of training pairs.
    alpha : float, default=0.5
        Fraction of coherence-based samples.
    temperature : float, default=1.0
        Temperature for smoothing coherence weights.
    seed : int, default=0
        Random seed.
    return_torch : bool, default=False
        If True, return torch tensors.

    Returns
    -------
    Same output as build_pair_dataset.
    """
    return build_pair_dataset(
        C=C_current, p=p, N=N, alpha=alpha, temperature=temperature,
        seed=seed, return_torch=return_torch, 
        cache_dir=cache_dir, cache_tag=cache_tag, force_recompute=force_recompute
    )


# =====================================================================
# Example usage
# =====================================================================

# if __name__ == "__main__":
#     p = 2
#     n = 97
#     q = n**2
#     r_train = 0.5
#     N = int(r_train * q)
#     alpha = 1.0

#     rng = np.random.default_rng(0)
#     C = rng.integers(0, p, size=(n, n, n), dtype=np.int64)

#     X_tr, y_tr, X_te, y_te, info = build_pair_dataset(
#         C=C, p=p, N=N, alpha=alpha, temperature=0.8, seed=123, return_torch=False,
#         cache_dir="./../coh_cache", cache_tag="test", force_recompute=False
#     )
#     print(X_tr.shape, y_tr.shape, X_te.shape, y_te.shape)
#     print(info)

