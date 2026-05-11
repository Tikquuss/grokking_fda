import numpy as np
from numpy.linalg import lstsq, svd
import torch
from torch import nn

# -----------------------------
# Utilities
# -----------------------------
def build_C_slices(C):
    """
    Given C with shape (n, n, n), return list [C_1, ..., C_n] where
    (C_i)_{ℓ,m} = C[i, ℓ, m]. We'll also return its transposes R_i0 = C_i^T.

    Parameters
    ----------
    C : np.ndarray, shape (n, n, n)

    Returns
    -------
    C_list : list of np.ndarray, each (n, n)
    Rt0_list : list of np.ndarray, each (n, n), where Rt0_i = C_i^T
    """
    n = C.shape[0]
    C_list = [C[i, :, :] for i in range(n)]
    Rt0_list = [Ci.T.copy() for Ci in C_list]
    return C_list, Rt0_list

def stack_operator_norm(C_list):
    """
    Heuristic scalar for initialization scaling: ||[C_1 ... C_n]||_op
    """
    n = len(C_list)
    M = np.concatenate(C_list, axis=1)  # (n, n*n)
    # spectral norm via SVD
    s = svd(M, compute_uv=False)[0]
    return s

def compress_regular_rep(R0_list, m):
    """
    Compress the n x n regular representation to m x m via a projector P in R^{n x m}:
        R_i <- P^T R0_i P

    P is chosen from leading left singular vectors of sum_i R0_i R0_i^T.

    Parameters
    ----------
    R0_list : list of (n, n) arrays
    m : int, target size

    Returns
    -------
    R_list : list of (m, m) arrays
    P : (n, m) array used for compression
    """
    n = R0_list[0].shape[0]
    if m == n:
        P = np.eye(n)
        return [R.copy() for R in R0_list], P

    S = sum(R @ R.T for R in R0_list)  # (n, n), PSD
    U, s, _ = svd(S)
    P = U[:, :m].copy()  # (n, m)
    PtP = P.T @ P  # ≈ I
    PtP_inv = np.linalg.inv(PtP)
    R_list = [(P.T @ R @ P) @ PtP_inv for R in R0_list]
    return R_list, P

def vec(A):
    """Vec by column (Fortran order), consistent with kron identities."""
    return A.reshape(-1, order='F')

def unvec(v, shape):
    """Inverse of vec()."""
    return v.reshape(shape, order='F')

# -----------------------------
# Loss (NumPy version, no grad)
# -----------------------------
def compute_loss_numpy(R_list, C, lam=None, mu_unital=0.0):
    """
    Sum_{i,j} || R_i R_j - sum_k C[i,j,k] R_k ||_F^2 + mu_unital * || sum_i lam_i R_i - I ||_F^2
    """
    n = C.shape[0]
    m = R_list[0].shape[0]
    # precompute S_ij = sum_k C_ijk R_k
    loss = 0.0
    for i in range(n):
        for j in range(n):
            S = sum(C[i, j, k] * R_list[k] for k in range(n))
            D = R_list[i] @ R_list[j] - S
            loss += float(np.sum(D * D))
    if lam is not None and mu_unital > 0.0:
        U = sum(lam[i] * R_list[i] for i in range(n)) - np.eye(m)
        loss += mu_unital * float(np.sum(U * U))
    return loss

# -----------------------------
# ALS solver (NumPy)
# -----------------------------
def als_solver(C, m, lam=None, mu_unital=0.0, ridge=1e-6, max_iter=200, tol=1e-9, verbose=True, seed=0):
    """
    Alternating Linear Least Squares for:
        R_i R_j ≈ sum_k C_ijk R_k,  for all i,j
    with optional unital penalty enforced softly or exactly (see below).

    We solve for each R_i by linearizing with vec identities:
        vec(R_i R_j) = (R_j^T ⊗ I) vec(R_i).
    For fixed {R_ℓ}_{ℓ≠i}, we build a linear system A_i x_i ≈ b_i in x_i = vec(R_i).

    Unital constraint:
        - If lam is not None and mu_unital == np.inf, we enforce it as hard linear equalities:
            sum_i lam_i R_i = I  ⇒  linear equalities on x_i.
          Implemented here by solving for R_{i0} last and eliminating it.
        - Otherwise, we add a penalty term mu_unital * ||sum_i lam_i R_i - I||_F^2.

    Parameters
    ----------
    C : np.ndarray (n, n, n)  structure constants
    m : int, target matrix size
    lam : None or np.ndarray (n,)  coefficients of the unit (if unital)
    mu_unital : float (>=0) or np.inf
    ridge : float, Tikhonov regularization for linear solves
    max_iter : int
    tol : float, stopping criterion on loss improvement
    verbose : bool
    seed : int

    Returns
    -------
    R_list : list of (m,m) arrays
    history : list of floats (loss per iteration)
    """
    rng = np.random.default_rng(seed)
    n = C.shape[0]

    # Initialization: regular rep R_i = C_i^T, then compress if m < n
    _, R0_list_nxn = build_C_slices(C)
    R_list, _ = compress_regular_rep(R0_list_nxn, m)

    # Small noise helps escape symmetries
    for i in range(n):
        R_list[i] += 1e-4 * rng.standard_normal((m, m))

    def build_bij(i, j, R_list):
        """Compute b_ij = vec(sum_k C[i,j,k] R_k)."""
        S = sum(C[i, j, k] * R_list[k] for k in range(n))
        return vec(S)

    history = []
    prev_loss = compute_loss_numpy(R_list, C, lam=lam, mu_unital=(0.0 if mu_unital == np.inf else mu_unital))
    history.append(prev_loss)
    if verbose:
        print(f"[ALS] iter=0 loss={prev_loss:.6e}")

    # If hard unital: we'll eliminate one R_i using the equation sum lam_i R_i = I.
    hard_unital = (lam is not None) and (mu_unital == np.inf)
    anchor = None
    if hard_unital:
        # pick an index with lam[anchor] ≠ 0
        nonzero = np.flatnonzero(np.abs(lam) > 0)
        if len(nonzero) == 0:
            raise ValueError("lam has no non-zero entries; can't enforce unital exactly.")
        anchor = int(nonzero[0])

    for it in range(1, max_iter + 1):
        # Optionally enforce the hard unital constraint by eliminating R_anchor
        if hard_unital:
            # R_anchor = (I - sum_{i!=anchor} lam_i R_i) / lam_anchor
            tmp = sum(lam[i] * R_list[i] for i in range(n) if i != anchor)
            R_list[anchor] = (np.eye(m) - tmp) / lam[anchor]

        # Cycle through variables
        for i in range(n):
            if hard_unital and i == anchor:
                continue  # determined by hard constraint

            # Build normal equations for x_i = vec(R_i)
            # Sum over j: (R_j^T ⊗ I) x_i ≈ b_ij
            # Also add coupling from equations where R_i appears on the right: R_l R_j ≈ sum_k C_ljk R_k
            # contributes -C_lji * I * x_i to the RHS when k = i.
            A_blocks = []
            b_blocks = []

            I_m = np.eye(m)
            for j in range(n):
                Kj = np.kron(R_list[j].T, I_m)      # (m^2, m^2)
                bj = build_bij(i, j, R_list)
                # subtract the part involving R_i on RHS: bj -= C[i,j,i] vec(R_i) (but that's unknown)
                # Better: move it to LHS by adding C[i,j,i]*I term
                # To avoid bias, we put everything on LHS in one go after assembly.

                A_blocks.append(Kj)
                b_blocks.append(bj)

            # Now subtract the RHS terms that depend on R_i: for all j, RHS has sum_k C_ijk vec(R_k)
            # The k=i part is C_iji * vec(R_i), so bring it to LHS:
            # (Kj - C_iji * I) x_i ≈ bj - sum_{k≠i} C_ijk vec(R_k)
            # Implement efficiently:
            A = np.vstack(A_blocks)  # (n*m^2, m^2)
            b = np.concatenate(b_blocks, axis=0)  # (n*m^2,)

            # Subtract contributions of k≠i from b
            rhs_dep = np.zeros_like(b)
            row_offset = 0
            for j in range(n):
                tmp = sum(C[i, j, k] * vec(R_list[k]) for k in range(n) if k != i)
                rhs_dep[row_offset:row_offset + m * m] = tmp
                row_offset += m * m
            b = b - rhs_dep

            # Modify A by subtracting C_iji * I on each block-row
            row_offset = 0
            A = A.copy()
            Id = np.eye(m * m)
            for j in range(n):
                A[row_offset:row_offset + m * m, :] -= C[i, j, i] * Id
                row_offset += m * m

            # Ridge regularization
            # Solve (A^T A + ridge I) x = A^T b
            AtA = A.T @ A + ridge * np.eye(m * m)
            Atb = A.T @ b
            x_i = np.linalg.solve(AtA, Atb)
            R_list[i] = unvec(x_i, (m, m))

        # Soft unital penalty step (gradient-ish projection)
        if (lam is not None) and (not hard_unital) and (mu_unital > 0.0):
            U = sum(lam[i] * R_list[i] for i in range(n)) - np.eye(m)
            # One gradient step to reduce ||U||^2: d/dR_i = 2*mu*lam_i U
            eta = 0.1  # small step
            for i in range(n):
                R_list[i] -= eta * (2.0 * mu_unital * lam[i]) * U

        # Non-triviality normalization: sum ||R_i||_F^2 = m (arbitrary gauge)
        total_norm2 = sum(np.sum(R * R) for R in R_list)
        if total_norm2 > 0:
            scale = np.sqrt(m / total_norm2)
            R_list = [scale * R for R in R_list]

        # Track loss
        loss = compute_loss_numpy(R_list, C, lam=lam,
                                  mu_unital=(0.0 if hard_unital else mu_unital))
        history.append(loss)
        if verbose and (it % 10 == 0 or it <= 3):
            print(f"[ALS] iter={it} loss={loss:.6e}")
        if abs(history[-2] - history[-1]) < tol:
            if verbose:
                print(f"[ALS] converged at iter={it}, loss={loss:.6e}")
            break

    return R_list, history

# -----------------------------
# PyTorch solver (Autograd Gauss–Newton/LM-ish)
# -----------------------------
class RepResidualLoss(nn.Module):
    def __init__(self, C, lam=None, mu_unital=0.0):
        super().__init__()
        C_np = np.asarray(C, dtype=np.float64)
        self.n = C_np.shape[0]
        self.register_buffer('C', torch.tensor(C_np, dtype=torch.double))
        if lam is not None:
            self.register_buffer('lam', torch.tensor(lam, dtype=torch.double))
        else:
            self.lam = None
        self.mu_unital = float(mu_unital)

    def forward(self, R):  # R: (n, m, m)
        n, m, _ = R.shape
        # residual: sum_{i,j} ||R_i R_j - sum_k C_ijk R_k||_F^2
        loss = R.new_tensor(0.0, dtype=torch.double)
        for i in range(n):
            Ri = R[i]
            for j in range(n):
                Rj = R[j]
                S = sum(self.C[i, j, k] * R[k] for k in range(n))
                D = Ri @ Rj - S
                loss = loss + (D * D).sum()
        if (self.lam is not None) and (self.mu_unital > 0.0):
            U = sum(self.lam[i] * R[i] for i in range(n)) - torch.eye(m, dtype=torch.double, device=R.device)
            loss = loss + self.mu_unital * (U * U).sum()
        return loss

def torch_solver(C, m, lam=None, mu_unital=0.0, max_iter=2000, lr=1e-2, device='cpu', verbose=True, seed=0):
    """
    Autograd-based refinement. Works well from ALS init or regular-rep compression.

    Strategy:
      1) Initialize with regular rep and/or ALS result.
      2) Optimize the loss by LBFGS or Adam.
      3) Re-normalize to avoid trivial solution.

    Returns (R_list, history)
    """
    torch.manual_seed(seed)
    n = C.shape[0]

    # Init from compressed regular rep
    _, R0_list_nxn = build_C_slices(C)
    R0_list, _ = compress_regular_rep([R.T for R in R0_list_nxn], m)  # we already stored as transposes above
    R0 = np.stack(R0_list, axis=0)  # (n, m, m)

    R = nn.Parameter(torch.tensor(R0, dtype=torch.double, device=device))
    loss_fn = RepResidualLoss(C, lam=lam, mu_unital=mu_unital).to(device)

    # Try LBFGS first (good for small/moderate problems)
    optimizer = torch.optim.LBFGS([R], lr=lr, max_iter=20, history_size=10, line_search_fn='strong_wolfe')
    history = []

    def closure():
        optimizer.zero_grad()
        loss = loss_fn(R)
        loss.backward()
        return loss

    # Run several LBFGS rounds, reprojecting the scale
    for it in range(max_iter):
        loss = optimizer.step(closure)
        history.append(float(loss.item()))

        # Non-triviality gauge
        with torch.no_grad():
            norm2 = (R * R).sum()
            if norm2 > 0:
                scale = (R.shape[1] ** 0.5) / (norm2 ** 0.5)  # target sum||R_i||_F^2 ≈ m
                R.mul_(scale)

        if verbose and (it % 20 == 0 or it < 5):
            print(f"[Torch] iter={it} loss={history[-1]:.6e}")
        if it > 5 and abs(history[-1] - history[-2]) < 1e-10:
            if verbose:
                print(f"[Torch] converged at iter={it}, loss={history[-1]:.6e}")
            break

    R_list = [R[i].detach().cpu().numpy() for i in range(n)]
    return R_list, history

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # Example: random associative algebra created from a random set of matrices,
    # then projecting structure constants from left regular rep.
    # For a *real* associative C, plug your tensor directly.
    n = 4
    m = 6  # target rep size (≤ n typically). Set m=n for exact regular rep.
    rng = np.random.default_rng(0)

    # Build an associative example by construction:
    # pick base matrices T_i (n x n), define multiplication via left-regular action.
    # Here we use the canonical regular rep from an arbitrary algebra given by C.
    # For demo, let's use a random *commutative* algebra by simultaneous diagonal matrices.
    D = [np.diag(rng.normal(size=n)) for _ in range(n)]
    # Structure constants from D (left regular rep): L_i = D_i, read C from (L_i)_{rj} = C_{ijr}
    # So C_{ijr} = (L_i)_{rj} = (D_i)_{rj}
    # For diagonal, (D_i)_{rj} = 0 if r≠j, else (D_i)_{jj}
    C = torch.zeros((n, n, n))
    for i in range(n):
        for j in range(n):
            for r in range(n):
                C[i, j, r] = D[i][r, j]  # = 0 unless r=j, then diag entry

    # Unital vector: here identity is the vector of all zeros except the one matching L = I.
    # For the diagonal case above, if some linear combo sum_i lam_i D_i = I holds, set lam accordingly.
    # We'll skip lam here; you can set lam = solution of C_(1)^T lam = vec(I) as in your proposition.
    
    # n=2
    # C = torch.tensor([[[4., 0.],  [5., 0.]], [[5., 0.], [0., 5.]]])

    from utils import is_associative_algebra, is_commutative_algebra, is_unitary_algebra
    print("Is commutative algebra:", is_commutative_algebra(C))
    print("Is associative algebra:", is_associative_algebra(C))
    print("Is unital algebra:", is_unitary_algebra(C))

    C = C.numpy()
    R_list = [C[i].T+0 for i in range(n)]  # regular rep slices
    print("Initial loss:", compute_loss_numpy(R_list, C, lam=None, mu_unital=0.0))

    # Is associative algebra: False
    # Initial loss: 48.46293815668437

    
    
    

    max_iter=5

    # Run ALS
    R_als, hist_als = als_solver(C, m=m, lam=None, mu_unital=0.0, max_iter=max_iter, verbose=True)

    # Refine with PyTorch
    R_torch, hist_torch = torch_solver(C, m=m, lam=None, mu_unital=0.0, max_iter=max_iter, verbose=True)

    # Final residual check
    print("ALS final loss:", compute_loss_numpy(R_als, C))
    print("Torch final loss:", compute_loss_numpy(R_torch, C))
