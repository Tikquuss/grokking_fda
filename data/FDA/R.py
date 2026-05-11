import torch
import math

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from FDA.utils import mode_unfolding, mode_folding

############################################################################
############################################################################

def identity_tensor_3d(d1: int, d2: int, d3: int, device=None, dtype=None):
    """
    Create a 3rd-order identity tensor of shape (d1, d2, d3).
    Entry (i,j,k) = 1 if i=j=k < min(d1,d2,d3), else 0.
    """
    n = min(d1, d2, d3)
    I = torch.zeros((d1, d2, d3), device=device, dtype=dtype or torch.float32)
    idx = torch.arange(n, device=device)
    I[idx, idx, idx] = 1
    return I

############################################################################
############################################################################

# def get_tensor_CP(d_1, d_2, d_3, cp_rank, batch_size=1, normalize=True, scale=None, seed=None, generator:torch.Generator=None, verbose=False):
#     if seed :
#         generator = torch.Generator()
#         generator.manual_seed(seed)
#     A = torch.randn(batch_size, d_1, cp_rank, generator=generator) # (batch_size, d_1, cp_rank)
#     B = torch.randn(batch_size, d_2, cp_rank, generator=generator) # (d_2, cp_rank)
#     C = torch.randn(batch_size, d_3, cp_rank, generator=generator) # (d_3, cp_rank)
#     # T[s] = CP_decomposition(A[s], B[s], C[s]) := sum_{l=1}^{cp_rank} A[s,:,l] outer B[s,:,l] outer C[s,:,l]
#     # i.e T[s,i,j,k] = sum_{l=1}^r A[s,i,l] * B[s,j,l] * C[s,k,l]
#     T = torch.einsum('sil,sjl,skl->sijk', A, B, C) # (batch_size, d1, d2, d3)
#     return T.squeeze(0), A.squeeze(0), B.squeeze(0), C.squeeze(0)

def get_tensor_CP(
    d_1, d_2, d_3, cp_rank,
    batch_size=1, normalize=True, scale=None,
    seed=None, generator: torch.Generator=None,
    verbose=False, return_lam=False
):
    # RNG setup
    if generator is None and seed is not None:
        generator = torch.Generator().manual_seed(seed)

    S, r = batch_size, cp_rank

    # Random factors: (S, d, r)
    A = torch.randn(S, d_1, r, generator=generator)
    B = torch.randn(S, d_2, r, generator=generator)
    C = torch.randn(S, d_3, r, generator=generator)

    # Component weights λ (S, r)
    base = (1.0 / math.sqrt(r)) if scale is None else float(scale)
    lam = torch.full((S, r), base, dtype=A.dtype, device=A.device) # (S, r)

    # T[s,i,j,k] = Σ_l A[s,i,l] * B[s,j,l] * C[s,k,l] * λ[s,l]
    T = torch.einsum('sil,sjl,skl,sl->sijk', A, B, C, lam)

    # Optional normalization: set ||T_s||_F = sqrt(d1*d2*d3)
    if normalize:
        target = math.sqrt(d_1 * d_2 * d_3)
        fro = T.reshape(S, -1).norm(dim=1).clamp_min(1e-12)  # use reshape (not view)
        sf = (target / fro)                                   # (S,)
        T = T * sf.view(S, 1, 1, 1)
        lam = lam * sf.view(S, 1)  # keep factors coherent (optional)

    if verbose:
        fro = T.reshape(S, -1).norm(dim=1)
        print(f"||T||_F per sample: {fro}")
        print(f"mean(λ) per sample: {lam.mean(dim=1)}")

    # Squeeze when S=1
    if S == 1:
        T, A, B, C, lam_out = T.squeeze(0), A.squeeze(0), B.squeeze(0), C.squeeze(0), lam.squeeze(0)
        if return_lam:
            return T, A, B, C, lam_out
        else:
            return T, A, B, C
    else:
        if return_lam:
            return T, A, B, C, lam
        else:
            return T, A, B, C


############################################################################
############################################################################


def CP_from_mode_loading_matrices(A, B, C, weights=None):
    """
    A : (d_1, r) or (batch_size, d_1, r)
    B : (d_2, r) or (batch_size, d_2, r)
    C : (d_3, r) or (batch_size, d_3, r)
    weights : (r,) or (batch_size, r)
    """
    if A.ndim == 2:
        A = A.unsqueeze(0)
        B = B.unsqueeze(0)
        C = C.unsqueeze(0)
    if weights is None:
        weights = torch.ones(A.shape[0], A.shape[2], dtype=A.dtype, device=A.device) # (batch_size, r)
    return torch.einsum('sil,sjl,skl,sl->sijk', A, B, C, weights) # (d1, d2, d3)


# if __name__ == '__main__':
    
#     d1, d2, d3 = 2, 3, 4
#     T = torch.arange(d1*d2*d3).reshape(d1, d2, d3)

#     mode = 3
#     T_folded = mode_unfolding(T, mode)
#     T_rec = mode_folding(T_folded, mode, shape=(d1,d2,d3))
#     print(torch.equal(T, T_rec))


# import tensorly as tl
# from tensorly.decomposition import parafac
# # make sure the backend matches what you want
# tl.set_backend('pytorch')   # or 'numpy'

# from tqdm import tqdm
# import matplotlib.pyplot as plt

# n=2
# cp_rank=10
# seed=None
# T_star, A_star, B_star, C_star = get_tensor_CP(n, n, n, cp_rank, batch_size=1, normalize=True, scale=None, seed=seed, verbose=False)

# ranks = []
# errors = []

# for rank in tqdm(list(range(1, cp_rank+20))):
#     weights, factors = parafac(T_star, rank=rank, n_iter_max=500, init='random')
#     A, B, C = factors
#     T=torch.einsum('il,jl,kl,l->ijk', A, B, C,  weights) # (d1, d2, d3)
#     error = ((T - T_star)**2).sum().item()
#     ranks.append(rank)
#     errors.append(error)
#     #print(f"rank={rank}, error={error}")

# fig, ax1 = plt.subplots(figsize=(10, 6))
# ax1.plot(ranks, errors, label='Error')
# ax1.grid(True)
# ax1.set_xlabel('Rank')
# ax1.set_ylabel('Error')
# ax1.tick_params(axis='y')
# ax1.tick_params(axis='x')
# ax1.legend()
# ax1.set_yscale('log')
# # ax1.set_xscale('log')

# plt.show()