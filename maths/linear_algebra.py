import torch 
import numpy as np

import math

import time

import dask
import dask.array as da
# from dask.distributed import Client

########################################################################################
########################################################################################

def l0_norm(W, threshold=1e-4, proportion=False):
    """Computes the l0 norm of a matrix W, defined as the number of non-zero elements.
    W : np.ndarray
        Matrix for which to compute the l0 norm.
    threshold : float
        Threshold value to consider an element as non-zero.
    proportion : bool
        If True, return the proportion of non-zero elements instead of the count.
    """
    #s = len(np.where(W.flatten() > threshold)[0])
    s = (np.abs(W) > threshold).sum().item()
    return s/np.prod(W.shape) if proportion else s

def l0_norm_model(model, threshold=1e-4, proportion=False, only_weights=True, requires_grad=False):
    """Computes the l0 norm of a model, defined as the number of non-zero elements.
    model : nn.Module
        Model for which to compute the l0 norm.
    threshold : float
        Threshold value to consider an element as non-zero.
    proportion : bool
        If True, return the proportion of non-zero elements instead of the count.
    only_weights : bool
        If True, only consider only the weights of the model.
    requires_grad : bool
        If True, only consider the parameters that require gradients.
    """
    if only_weights :
        if requires_grad :
            W = torch.cat([p.data.detach().cpu().flatten() for name, p in model.named_parameters() if 'weight' in name and p.requires_grad])
        else :
            W = torch.cat([p.data.detach().cpu().flatten() for name, p in model.named_parameters() if 'weight' in name])
    else :
        if requires_grad :
            W = torch.cat([p.data.detach().cpu().flatten() for p in model.parameters() if p.requires_grad])
        else :
            W = torch.cat([p.data.detach().cpu().flatten() for p in m.parameters() ])

    return l0_norm(W.numpy(), threshold=threshold, proportion=proportion)


def nuclear_norm_model(model, only_weights=True, requires_grad=False):
    """Computes the nuclear norm of a model, defined as the sum of the singular values.
    model : nn.Module
        Model for which to compute the nuclear norm.
    only_weights : bool
        If True, only consider only the weights of the model.
    requires_grad : bool
        If True, only consider the parameters that require gradients.
    """
    if only_weights :
        if requires_grad :
            return sum([torch.linalg.norm(p.data.detach().cpu(), ord='nuc') for name, p in model.named_parameters() if 'weight' in name and p.requires_grad])
        else :
            return sum([torch.linalg.norm(p.data.detach().cpu(), ord='nuc') for name, p in model.named_parameters() if 'weight' in name])
    else :
        if requires_grad :
            return sum([torch.linalg.norm(p.data.detach().cpu(), ord='nuc') for p in model.parameters() if p.requires_grad])
        else :
            return sum([torch.linalg.norm(p.data.detach().cpu(), ord='nuc') for p in m.parameters() ])

def l_p_norm_model(model, p=2, only_weights=True, requires_grad=False, concat_first=True):
    """Computes the l_p norm of a model, defined as the sum of the p-norms of the weights.
    model : nn.Module
        Model for which to compute the l_p norm.
    p : int
        Order of the norm.
    only_weights : bool
        If True, only consider only the weights of the model.
    requires_grad : bool
        If True, only consider the parameters that require gradients.
    concat_first : bool
        If True, concatenate the weights before computing the norm.
    """
    if concat_first :
        if only_weights :
            if requires_grad :
                W = torch.cat([p.data.detach().cpu().flatten() for name, p in model.named_parameters() if 'weight' in name and p.requires_grad])
            else :
                W = torch.cat([p.data.detach().cpu().flatten() for name, p in model.named_parameters() if 'weight' in name])
        else :
            if requires_grad :
                W = torch.cat([p.data.detach().cpu().flatten() for p in model.parameters() if p.requires_grad])
            else :
                W = torch.cat([p.data.detach().cpu().flatten() for p in m.parameters() ])
        return torch.norm(W.flatten(), p=p)
    else :
        if only_weights :
            if requires_grad :
                return sum([torch.linalg.norm(p.data.detach().cpu().flatten(), ord=p) for name, p in model.named_parameters() if 'weight' in name and p.requires_grad])
            else :
                return sum([torch.linalg.norm(p.data.detach().cpu().flatten(), ord=p) for name, p in model.named_parameters() if 'weight' in name])
        else :
            if requires_grad :
                return sum([torch.linalg.norm(p.data.detach().cpu().flatten(), ord=p) for p in model.parameters() if p.requires_grad])
            else :
                return sum([torch.linalg.norm(p.data.detach().cpu().flatten(), ord=p) for p in m.parameters() ])
        
########################################################################################
########################################################################################

######### 1d regression with square loss

def fit_1d_linear_model(x, y):
    """
    x : array of n 1d input
    y : array of n 1d output
    We want 'a' and 'b' such that 'a*x+b' is close to 'y' under the square distance
    The optimal 'a' and 'b' are ... see the code
    """
    x_bar = np.mean(x)
    y_bar = np.mean(y)
    a = ((x-x_bar) * (y-y_bar)).sum() / ((x-x_bar)**2).sum()
    b = y_bar - a * x_bar
    return a, b

########################################################################################
########################################################################################
######### Get matrices of a specific rank

def get_matrices(
    d_1, d_2, rank, batch_size=1, symmetric=False, normalize=True, scale=None, 
    seed=None, generator:torch.Generator=None, verbose=False):
    """
    Generate a batch of matrices of size (d_1, d_2) with a rank equal to 'rank'
    d_1 : int
        First dimension of the matrix
    d_2 : int
        Second dimension of the matrix
    rank : int
        Rank of the matrix
    batch_size : int
        Number of matrices to generate
    symmetric : bool
        If True, the matrices are symmetric
        If symmetric is True, d_1 must be equal to d_2
    normalize : bool
        If True, the matrices are normalized such that the Frobenius norm is equal to sqrt(d_1*d_2)
    scale : float
        Scale factor to apply to the matrices, if None, scale = 1/sqrt(rank)
        The singular values of the matrices are approximately equal to 'scale'
    seed : int
        Seed for the random number generator
    generator : torch.Generator
        Generator for the random number generator
    verbose : bool
        If True, print the singular values of the matrices

    Return : W ~ (batch_size, d_1, d_2)
    Adapted from : https://github.com/roosephu/deep_matrix_factorization/blob/master/gen_gt.py#L16C1-L29C1
    """
    
    if seed :
        generator = torch.Generator()
        generator.manual_seed(seed)

    assert rank <= min(d_1, d_2), "rank must be less than or equal to min(d_1, d_2)"
    assert not symmetric or d_1==d_2, "d_1 must be equal to d_2 if symmetric is True"
    U = torch.randn(batch_size, d_1, rank, generator=generator) # (batch_size, d_1, rank)
    if symmetric:
        V = U # (batch_size, d_1, rank)
    else:
        V = torch.randn(batch_size, d_2, rank, generator=generator) # (batch_size, d_2, rank)
        
    scaler = 1/math.sqrt(rank) if scale is None else scale
    W = torch.bmm(U, V.transpose(1, 2)) * scaler # (batch_size, d_1, rank) x (batch_size, rank, d_2) = (batch_size, d_1, d_2)
    if normalize :
        # compute W[b] / frobenius_norm(W[b]) for each b
        W = W / torch.norm(W, dim=(1, 2), p='fro', keepdim=True) * np.sqrt(d_1 * d_2) # (batch_size, d_1, d_2)

    U, Sigma, VT = torch.linalg.svd(W) # (batch_size, d_1, d_1), (batch_size, min(d_1, d_2)), (batch_size, d_2, d_2)
    V = VT.transpose(1, 2) # (batch_size, d_2, d_2)

    if verbose:
        print(f"singular values = {Sigma[:,:rank]}, Fro(w) = {torch.norm(W, dim=(1, 2), p='fro')}")
        
    return (W.squeeze(0), U.squeeze(0), Sigma.squeeze(0), V.squeeze(0))  if batch_size==1 else (W, U, Sigma, V)

########################################################################################
########################################################################################
######### Singular value decompotision

"""
For a matrix M, SVD gives Σ, U and V such M = UΣV^T.
The SVD of a matrix M can produce singular vectors with flipped signs and still be mathematically correct because UΣV^T =(−U)Σ(−V^T).
To ensure consistency between our custom SVD implementation and the sklearn PCA, we enforce a consistent sign convention 
for the principal components : we ensure that the largest absolute value in each principal component has a positive sign. 
"""
def enforce_sign_convention_V(V):
    for i in range(V.shape[1]):
        if np.sign(V[np.abs(V[:, i]).argmax(), i]) < 0:
            V[:, i] = -V[:, i]
    return V

def enforce_sign_convention_UV(U, V):
    for i in range(V.shape[1]):
        if np.sign(V[np.abs(V[:, i]).argmax(), i]) < 0:
            V[:, i] = -V[:, i]
            U[:, i] = -U[:, i]
    return U, V

def SVD(M, type_svd="full", r=None, verbose=False):
    """
    Singular value decomposition of M ~ (m, n)
    Return : Lambda, U, V
    With M = U @ Lambda @ V^T
    - Full SVD : |U| = (m, m), |Lambda| = (m, n) and |V| = (n, n)
    - Thin SVD : |U| = (m, min(m, n)), |Lambda| = (min(m, n), min(m, n)) and |V| = (n, min(m, n))
    - Compact SVD : |U| = (m, rank(M)), |Lambda| = (rank(M), rank(M)) and |V| = (n, rank(M))
    - Truncated SVD : |U| = (m, r), |Lambda| = (r, r) and |V| = (n, r)
    """
    assert type_svd in ["full", "thin", "compact", "truncated"]
    
    ##### With this decomposition, |U| = (m, m), |Lambda| = (m, n) and |V| = (n, n)
    if type_svd=="full" :
        U, Lambda_, VT = torch.linalg.svd(M) # (m, m), (min(n,m),), (n, n)
        V = VT.T # (n, n)
        m, n = M.shape

        # Lambda = torch.diag(Lambda_) # (min(n,m), min(n,m))
        # if m > n: # min(n,m) = n, so we whant to move from (n, n) to (m, n) = (n+m-n, n)
        #     # add rows with value 0
        #     #Lambda = torch.concatenate((Lambda, torch.zeros((m-n, n))), axis=0) # (m, n)
        #     Lambda = torch.cat((Lambda, torch.zeros((m-n, n))), axis=0) # (m, n)
        # elif m < n: # min(n,m) = m, so we whant to move from (m, m) to (m, n) = (m, m+n-m)
        #     # add columns with value 0
        #     #Lambda = torch.concatenate((Lambda, torch.zeros((m, n-m))), axis=1) # (m, n)
        #     Lambda = torch.cat((Lambda, torch.zeros((m, n-m))), axis=1) # (m, n)
        
        Lambda = torch.zeros(m, n, dtype=U.dtype) # (m, n)
        Lambda[:min(m, n), :min(m, n)] = torch.diag(Lambda_) # (min(n,m), min(n,m))

    ##### With this decomposition, |U| = (m, min(m, n)), |Lambda| = (min(m, n), min(m, n)) and |V| = (n, min(m, n))
    elif type_svd=="thin" :
        #U, Lambda, VT = torch.linalg.svd(M, full_matrices=False)
        U, Lambda, V = torch.svd(M) # (m, min(m, n)), (min(m, n),), (n, min(m, n))
        VT = V.T # (min(m, n), n)
        Lambda = torch.diag(Lambda) # (min(m, n), min(m, n))

    ##### |U| = (m, r), |Lambda| = (r, r) and |V| = (n, r)
    elif type_svd in ["compact", "truncated"] : # =="compact":
        #U, Lambda, VT = torch.linalg.svd(M, full_matrices=False)
        U, Lambda, V = torch.svd(M) # (m, min(m, n)), (min(m, n),), (n, min(m, n))
        if type_svd=="truncated": assert r is not None
        else : 
            # rank(M) = number of non zero eigen values <= min(m, n)
            r = torch.linalg.matrix_rank(M).item()
            #r = (Lambda > 0).sum().item() # singular values are non-negative real numbers
        U = U[:,:r] # (m, r)
        Lambda = torch.diag(Lambda[:r]) # (r, r)
        V = V[:,:r] # (n, r)
        VT = V.T # (r, n)

    if verbose : 
        print(f"SVD Error : {torch.dist(U @ Lambda @ VT, M).item()}")

    return Lambda, U, V

"""
# from sklearn.decomposition import TruncatedSVD
# from scipy.sparse import csr_matrix
# X_dense = model_repr + 0
# X_dense[:, 2 * np.arange(50)] = 0
# X = csr_matrix(X_dense)
# svd = TruncatedSVD(n_components=K, n_iter=7, random_state=42)
# svd.fit(X)
# print(svd.explained_variance_ratio_)
# print(svd.explained_variance_ratio_.sum())
# print(svd.singular_values_)
"""

def np_SVD(M, type_svd="full", r=None, verbose=False):
    """
    Singular value decomposition of M ~ (m, n)
    Return : Lambda, U, V
    With M = U @ Lambda @ V^T : |U| = (m, m), |Lambda| = (m, n) and |V| = (n, n)
    """
    assert type_svd in ["full", "thin", "compact", "truncated"]

    U, Lambda_, VT = np.linalg.svd(M) # (m, m), (min(n,m),), (n, n)
    V = VT.T # (n, n)
    m, n = M.shape 
    K = min(m, n)
    Lambda = np.zeros((m, n), dtype=float) # (m, n)
    Lambda[:K, :K] = np.diag(Lambda_) # (min(n,m), min(n,m))
    
    #### With this decomposition, |U| = (m, m), |Lambda| = (m, n) and |V| = (n, n)
    if type_svd=="full":
        #return Lambda, U, V
        pass

    ##### With this decomposition, |U| = (m, min(m, n)), |Lambda| = (min(m, n), min(m, n)) and |V| = (n, min(m, n))
    elif type_svd=="thin" :
        Lambda, U, V = Lambda[:K, :K], U[:, :K], V[:, :K] # (min(m, n), min(m, n)), (m, min(m, n)), (n, min(m, n))

    ##### |U| = (m, r), |Lambda| = (r, r) and |V| = (n, r)
    elif type_svd in ["compact", "truncated"] : # =="compact":
        if type_svd=="truncated": assert r is not None
        else : 
            # rank(M) = number of non zero eigen values <= min(m, n)
            r = np.linalg.matrix_rank(M)
            #r = (Lambda > 0).sum().item() # singular values are non-negative real numbers
    
        U = U[:,:r] # (m, r)
        Lambda = Lambda[:r, :r] # (r, r)
        V = V[:,:r] # (n, r)

    if verbose : print(f"SVD Error : {np.linalg.norm(U @ Lambda @ V.T - M)}")

    return Lambda, U, V

def np_component(M, verbose=False):
    """
    Get the right singular vector and the square of the singular value of M ~ (m, n)
    Assume the svd M = U @ Lambda @ V^T : |U| = (m, m), |Lambda| = (m, n) and |V| = (n, n)
    Then M.T @ M = V @ Lambda^2 @ V^T ~ (n, n)
    If n <<<< m, this significantly reduce the cost of obtaining the right singular vectors
    """
    m, n = M.shape
    Gram = M.T @ M # V @ Lambda^2 @ V^T (n, n)
    try :
        R = np.linalg.eigh(Gram)
        Lambda_square, V = R.eigenvalues, R.eigenvectors # (n,), (n, n)
    except AttributeError: #'tuple' object has no attribute 'eigenvalues'
        Lambda_square, V = np.linalg.eig(Gram)

    Lambda_square = np.diag(Lambda_square) # (n, n)
    if verbose : print(f"EVD Error : {np.linalg.norm(V @ Lambda_square @ V.T - Gram)}")
    
    #Lambda = Lambda_square**0.5 # (n, n)
    if n < m :
        Lambda = np.zeros((m, n), dtype=float) # (m, n)
        Lambda[:n, :n] = Lambda_square**0.5 # (n, n)
    else :
        Lambda = Lambda_square[:m]**0.5 # (m, n)

    return Lambda, V # (m, n), (n, n)

# def dask_svd(np_array, verbose=True):
#     """
#     https://examples.dask.org/machine-learning/svd.html
#     np_array : numpy array of shape (m, n)
#     """
#     with Client(processes=False, threads_per_worker=4, n_workers=1, memory_limit='10GB') as client :
#         M = da.from_array(np_array)#.persist() # (m, n)
#         # Thin SVD : coerce_signsbool is whether or not to apply sign coercion to singular vectors in order to maintain deterministic results.
#         U, Lambda, VT = da.linalg.svd(M, coerce_signs=True) # (m, min(m, n)), (min(m, n),), (min(m, n), n)
#         #dask.visualize(U, Lambda, VT)
#         U, Lambda, VT = U.compute(), Lambda.compute(), VT.compute() # (m, min(m, n)), (min(m, n),), (min(m, n), n)
#         Lambda = np.diag(Lambda) # (min(m, n), min(m, n))
#         if verbose : print(f"SVD Error : {np.linalg.norm(U @ Lambda @ VT - M).compute()}")
#         return Lambda, U, VT.T # (min(m, n), min(m, n)), (m, min(m, n)), (n, min(m, n))


if __name__ == "__main__":
    M = torch.tensor([
        [1, 0, 0, 0],
        [0, 3, 0, 0],
        [0, 0, 0, 0.0],
    ]) # (3, 4), r=2
    #M=M.T # (4, 3), r=2

    # Lambda, U, V = SVD(M, type_svd="full", verbose=True)
    # Lambda, U, V = SVD(M, type_svd="thin", verbose=True)
    # Lambda, U, V = SVD(M, type_svd="compact", verbose=True)
    # Lambda, U, V = SVD(M, type_svd="truncated", r=1, verbose=True)

    M = M.numpy()
    # Lambda, U, V = np_SVD(M, type_svd="full", verbose=True)
    # Lambda, U, V = np_SVD(M, type_svd="thin", verbose=True)
    Lambda, U, V = np_SVD(M, type_svd="compact", verbose=True)
    # Lambda, U, V = np_SVD(M, type_svd="truncated", r=1, verbose=True)

    print(U.shape, Lambda.shape, V.shape)



# if __name__ == "__main__":

#     N, d = 2, 3 # 10**2, 10
#     #N, d = 10**3, 28*28*2 # (m, n)
#     #N, d = 10**4, 28*28*2 # (m, n)
#     print("(m, n) :", N, d)
#     H = np.random.normal(size=(N, d))    

#     start_time = time.time()
#     Lambda, U, V = np_SVD(H, verbose=True)
#     print(Lambda.shape, V.shape, U.shape)
#     print(f"Sklearn method execution time: {time.time() - start_time:.4f} seconds")
#     #U, V = enforce_sign_convention_UV(U, V)
#     print(Lambda)
#     print(V)

#     print("="*60)

#     start_time = time.time()
#     Lambda, V = np_component(H, verbose=True)
#     print(Lambda.shape, V.shape)
#     print(f"Custom method execution time: {time.time() - start_time:.4f} seconds")
#     #V = enforce_sign_convention_V(V)
#     print(Lambda)
#     print(V)


