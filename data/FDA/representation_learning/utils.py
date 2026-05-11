import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, Normalizer
import random

########################################################################################
########################################################################################

# Set the working directory to the parent directory of your top-level package
import os, sys
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from models.utils import face_splitting_product_numpy

def np_vec(A, order='F'): 
    """
    Vectorize a square matrix in column-major order.
    It stacks the columns of A into a vector (equivalently, flattens A^T row-wise).

    Parameters
    ----------
    A : np.ndarray (m, n).

    Returns
    -------
    np.ndarray (m*n,).
    """
    return A.reshape(A.shape[0]*A.shape[1], order=order)

def np_vec_batch(A, order='F'): return A.reshape(A.shape[0], A.shape[1]*A.shape[2], order=order)

def np_unvec(x, m, n, order='F'):
    """
    Inverse of the vectorization operator : mn ---> (m, n)
    https://math.stackexchange.com/a/3122442/1020794
    """
    #Im, In = np.eye(m), np.eye(n)
    #assert np.allclose(x.reshape((m, n), order='F'), np.kron(np_vec(In).T, Im) @ np.kron(In, np.expand_dims(x, 1)))
    return x.reshape((m, n), order=order)


def np_unvec_batch(X, m, n, order='F'):
    """
    Inverse of the vectorization operator for a batch of vectors : (N, mn) ---> (N, m, n)
    https://math.stackexchange.com/a/3122442/1020794
    """
    N, mn = X.shape
    assert mn == m*n, f"Expected last dim {m*n}, got {mn}"

    #Im, In = np.eye(m), np.eye(n)
    #A = np.kron(np_vec(In).T, Im) @ np.kron(In, np.expand_dims(X, 1)) # (N, m, n)
    #assert np.allclose(X.reshape(N, m, n, order='F'), A)

    return X.reshape(N, m, n, order=order)

def avg_cosine_similarity(X, Y):
    """
    Average cosine similarity between rows of X and Y.
    X, Y : np.ndarray of shape (N, d)
    """
    return np.mean(
        np.sum(
            (X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)) *
            (Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)),
            axis=1
        )
    )
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8) # (N, d)
    Y_norm = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8) # (N, d)
    return (X_norm * Y_norm).sum(axis=1).mean()

def build_design_matrix(F_l : np.ndarray, F_r : np.ndarray, interaction_type : str) -> np.ndarray  :
    """
    Build design matrix X from left and right features F_l, F_r.
    F_l : np.ndarray of shape (N, m1^2)
        Left features for N training pairs.
    F_r : np.ndarray of shape (N, m1^2)
        Right features for N training pairs.
    interaction_type : str
        Type of interaction to use for building the design matrix.
        One of {"kronecker", "hadamard", "matrix"}.
    Returns:
        X : np.ndarray of shape (N, d)
            Design matrix.
            d = m1^4 if interaction_type == "kronecker"
            d = m1^2 if interaction_type == "hadamard"
            d = m1^2 if interaction_type == "matrix"
    """
    # ---- build design matrix ----
    if interaction_type == "kronecker":
        # ---- build Kronecker product ----
        #X = np.einsum("ni,nj->nij", F_r, F_l).reshape(N, -1)  # (N, m1^4)
        X = face_splitting_product_numpy(F_r, F_l)  # (N, m1^4)
    elif interaction_type == "hadamard":
        # ---- build Hadamard product ----
        X = F_r * F_l  # (N, m1^2)
    elif interaction_type == "matrix":
        # ---- build matrix product ----

        c = F_l.shape[1]

        # if c is not a perfect square, but can be write c = a * b for two integers a, b,
        # we can still do the matrix product by reshaping to (a, b) matrices
        # we need to ensure a is closest to m2 as possible to minimize distortion, and b = c // a
        # a do not need to be equal to b or to be int(sqrt(c))

        a = int(np.sqrt(c))
        b = c // a
        if a*b != c :
            a = int(np.sqrt(c))
            while c % a != 0 :
                a -= 1
            b = c // a

        # X_mat = np.einsum("nik,nkj->nij", np_unvec_batch(F_r, a, b), np_unvec_batch(F_l, a, b)) # (N, a, b) x (N, b, a) -> (N, a, a)
        # X = np_vec_batch(X_mat)  # (N, c)

        X_mat = F_r.reshape(-1, a, b) @ F_l.reshape(-1, b, a) # (N, a, b) x (N, b, a) -> (N, a, a)
        X = X_mat.reshape(-1, a * a)  # (N, c)
    else:
        raise ValueError("interaction_type must be 'kronecker', 'hadamard' or 'matrix'")
        
    return X


def build_projector(X, input_dim, output_dim,  proj_type="random", do_qr=False, seed=None):
    """
    Build a linear projector from R^{input_dim} to R^{output_dim}.
    Args:
        X : np.ndarray of shape (N, input_dim)
            Data to fit the projector if proj_type="pca".
        input_dim : int
            Input dimension.
        output_dim : int
            Output dimension.
    proj_type : str
        One of {"random", "pca", "identity"}.
    """
    if proj_type == "random":
        # Gaussian random + orthonormalize rows
        P = np.random.randn(output_dim, input_dim) / np.sqrt(output_dim) # (output_dim, input_dim)
        # Orthonormal rows via QR
        if do_qr:
            P, _ = np.linalg.qr(P.T); P = P.T # (output_dim, input_dim)
    elif proj_type == "pca":
        P = PCA(n_components=output_dim, whiten=True, random_state=seed).fit(X).components_ # (output_dim, input_dim)
    elif proj_type == "identity":
        assert input_dim == output_dim, "For identity projection, need input_dim == output_dim"
        P = np.eye(input_dim) # (output_dim, input_dim)
    else:
        raise ValueError("proj_type must be 'random' or 'pca' or 'identity'")
    return P
        

def normalize_function(X, method):
    """
    Normalize design matrix X.
    X : np.ndarray of shape (N, d)
        Design matrix.
    method : str
        Normalization method.
        One of {"standard", "l2"}.
    Returns:
        X_norm : np.ndarray of shape (N, d)
            Normalized design matrix.
    """
    if method in ["standard", "standardscaler"]:
        scaler = StandardScaler()
        X_norm = scaler.fit_transform(X)
    elif method in ["l2", "normalizer"]:
        scaler = Normalizer()
        X_norm = scaler.fit_transform(X)
    elif method in ["none", "None", None]:
        X_norm = X
        scaler = None
    else:
        raise ValueError("method must be 'standard' or 'l2'")
    
    return X_norm, scaler

def representation_probe(
        F_l : torch.Tensor,
        F_r : torch.Tensor,
        F : torch.Tensor,
        interaction_type = "kronecker", 
        m2_square : int = None,
        kappa : float = None,
        project_first = False,
        proj_type : str = "random",
        do_qr : bool = False,
        normalize : str = "None",
        alpha : float = 1e-3,
        fit_intercept=False,
        seed : int = None
    ) -> dict:
    """
    Probe whether model features capture algebra-like structure.

    Problem setup:
        We want to test if the features produced by a model for elements of an algebra
        satisfy an approximate bilinear relation of the form

            f(u × v) ≈ W_(3) ( (P^r f^r(v)) ⊗ (P^l f^l(u)) ) = W_(3) (P^r ⊗ P^l) (f^r(v) ⊗ f^l(u))

        where:
            - f^l(u) ∈ R^{m1^2} is the feature vector of element u when it appears on the left,
            - f^r(v) ∈ R^{m1^2} is the feature vector of element v when it appears on the right,
            - f(u × v) ∈ R^{m^2} is the feature vector of the product u × v at the unembedding layer,
            - P^l, P^r are linear projections from R^{m1^2} to R^{m2^2},
            - W_(3) is a linear map from R^{m2^4} to R^{m^2},
            - ⊗ is the Kronecker (tensor) product.

        This reduces to a supervised linear regression problem:
            Input  X(u,v) = (P^r f^r(v)) ⊗ (P^l f^l(u)) = (P^r ⊗ P^l) (f^r(v) ⊗ f^l(u)) ∈ R^{m2^4}
            Output Y(u,v) = f(u × v) ∈ R^{m^2}

        We fit W_(3) by ridge regression and measure:
            - L_rep : mean squared error between predicted and true features,
            - A_rep : average cosine similarity between predicted and true features.

    Args:
        F_l : torch.Tensor of shape (N, m1^2)
            Left features for N training pairs.
        F_r : torch.Tensor of shape (N, m1^2)
            Right features for N training pairs.
        F : torch.Tensor of shape (N, m^2)
            Target unembedding features for the corresponding N pairs.
        interaction_type : str, {"kronecker", "hadamard", "matrix"}
            How to combine the projected features F_l and F_r into a design matrix X:
                - "kronecker": Kronecker product X = F_l ⊗ F_r ∈ R^{m2^4}
                - "hadamard": Hadamard (elementwise) product X = F_l ⊙ F_r ∈ R^{m2^2}
                - "matrix": Matrix product X = mat(F_l) @ mat(F_r) ∈ R^{m2^2}, 
                            where mat(.) reshapes a vector in R^{m2^2} to a matrix in R^{m2×m2}.
        m2_square : int, optional
            Square of the reduced projection dimension. If None, it is set automatically based on kappa.
        kappa : float, default=None
            Controls the reduced projection dimension. We set m2 such that m2^2 ≤ m
            and m2^2 ≤ (N/kappa)**0.5, ensuring the regression problem is not trivial.
            if m2_square is provided, kappa is ignored.
            Otherwise, if kappa is provided:
                - if kappa is None, we set m2_square = m.
                - otherwise, m2_square = min(m, int((N/kappa)^(1/2))).
        project_first : bool, default=False
            Whether to project the features F_l and F_r first before building the design matrix X.
        proj_type : str, {"random", "pca", "identity"}
            How to pick the projections P^l and P^r:
                - "random": Gaussian random projections (orthonormalized).
                - "pca": PCA projection fitted on F_l and F_r separately.
                - "identity": Identity projection (requires m1 == m2).
        do_qr : bool, default=False
            If proj_type="random", whether to orthonormalize the random projection via QR.
        normalize : str, {"None", "StandardScaler", "Normalizer"}
            Optional preprocessing applied to the design matrix X.
        alpha : float, default=1.0
            Regularization strength for ridge regression.
        fit_intercept : bool, default=False
            Whether to fit the intercept in ridge regression.
        seed : int
            Random seed for reproducibility.

    Returns:
        dict with keys:
            - "reg" : fitted Ridge regression model (sklearn).
            - "scaler" : fitted scaler (sklearn) or None if no normalization,
            - "Y_pred" : predicted features of shape (N, m^2)
            - "m2" : reduced dimension parameter used,
            - "L_rep" : mean squared error (lower = better algebra fit),
            - "A_rep" : cosine similarity in [-1, 1] (higher = better alignment),


    Notes:
        - If proj_type="random", multiple seeds can be used to estimate variance.
        - If proj_type="pca", the projection adapts to anisotropy in F_l/F_r.
        - The problem is non-trivial because we restrict m2 so that X has much
          lower dimension than the raw Kronecker space R^{m1^4}.
    """

    if seed is not None : 
        old_state_torch = torch.random.get_rng_state()
        old_state_np = np.random.get_state(legacy=True)
        #old_state_random = random.getstate()

        torch.manual_seed(seed)
        np.random.seed(seed)
        #random.seed(seed)

    N, m1_square = F_l.shape
    m_square = F.shape[1]
    assert F_r.shape == (N, m1_square), f"F_r must have shape {(N, m1_square)}"
    assert F.shape == (N, m_square), f"F must have shape {(N, m_square)}"

    # ---- choose m2 ----
    if m2_square is None:
        # Choose m2 st. m2^4 <= m^2 and m2^4 <= N/kappa
        m = int(np.sqrt(m_square))

        # if kappa is None : m2 = int(np.sqrt(m))
        # else : m2 = min(int(np.sqrt(m)), int((N / kappa) ** 0.25))
        # m2 = max(m2, 1)  # ensure m2 >= 1
        # m2_square = m2 * 2

        # it is better to choose m2^2 instead of m2, to avoid too much distortion when m is small
        if kappa is None : m2_square = m
        else : m2_square = min(m, int((N / kappa)**0.5))
        m2_square = max(m2_square, 1)  # ensure m2^2 >= 1
    if proj_type == "identity":
        #assert m1_square == m2_square, "For identity projection, need m1^2 == m2^2"
        m2_square = m1_square


    if project_first :
        # We first project the features to m2^2, then build the design matrix X
        # This is more efficient when m2 << m1
        F_l = F_l.numpy()  # (N, m1^2)
        F_r = F_r.numpy()  # (N, m1^2)
        # ---- projectors ----
        P_l = build_projector(F_l, m1_square, m2_square, proj_type=proj_type, do_qr=do_qr, seed=seed) # (m2^2, m1^2)
        P_r = build_projector(F_r, m1_square, m2_square, proj_type=proj_type, do_qr=do_qr, seed=seed) # (m2^2, m1^2)
        # ---- project features ----
        Fl_proj = F_l @ P_l.T  # (N, m2^2)
        Fr_proj = F_r @ P_r.T  # (N, m2^2)
        # ---- build design matrix ----
        X = build_design_matrix(Fl_proj, Fr_proj, interaction_type)
    else :
        # We first build the design matrix X in the full m1^4 space, then project to m2^4
        # This is more efficient when m2 is close to m1
    
        # ---- build design matrix ----
        X = build_design_matrix(F_l.numpy(), F_r.numpy(), interaction_type) # (N, m1^4)
        # ---- projectors ----
        P = build_projector(X, m1_square**2, m2_square**2, proj_type=proj_type, do_qr=do_qr, seed=seed) # (m2^4, m1^4)
        # ---- project features ----
        X = X @ P.T  # (N, m1^4) x (m1^4, m2^4) -> (N, m2^4)

    # ---- targets ----
    Y = F.numpy()  # (N, m^2)

    # ---- optional normalization ----
    X, scaler = normalize_function(X, method=normalize.lower())

    # ---- fit ridge regression ----
    reg = Ridge(alpha=alpha, fit_intercept=fit_intercept)
    reg.fit(X, Y)
    Y_hat = reg.predict(X)

    # ---- metrics ----
    L_rep = np.mean((Y - Y_hat) ** 2) / np.mean(Y ** 2)  # normalize by variance of Y
    A_rep = avg_cosine_similarity(Y, Y_hat)

    if seed is not None :
        torch.set_rng_state(old_state_torch)
        np.random.set_state(old_state_np)
        #random.setstate(old_state_random)

    # free GPU memory
    if torch.cuda.is_available():  
        torch.cuda.empty_cache()
    return {
        #"reg": reg,
        #"scaler": scaler,
        #"Y_pred": Y_hat,
        #"m2_square": m2_square,
        "L_rep": float(L_rep),
        "A_rep": float(A_rep)
    }

########################################################################################
########################################################################################

def get_features_per_samples(X, y, all_F_left, all_F_right, all_F):
    """
    Args:
        X: (N, 2, q) one-hot pairs (u, v)
        y: (N,) index of u x v
        all_F_left: (q, m_1^2) feature for left positions
        all_F_right: (q, m_1^2) feature for right positions
        all_F: (q, m^2) feature for unembedding
    Returns:
        F_left: (N, m_1^2)
        F_right: (N, m_1^2)
        F: (N, m^2)
    """
    F_left = X[:, 0, :] @ all_F_left  # (N, q) x (q, m_1^2) = (N, m_1^2)
    F_right = X[:, 1, :] @ all_F_right  # (N, q) x (q, m_1^2) = (N, m_1^2)
    F = all_F[y, :] # (N, m^2)
    return F_left, F_right, F # (N, m_1^2), (N, m_1^2), (N, m^2)


# def get_features_per_samples(X, y, all_F_left, all_F_right, all_F):
#     """
#     Args:
#         X: (N, 2, q) one-hot pairs (u, v)
#         y: (N,) index of u x v
#         all_F_left: (q, m_1^2) feature for left positions
#         all_F_right: (q, m_1^2) feature for right positions
#         all_F: (q, m^2) feature for unembedding
#     Returns:
#         F_left: (N, m_1^2)
#         F_right: (N, m_1^2)
#         F: (N, m^2)
#     """
#     F_left = X[:, 0, :] @ all_F_left  # (N, q) x (q, m_1^2) = (N, m_1^2)
#     F_right = X[:, 1, :] @ all_F_right  # (N, q) x (q, m_1^2) = (N, m_1^2)
#     F = all_F[y, :] # (N, m^2)
#     return F_left, F_right, F # (N, m_1^2), (N, m_1^2), (N, m^2)

########################################################################################
########################################################################################

from tqdm import tqdm
    
def get_representation_metrics(
    all_steps, all_models_checkpoint, args,  
    get_features_per_tokens, features_per_tokens_kwargs, representation_probe_kwargs,
    X, X_one_hot, y,
    train_indices=None, test_indices=None,
    skip_period = 1,
    verbose=False
    ):
    """
    X : (N, 2, ?)
    X_one_hot : (N, 2, q)
    y : (N,)
    train_indices : (N_train,)
    test_indices : (N_test,)
    skip_period : int
        Only evaluate every skip_period steps.
    
    Returns:
        all_prob_metrics : dict
            keys: 'steps', 'train', 'test', 'total'
            each of 'train', 'test', 'total' is a dict with keys: "L_rep", "A_rep"
    """
    metrics = ["L_rep", "A_rep"]
    all_prob_metrics = { split : { k : [] for k in metrics} for  split in ['train', 'test', 'total']}
    all_prob_metrics['steps']=[]

    for i, step in tqdm(enumerate(all_steps), total=len(all_steps)):

        if i%skip_period!=0: continue
        all_prob_metrics['steps'].append(step)

        model_checkpoint = all_models_checkpoint[step]
        model = args['create_model'](args)
        model.load_state_dict(model_checkpoint['model_state_dict'])
        model.eval()

        all_F_left, all_F_right, all_F = get_features_per_tokens(model, X, **features_per_tokens_kwargs) # (q, m_1^2), (q, m_1^2), (q, m^2)
        F_left_total, F_right_total, F_total = get_features_per_samples(X_one_hot, y, all_F_left, all_F_right, all_F) # (N, m_1^2), (N, m_1^2), (N, m^2)
        probe_result = representation_probe(F_left_total, F_right_total, F_total, **representation_probe_kwargs)
        for k in metrics: all_prob_metrics['total'][k].append(probe_result[k])

        s_to_verbose = f"Step {step}: Total L_rep {probe_result['L_rep']:.4f}, A_rep {probe_result['A_rep']:.4f}"

        if train_indices is not None:
            F_left_train, F_right_train, F_train = F_left_total[train_indices], F_right_total[train_indices], F_total[train_indices] # (N_train, m_1^2), (N_train, m_1^2), (N_train, m^2)
            probe_result = representation_probe(F_left_train, F_right_train, F_train, **representation_probe_kwargs)
            for k in metrics: all_prob_metrics['train'][k].append(probe_result[k])
            s_to_verbose += f", Train L_rep {probe_result['L_rep']:.4f}, A_rep {probe_result['A_rep']:.4f}"

        if test_indices is not None:
            F_left_test, F_right_test, F_test = F_left_total[test_indices], F_right_total[test_indices], F_total[test_indices] # (N_test, m_1^2), (N_test, m_1^2), (N_test, m^2)
            probe_result = representation_probe(F_left_test, F_right_test, F_test, **representation_probe_kwargs)
            for k in metrics: all_prob_metrics['test'][k].append(probe_result[k])
            s_to_verbose += f", Test L_rep {probe_result['L_rep']:.4f}, A_rep {probe_result['A_rep']:.4f}"

        
        if verbose :
            print(s_to_verbose)

    return all_prob_metrics

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":

    N, m1, m = 200, 8, 6
    F_l = torch.randn(N, m1**2)
    F_r = torch.randn(N, m1**2)
    F   = torch.randn(N, m**2)

    representation_probe_kwargs = {
        "interaction_type": "kronecker", # "kronecker", "hadamard", "matrix"
        "m2_square":None, #m,
        "kappa": 1.0,
        "project_first": True,
        "proj_type": "random", # "random", "pca", "identity"
        "do_qr": True,
        "normalize": "StandardScaler", # "None", "StandardScaler", "Normalizer"
        "alpha": 1.0,
        "fit_intercept":True,
        "seed":None
    }

    
    representation_probe_kwargs["proj_type"] = "random"
    res = representation_probe(F_l, F_r, F, **representation_probe_kwargs)
    print("Random:", res['L_rep'], res['A_rep'])
    
    representation_probe_kwargs["proj_type"] = "pca"
    res  = representation_probe(F_l, F_r, F, **representation_probe_kwargs)
    print("PCA:", res['L_rep'], res['A_rep'])

    representation_probe_kwargs["m2_square"] = m
    representation_probe_kwargs["proj_type"] = "identity"
    res = representation_probe(F_l, F_r, F, **representation_probe_kwargs)
    print("Identity:", res['L_rep'], res['A_rep'])

