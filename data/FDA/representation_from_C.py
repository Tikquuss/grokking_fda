import torch
import numpy as np
from typing import List, Optional, Tuple

from tqdm import tqdm

# Set the working directory to the parent directory of your top-level package
import os, sys
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from optimizers.optim import get_optimizer
from hessian.utils import torch_vec, torch_unvec

############################################################################
############################################################################

# Function to initialize the tensor with non-trivial values
def initialize_non_zero(n, m, device, requires_grad=True, mean=0, std=1):
    """
    Use a normal distribution for initialization to break symmetry.
    requires_grad=True is essential for automatic differentiation.
    """
    return torch.normal(mean=mean, std=std, size=(n, m, m), device=device, requires_grad=requires_grad)
    # Create tensor, scale and shift, then set requires_grad_ to True so it's a leaf
    R = torch.randn((n, m, m), device=device)
    R = R * std + mean
    if requires_grad: R.requires_grad_()
    return R

############################################################################
############################################################################

def get_loss_representation(R, C, lambda_coords=None, I_m=None, mu_unital=1.0):
    """
    Computes the loss function for the matrix representation problem.
    R_i R_j = sum_k C_ijk R_k for all i,j in [n]. That is (R_i R_j)_{lr} = sum_s R_{ils} R_{jsr} = sum_k C_ijk R_{klr}
    If the algebra is unital, we also impose the constraint that sum_i lambda_i R_i = I, where I is the identity matrix.
    """

    n = C.shape[0]

    # Calculate the primary loss : || R_i R_j - sum_k(C_ijk * R_k) ||^2_F

    # loss = 0
    # for i in range(n):
    #     for j in range(n):
    #         Rij = torch.matmul(R[i], R[j])
    #         sum_C = sum(C[i, j, k] * R[k] for k in range(n))
    #         loss += torch.norm(Rij - sum_C, p='fro')**2

    Rij = torch.einsum('ils,jsr->ijlr', R, R)
    sum_C = torch.einsum('ijk,klr->ijlr', C, R)
    loss = torch.norm(Rij - sum_C, p='fro')**2
    loss /= n**4  # normalize by n^4 to have a loss independent of n

    # Add unital constraint penalty if applicable ---
    if lambda_coords is not None:
        m = R.shape[1]
        # Calculate the representation of the identity element: sum_i(lambda_i * R_i) 
        unital_sum = torch.einsum('i,ijk->jk', lambda_coords, R)
        loss_unital =  torch.norm(unital_sum - I_m, p='fro')**2
        loss_unital /= (n * m**2)  # normalize by n*m^2 to have a loss independent of n and m

        loss += mu_unital * loss_unital
        
    return loss



############################################################################
# Gradient Descent Solver for Matrix Representation of Algebras
############################################################################

def solve_representation_GD(
    C: torch.Tensor,
    m: int,
    lambda_coords: Optional[torch.Tensor] = None,
    mu_unital: float = 1.0,
    optimizer_str = "adamw,lr=0.001,weight_decay=1e-4",
    n_steps: int = 5000,
    plot_period = 500,
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Tuple[List[torch.Tensor], List[float]]:
    """
    Finds a non-trivial real matrix representation for a finite-dimensional algebra.

    This function solves the system of quadratic matrix equations defining an algebra
    representation by reframing it as a numerical optimization problem. It minimizes
    a loss function corresponding to the equation residuals using the Adam optimizer.
    A normalization step is included to prevent the trivial zero solution.

    Args:
        C (np.ndarray): The structure tensor of the algebra, of shape (n, n, n).
                        The entries are lifted from Z/pZ to floats.
        m (int): The dimension of the square matrices in the representation.
        lambda_coords (Optional[np.ndarray]): A vector of shape (n,) defining the
                                               multiplicative identity 1_A if the
                                               algebra is unital. If None, the
                                               algebra is assumed non-unital.
        mu_unital (float): A weighting factor for the unital constraint penalty in the loss. A higher
                    value enforces the identity property more strictly.
        optimizer_str (str): A string specifying the optimizer and its parameters.
                        See `optimizers/optim.py` for supported optimizers.

            sgd, momentum, nesterov, asgd, rmsprop, rmsprop_mom, rprop, adadelta, adagrad, 
            adam, adamw, amsgrad, adamax, custom_adam, adam_inverse_sqrt, adam_cosine, 
            lbfgs (use default max_iter=20, history_size=100, line_search_fn=None)

            eg: 
                * sgd,lr=0.01,momentum=0.0,weight_decay=0.0
                * adamw,lr=0.001,weight_decay=0.01,beta1=0.9,beta2=0.99,amsgrad=False
                * lbfgs,lr=0.001,max_iter=20,max_eval=None,history_size=10,line_search_fn=strong_wolfe

        n_steps (int): The number of optimization iterations to perform.
        plot_period (int): The interval (in steps) at which to print the loss.
        device (torch.device): The device to run the optimization on (CPU or GPU).
        seed (Optional[int]): Random seed for reproducibility.
        verbose (bool): If True, prints the loss every 500 steps.

    Returns:
        Tuple[List[np.ndarray], float]:
            - A tensor of shape (n, m, m) representing the solution matrices R_i.
            - A list of loss values recorded at each optimization step.
    """
    # Setup and Initialization ---
    assert C.ndim == 3 and C.shape[0] == C.shape[1] == C.shape[2], "C must be a cubic tensor."

    if seed is not None : 
        old_state_torch = torch.random.get_rng_state()
        old_state_np = np.random.get_state(legacy=True)
        #old_state_random = random.getstate()

        torch.manual_seed(seed)
        np.random.seed(seed)
        #random.seed(seed)

    n = C.shape[0]

    C_tensor = C.float().to(device) 
    lambda_tensor = None
    I_m = None 
    if lambda_coords is not None:
        lambda_tensor = lambda_coords.float().to(device)
        I_m = torch.eye(m, device=device)
        
    # Initialize the matrices R_k with random values.
    R = initialize_non_zero(n, m, device=device, requires_grad=True, mean=0, std=1)

    # Optimizer
    optimizer = get_optimizer([R], optimizer_str)
    closure=None
    
    if optimizer_str == "lbfgs":
        def closure():
            optimizer.zero_grad()
            loss = get_loss_representation(R, C, lambda_tensor, I_m, mu_unital=mu_unital)
            loss.backward()
            return loss

    # Optimization Loop 
    if verbose:
        print(f"Optimizing on {device} for {n_steps} steps using {optimizer_str}...")

    losses = []
    for step in range(n_steps):
        optimizer.zero_grad()  
        loss = get_loss_representation(R, C_tensor, lambda_tensor, I_m, mu_unital=mu_unital)
        loss.backward()       
        optimizer.step(closure) 
        
        # Non-Trivial Solution Constraint (Normalization) 
        # This step is performed outside the gradient computation graph.
        with torch.no_grad():
            # Calculate the combined Frobenius norm of all matrices
            total_norm = torch.norm(R, p='fro', dim=(1,2), keepdim=True) # (n, 1, 1)
            total_norm = total_norm + 1e-8  # avoid division by zero
            R.copy_(R / total_norm)

        losses.append(loss.item())
        if verbose and (step % plot_period == 0 or step == n_steps - 1):
            print(f"Step {step:5d} / {n_steps}, Loss: {loss.item():.6f}")

    if verbose:
        # Check that the solution is non-trivial
        total_solution_norm = torch.norm(R, p='fro', dim=(1,2)).detach().cpu()
        s = total_solution_norm.sum().item()
        print(f"Total norm of solution: {s:.6f}")
        print("Norms of individual R_i:", total_solution_norm.numpy())
        #assert s > 1e-6, "Solution is trivial!"

    if seed is not None :
        torch.set_rng_state(old_state_torch)
        np.random.set_state(old_state_np)
        #random.setstate(old_state_random)

    return R.detach().cpu(), losses


############################################################################
############################################################################

def construct_linear_system(
        R: torch.Tensor, 
        C: torch.Tensor,
        i: int, 
        I_m, I_m2,
        lambda_coords: Optional[torch.Tensor] = None,
        mu_unital: float=1.0
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Construct the linear system A^{(i)} vec(R_i) = b^{(i)} for a fixed index i ∈ [n].

    Parameters
    ----------
    R : torch.Tensor
        Shape (n, m, m). The list of matrices (R_1, …, R_n).
    i : int
        Index of the algebra element in [0, n-1] for which the system is built.
    lambda_coords : Optional[torch.Tensor], default=None
        Shape (n,). Coordinates of the unit 1 = sum_k λ_k a^{(k)} in the chosen basis.
        If provided, the unit constraint row is appended.

    Returns
    -------
    A_i : torch.Tensor
        System matrix. Shape (n m^2, m^2) if lambda_coords is None, otherwise ((n+1) m^2, m^2).
    b_i : torch.Tensor
        Right-hand side vector. Shape (n m^2,) if lambda_coords is None, otherwise ((n+1) m^2,).

    Mathematical Formulation
    ------------------------
    Given structure tensor C ∈ R^{n×n×n}, for fixed i:

        R_i R_j = ∑_k C[i,j,k] R_k   ∀ j∈[n]

    Rearranging:

        R_i (R_j - C[i,j,i] I_m) = ∑_{k ≠ i} C[i,j,k] R_k

    Vectorizing:

        ( (R_j - C[i,j,i] I_m)^T ⊗ I_m ) vec(R_i)
            = ∑_{k ≠ i} C[i,j,k] vec(R_k)

    Define for each j:

        A^{(i,j)} = (R_j^T ⊗ I_m) - C[i,j,i] I_{m^2} ∈ R^{m^2×m^2}
        b^{(i,j)} = ∑_{k ≠ i} C[i,j,k] vec(R_k) ∈ R^{m^2}

    Stacking over j = 0,…,n-1 gives:

        A^{(i)} vec(R_i) = b^{(i)} ,

    with
        A^{(i)} ∈ R^{(n m^2)×(m^2)} ,   b^{(i)} ∈ R^{n m^2}.

    Unit Constraint
    ---------------
    If λ = (λ_1,…,λ_n) is provided and λ_i non zero, the unit condition

        ∑_k λ_k R_k = I_m

    gives an explicit expression for vec(R_i):

        λ_i vec(R_i) =  vec( I_m - ∑_{k≠i} λ_k R_k ).

    We append this as an additional equation:

        [ A^{(i)} ; λ_i I_{m^2} ] vec(R_i) = [ b^{(i)} ; λ^{(i)} ],

    where λ^{(i)} = vec(I_m - ∑_{k≠i} λ_k R_k)

    Notes
    -----
    - Computation of b^{(i)} is vectorized via matrix multiplication.
    - A^{(i)} is built block by block since torch.kron has no batch mode.

    """
    # ---- Checks
    #assert R.dim() == 3, f"R must be (n,m,m), got {tuple(R.shape)}"
    n, m, _ = R.shape
    assert 0 <= i < n, f"i must be in [0, {n-1}], got {i}"
    #assert C.shape == (n, n, n)

    # Vectorize all R_k
    vecR = torch.stack([torch_vec(R[k]) for k in range(n)], dim=0)  # (n, m^2)

    # ---- Compute b^{(i)}: (n, m^2)
    C_ij = C[i].clone()     # (n, n)
    C_ij[:, i] = 0.0        # zero out k=i
    b_blocks = C_ij @ vecR  # (n, m^2)

    # ---- Build A^{(i)} block by block
    A_blocks = []
    for j in range(n):
        #Rt = R[j].T
        Rt = R[j].transpose(-1, -2).contiguous()  # << ensure contiguous
        Aj = torch.kron(Rt, I_m)
        if C[i, j, i] != 0:
            Aj = Aj - C[i, j, i] * I_m2
        A_blocks.append(Aj)
    A = torch.vstack(A_blocks)              # (n m^2, m^2)
    b = b_blocks.reshape(n * m * m)         # (n m^2,)

    # ---- Append unit constraint if provided
    if lambda_coords is not None and torch.abs(lambda_coords[i]) != 0:

        lam_i = lambda_coords[i]
        A = torch.vstack([A, mu_unital * lam_i * I_m2]) # ((n+1)m^2, m^2)

        lamR = (lambda_coords.view(n, 1, 1) * R).sum(0) - lam_i * R[i]
        lam_vec = torch_vec(I_m - lamR)
        b = torch.cat([b, mu_unital * lam_vec], dim=0) # ((n+1)m^2,)

    return A, b


def construct_linear_system_2(R, C, i, I_m, I_m2, lambda_coords=None, mu_unital=1.0):
    """
    Params :
        R : torch.Tensor (n, m, m)
        C : torch.Tensor (n, n, n)
        lambda_coords : torch.Tensor(n)
        i : int

    Return:
        A^{(i)}: ((n+1)m^2, m^2) if lambda_coords is not None else (nm^2, m^2)
        b^{(i)}: ((n+1)m^2,) if lambda_coords is not None else (nm^2,)

    For a given $i \in [n]$, we have
        $$
        R_i R_j = sum_k C_{ijk} R_k = C_{iji} R_i + sum_{k \ne i} C_{ijk} R_k \forall j\in [n]
        <====>  R_i (R_j - C_iji I_m )   = sum_{k\ne i} C_ijk R_k  \forall j\in [n]
        <====>  vec( R_i (R_j - C_iji I_m ) ) = sum_{k\ne i} C_ijk vec(R_k)  \forall j\in [n]
        <====> ( (R_j - C_iji I_m)^\top \otimes I_m ) vec(R_j) = sum_{k\ne i} C_ijk vec(R_k)  \forall j\in [n]
        <====> A^{(i,j)} vec(R_j) = b^{(i,j)} \forall j\in [n]
        $$
    with
        $A^{(i,j)} = (R_j - C_iji I_m)^\top \otimes I_m = ( R_j^\top \otimes I_m - C_iji I_{m^2} ) \in \mathbb{R}^{ m^2 \times m^2 }$
        $b^{(i,j)} = sum_{k\ne i} C_ijk vec(R_k)$
        
    Stacking for all $j\in [n]$ gives 
        $$A^{(i)} vec(R_j) = b^{(i)}$$ (1)
    with
        $A^{(i)} =  [ A^{(i, 1)}, A^{(i, 2)}, \ldots, A^{(i, n)} ] \in \mathbb{R}^{ nm^2 \times m^2 }$
        $b^{(i)} =  [ b^{(i, 1)}, b^{(i, 2)}, \ldots, b^{(i, n)} ] \in \mathbb{R}^{ nm^2 }$

    Note that 
        $A^{(i)} =  [ (R_j - C_iji I_m)^\top ]_{j \in [n]} \otimes I_m$
 

    When the unit is present, 
        $$\sum_k \lambda_k R_k = I$$ 
    gives 
        $$vec(R_i) = \lambda^{(i)} := 1/\lambda_i vec(I_m - \sum_{k \ne i} \lambda_k R_k)$$. 
    Adding this to 
      $$A^{(i)} vec(R_j) = b^{(i)}$$  
    gives a new system
        $$A^{(i)} vec(R_i) = b^{(i)}$$ (2)
    with
        $A^{(i)} =  [ A^{(i, 1)}, A^{(i, 2)}, \ldots, A^{(i, n)}, I_{m^2} ] \in \mathbb{R}^{ (n+1)m^2 \times m^2 }$
        $b^{(i)} =  [ b^{(i, 1)}, b^{(i, 2)}, \ldots, b^{(i, n)}, \lambda^{(i)} ] \in \mathbb{R}^{ (n+1)m^2 }$

    We can solve direclty that system for each i \in [n], and repeat until convergence
    
    When the unit is present, at each step, we can fixe a random i0, 
    solve the system (1) for other i, 
    and set $R_{i_0} = 1/\lambda_{i_0} I_m - \sum_{k \ne i_0} \lambda_k R_k$.
    """

    n, m, _ = R.shape
    m_squared = m * m

    A_list = []
    b_list = []

    # The system is built by stacking equations from each j in [n]
    for j in range(n):
        # Equation: R_i R_j - C_iji R_i = sum_{k!=i} C_ijk R_k
        # Vectorized: (R_j.T otimes I_m - C_iji * I_m) vec(R_i) = sum_{k!=i} C_ijk vec(R_k)

        # Construct the left-hand side matrix for this j
        # This corresponds to A_j in the explanation
        #Rt = R[j].T
        Rt = R[j].transpose(-1, -2).contiguous()  # << ensure contiguous
        A_j = torch.kron(Rt, I_m) - C[i, j, i] * I_m2 # (m^2, m^2)
        A_list.append(A_j) 

        # Construct the right-hand side vector for this j
        b_j = torch.zeros(m, m) # (m, m)
        for k in range(n):
            if i == k: continue
            b_j += C[i, j, k] * R[k]
        b_j = torch_vec(b_j)
        b_list.append(b_j)
    
    A = torch.vstack(A_list) # (nm^2, m^2)
    b = torch.cat(b_list) # (nm^2,)

    # Add Unital Constraint to the System 
    if lambda_coords is not None and abs(lambda_coords[i]) > 1e-9:
        # Equation: lambda_i * R_i = I - sum_{k!=i} lambda_k * R_k
        # This is a heavily weighted linear constraint added to the system.
                
        # A_unit is a scaled identity matrix
        A_unit = np.sqrt(mu_unital) * lambda_coords[i] * I_m2

        # Calculate b_unit
        b_unit_rhs = torch.zeros(m, m)
        for k in range(n):
            if i == k: continue
            b_unit_rhs += lambda_coords[k] * R[k]
        b_unit = np.sqrt(mu_unital) * torch_vec(I_m - b_unit_rhs)

        # Append the unital constraint to the main system
        A = torch.vstack([A, A_unit]) # ((n+1)m^2, m^2)
        b = torch.cat([b, b_unit]) # ((n+1)m^2,)

    return A, b

# if __name__ == "__main__":
#     torch.manual_seed(0)

#     n, m = 3, 2
#     n, m = 10, 5
#     R = torch.randn(n, m, m)
#     C = torch.randn(n, n, n)  # random structure constants
#     lam = torch.randn(n)

#     I_m = torch.eye(m)
#     I_m2 = torch.eye(m*m)

    
#     for i in range(n):
#         print(f"\n--- Constructing system for i={i} ---")
#         A, b = construct_linear_system(R, C, i, I_m, I_m2, lambda_coords=lam)


#         print("A_i shape:", A.shape)
#         print("b_i shape:", b.shape)

#         # Check consistency: A^{(i,j)} vec(R_i) ≈ b^{(i,j)} for each j
#         vecRi = torch_vec(R[i])
#         lhs = (A[:-m*m] @ vecRi).reshape(n, m*m)
#         rhs = b[:-m*m].reshape(n, m*m)
#         print("Max residual per j:", (lhs - rhs).abs().max(dim=1).values)

#         A2, b2 = construct_linear_system_2(R, C, i, I_m, I_m2, lambda_coords=lam)
#         assert torch.allclose(A, A2, rtol=1e-4, atol=1e-4), f"{A} \n {A2}"
#         assert torch.allclose(b, b2, rtol=1e-4, atol=1e-4), f"{b[:10]} \n {b2[:10]}"

#         # Check consistency: A^{(i,j)} vec(R_i) ≈ b^{(i,j)} for each j
#         vecRi = torch_vec(R[i])
#         lhs = (A2[:-m*m] @ vecRi).reshape(n, m*m)
#         rhs = b2[:-m*m].reshape(n, m*m)
#         print("Max residual per j:", (lhs - rhs).abs().max(dim=1).values)

############################################################################
# ALS Solver for Matrix Representation of Algebras
############################################################################
    
def solve_representation_ALS(
    C: np.ndarray,
    m: int,
    lambda_coords: Optional[torch.Tensor] = None,
    mu_unital: float = 1.0,
    optimizer_str = "np.linalg.lstsq",
    n_steps: int = 100,
    plot_period = 10,
    device = "cpu",
    seed: Optional[int] = None,
    verbose: bool = True
) -> Tuple[List[torch.Tensor], List[float]]:
    """
    Finds a non-trivial matrix representation for an algebra using Alternating Least Squares (ALS).

    This function treats the problem as a series of linear least-squares subproblems.
    It iteratively solves for each matrix R_i while keeping the others fixed. This
    method is conceptually elegant but can be computationally expensive, with a
    complexity that scales poorly with `m` (approx. O(n^2 * m^6) per cycle).

    Args:
        C (np.ndarray): The structure tensor of the algebra, shape (n, n, n).
        m (int): The dimension of the square matrices in the representation.
        lambda_coords (Optional[torch.Tensor]): The vector defining the multiplicative
                                             identity if the algebra is unital.
        mu_unital (float): A weighting factor for the unital constraint. A higher value
                    enforces the identity property more strictly.
        n_cycles (int): The number of full cycles, where each cycle updates all n matrices.
        plot_period (int): The interval (in cycles) at which to print the total error.
        device (str or torch.device): The device to run the optimization on (CPU or GPU).
        seed (Optional[int]): Random seed for reproducibility.
        verbose (bool): If True, prints the total error after each cycle.

    Returns:
        Tuple[List[np.ndarray], float]:
            - A list of n numpy arrays, each of shape (m, m), representing the solution.
            - The final error (loss) of the found representation.
    """
    assert C.ndim == 3 and C.shape[0] == C.shape[1] == C.shape[2], "C must be a cubic tensor."

    if seed is not None : 
        old_state_torch = torch.random.get_rng_state()
        old_state_np = np.random.get_state(legacy=True)
        #old_state_random = random.getstate()

        torch.manual_seed(seed)
        np.random.seed(seed)
        #random.seed(seed)

    n = C.shape[0]

    device='cpu'

    # Initialization ---
    # Initialize R with random matrices. Good initialization can be important.
    R = initialize_non_zero(n, m, device=device, requires_grad=False, mean=0, std=1)

    # Pre-calculate the identity matrices
    I_m  = torch.eye(m, device=device, dtype=R.dtype)
    I_m2 = torch.eye(m*m, device=device, dtype=R.dtype) 

    if verbose:
        print(f"Starting ALS optimization for {n_steps} cycles...")

    losses = []

    # Main ALS Cycles 
    for step in range(n_steps):
        # Inner loop: Update each R_i one by one ---
        for i in range(n):
            # Construct the linear system A_i * vec(R_i) = b_i 
            A, b = construct_linear_system(R, C, i, I_m, I_m2, None if mu_unital==0 else lambda_coords, mu_unital)
            # Solve the least-squares system for vec(R_i)
            vec_R_i, _, _, _ = torch.linalg.lstsq(A, b, rcond=None)

            # Update R_i with the solution
            R[i] = torch_unvec(vec_R_i, m, m)

        # Non-Trivial Solution Constraint (Normalization) 
        # After updating all R_i in a cycle, re-normalize the entire set
        # to prevent convergence to the trivial zero solution.
        total_norm = torch.norm(R, p='fro', dim=(1,2), keepdim=True) # (n, 1, 1)
        total_norm = total_norm + 1e-8  # avoid division by zero
        R /= total_norm

        # Calculate total error (loss) to see if we are converging
        error = get_loss_representation(R, C, lambda_coords, I_m, mu_unital=mu_unital)
        losses.append(error.item())

        #  Monitor Progress ---
        if verbose and (step % plot_period == 0 or step == n_steps - 1):
            print(f"Cycle {step+1:3d}/{n_steps},  Error: {error.item():.8f}")

    if verbose:
        # Check that the solution is non-trivial
        total_solution_norm = torch.norm(R, p='fro', dim=(1,2)).detach().cpu()
        s = total_solution_norm.sum().item()
        print(f"Total norm of solution: {s:.6f}")
        print("Norms of individual R_i:", total_solution_norm.numpy())
        #assert s > 1e-6, "Solution is trivial!"

    if seed is not None :
        torch.set_rng_state(old_state_torch)
        np.random.set_state(old_state_np)
        #random.setstate(old_state_random)
        
    return R, losses

############################################################################
############################################################################

# Function to optimize R across a range of m and plot final losses
def solve_representation_over_m(
    C: np.ndarray,
    m_values: List[int],
    lambda_coords: Optional[torch.Tensor] = None,
    mu_unital: float = 1.0,
    method: str = "GD",  # "GD" or "ALS"
    optimizer_str = "adamw,lr=0.001,weight_decay=1e-4",
    n_steps: int = 100,
    plot_period = 10,
    device = "cpu",
    seed: Optional[int] = None,
    verbose: bool = True
) -> Tuple[List[torch.Tensor], List[List[float]], List[float]]:
    
    assert method in ["GD", "ALS"], "Method must be 'GD' or 'ALS'."
    
    all_R = []
    all_losses = []
    final_losses = []

    for m in m_values:
        if verbose:
            print(f"\n--- Solving for m = {m}/{len(m_values)} using {method} ---")
        if method == "GD":
            R, losses = solve_representation_GD(
                C, m, lambda_coords, mu_unital=mu_unital,
                optimizer_str=optimizer_str,
                n_steps=n_steps, plot_period=plot_period,
                device=device,
                seed=seed,
                verbose=verbose
            )

        else:  # ALS
            R, losses = solve_representation_ALS(
                C, m, lambda_coords, mu_unital=mu_unital,
                optimizer_str=optimizer_str,
                n_steps=n_steps, plot_period=plot_period,
                device=device,
                seed=seed,
                verbose=verbose
            )

        all_R.append(R)
        all_losses.append(losses)
        #final_losses.append(losses[-1])  # Take the final loss for this m
        final_losses.append(min(losses) )  # Take the best loss for this m

    return all_R, all_losses, final_losses

#############################################################################
#############################################################################


if __name__ == '__main__':
    
    n = 2
    m = 10  # Dimension of the matrix representation
    p = None  # No modular arithmetic for this example

    from data.FDA.utils import residual_dual_number_structure_tensor, is_unital_algebra
    C = residual_dual_number_structure_tensor()  # Structure tensor for dual numbers
    is_consistent, lambda_coords = is_unital_algebra(C, True, p, check_brute_force=False)
    print(lambda_coords)
    

    # A representation of this algebra is given by R_i = I_m and R_2 = N, where N^2 = 0
    # For example, N = u v^T for any vectors u, v in R^m such that u^T v = 0
    u, v = torch.randn(m, 1), torch.randn(m, 1)
    v = v - (u.T @ v) / (u.T @ u) * u  # make v orthogonal to u
    R = torch.stack([torch.eye(m), u @ v.T], dim=0)
    losses = [get_loss_representation(R, C, lambda_coords, torch.eye(m), mu_unital=1.0)]
    
    ## Gradient descent typically requires many more steps than ALS cycles, but each step is much cheaper.
    R, losses = solve_representation_GD(
        C, m, lambda_coords, mu_unital=1.0,
        optimizer_str="adamw,lr=1e-2,weight_decay=1e-4",
        n_steps=2*10**4, plot_period=500,
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        verbose = True
    )

    # ## ALS may require fewer cycles than GD steps, but each cycle is much slower.
    # R, losses = solve_representation_ALS(
    #     C, m, lambda_coords, 
    #     mu_unital=1.0,  # Unital constraint is often weighted more heavily in ALS
    #     n_steps=1*10**4, plot_period=100, 
    #     verbose = True
    # )

   
    final_loss = losses[-1]
    print(f"\nFinal Loss: {final_loss:.8f}")
    
    # --- Verification ---
    R0, R1 = R[0], R[1]
    print(R0)
    print(R1)

    print("\nVerifying properties:")
    # R0 should be close to the identity matrix
    print(f"||R0 - I||_F = {torch.norm(R0 - torch.eye(m)):.6f}")
    # R1*R1 should be close to the zero matrix
    print(f"||R1 @ R1||_F = {torch.norm(R1 @ R1):.6f}")
    # R0*R1 should be close to R1
    print(f"||R0 @ R1 - R1||_F = {torch.norm(R0 @ R1 - R1):.6f}")


