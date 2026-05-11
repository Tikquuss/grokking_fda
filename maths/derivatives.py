import torch
import numpy as np

############################################################################
################################# Jacobian #################################
############################################################################

"""
* For very small batch sizes (N<5), jacobian_no_loop is faster, followed by jacobian_loop.
* For larger batch sizes (N>100), jacobian_batched becomes faster, followed by jacobian_loop: 
    jacobian_no_loop  crashes for lack of memory.

So 
* if batch size is large (and d is large), use jacobian_batched
* if the batch size is very small, like 1 or 2 (and d is large), use jacobian_no_loop
* if d is small, use jacobian_loop
"""

def jacobian_batched(varphi:callable, X, create_graph=False):
    """
    varphi : R^q -----> R^d
    X : R^{N x q} 
    Compute the jacobian of the function varphi : R^q -----> R^d wrt to X in R^{N x q}
    D = [∂varphi(X_i) / ∂X_i] in R^{N x d x q}
    """
    # Thanks https://discuss.pytorch.org/t/computing-batch-jacobian-efficiently/80771/5
    def _varphi_sum(X):
        return varphi(X).sum(dim=0) # (*q,)
    D = torch.autograd.functional.jacobian(_varphi_sum, X, create_graph=create_graph, vectorize=True) # (d, N, *q)
    #D = D.permute(1, 0, 2) # (N, d, q*)
    D = D.transpose(1, 0) # (N, d, q*)
    return D

def jacobian_no_loop(varphi:callable, X):
    """
    varphi : R^q -----> R^d
    X : R^{N x q} 
    Compute the jacobian of the function varphi : R^q -----> R^d wrt to X in R^{N x q}
    D = [∂varphi(X_i) / ∂X_i] in R^{N x d x q}
    
    The following medho work only for small N (otherwise, cuda out of memory)
    
    It will be better if we can directly compute the essential part of the jacobian and not just the whole (d, N, N, q) matrix
    """
    ## Compute the batched Jacobian using torch.autograd.functional.jacobian
    jacobian = torch.autograd.functional.jacobian(varphi, X, vectorize=True)  # (N, d, N, *q)
    ## The result has shape (N, d, N, q) : jacobian_{ikjl} = [∂Φ_{ik} / ∂X_{jl}] for all i,j = 1...N, k=1...d, and l=1...q
    ## We want to extract the diagonal terms : D_{ikl} = [∂Φ_{ik} / ∂X_{il}] for all i = 1...N, k=1...d, and l=1...q
    D = jacobian.diagonal(dim1=0, dim2=2) # (d, *q, N)
    #D = D.permute(-1, 0, 1) # (N, d, q*)
    D = D.permute(-1, 0, *range(1, D.ndim - 2 + 1)) # (N, d, q*)
    return D

def jacobian_loop(varphi:callable, X):
    """
    varphi : R^q -----> R^d
    X : R^{N x q} 
    Compute the jacobian of the function varphi : R^q -----> R^d wrt to X in R^{N x q}
    D = [∂varphi(X_i) / ∂X_i] in R^{N x d x q}
    
    The following medho work only for small N (otherwise, cuda out of memory)
    
    It will be better if we can directly compute the essential part of the jacobian and not just the whole (d, N, N, q) matrix
    """
    X = X.clone().detach().requires_grad_(True)  # Ensure X requires gradients

    # Forward pass to get the output features
    Phi = varphi(X)  # (N, d)

    # Initialize a tensor to store the Jacobians
    N, d = Phi.shape
    q = X.shape[1:]
    D = torch.zeros(N, d, *q)
    #if d<=N:
    if True:
        # Compute the Jacobian row-by-row efficiently using backpropagation
        for i in range(d):
            grad_output = torch.zeros_like(Phi)
            grad_output[:, i] = 1  # Isolate the gradient for the i-th output dimension

            # Compute gradients of each output dimension with respect to inputs
            gradients = torch.autograd.grad(Phi, X, grad_outputs=grad_output, retain_graph=True, create_graph=True)[0]
            D[:, i] = gradients  # Store in the Jacobian tensor
    else :
        # TODO : this don't work
        # Compute the Jacobian row-by-row for each sample
        for i in range(N):
            ##########################################################################
            ##########################################################################

            # Compute the gradient of each output dimension with respect to the input
            grad_output = torch.zeros_like(Phi)
            grad_output[i] = torch.ones(d, device=X.device)  # Isolate the i-th sample’s outputs

            # Compute gradients of the outputs wrt the inputs
            gradients = torch.autograd.grad(Phi, X, grad_outputs=grad_output, retain_graph=True, create_graph=True)[0]  # (N, *q)
            # D[i] is (d, q), gradients[i] is just (q,)
            D[i] = gradients[i]  # Store only the i-th sample’s gradients

            ##########################################################################
            ##########################################################################

            # Compute the Jacobian for the i-th sample
            D[i] = torch.autograd.grad(
                outputs=Y[i], inputs=X[i],
                grad_outputs=torch.ones_like(Y[i]),  # Set all gradients to 1 for this sample
                create_graph=True, retain_graph=True
            )[0]  # Shape: [q]

            ##########################################################################
            ##########################################################################

    return D


############################################################################
################################# Hessian ##################################
############################################################################

def hessian_batched(varphi:callable, X, create_graph=False):
    """
    varphi : R^q -----> R^d
    X : R^{N x q} 
    Compute the hessian of the function varphi : R^q -----> R^d wrt to X in R^{N x q}
    H = [∂²varphi(X)_i / ∂X_j∂X_k] in R^{N x q x d x d}
    """
    def wrapped_jacobian(X):
        J = jacobian_batched(varphi, X, create_graph=True) # (N, d, q)
        if J.shape[1]==1 : J = J[:,0] # (N, q)
        return J# (N, d, q) or (N, q)
    H = jacobian_batched(wrapped_jacobian, X, create_graph=create_graph) # (d, q, N, d) or (N, q, q) 
    if H.shape[0]!=1 : # d!=1
        H = H.permute(2, 1, 0, 3).contiguous() # (N, q, d, d)
    return H

if __name__ == "__main__":
    
    import time

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f'using device: {device}')

    seed=45
    torch.manual_seed(seed)

    q, d, N = (2, 1), 3, 4
    #q, d, N = (28, 28), 2 * 28 * 28, 100
    
    ##### Model
    input_dim = np.prod(q)
    #model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(input_dim, d))
    #W = model[-1].weight.data # (d, *q)

    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(input_dim, d), torch.nn.Linear(d, d))
    W = model[-1].weight.data @ model[-2].weight.data # (d, d) x (d, *q)
    # #########################

    X = torch.randn(N, *q, requires_grad=True)  # (N, q)

    start_time = time.time()
    D = jacobian_batched(model, X) # (N, d, *q)
    print(f"jacobian_batched time: {time.time() - start_time:.4f} seconds")
    D = D.reshape(N, d, input_dim)
    print(all([torch.allclose(D[i], W, atol=1e-6) for i in range(N)]))

    start_time = time.time()
    D = jacobian_no_loop(model, X)
    print(f"jacobian_no_loop time: {time.time() - start_time:.4f} seconds")
    D = D.reshape(N, d, input_dim)
    print(all([torch.allclose(D[i], W, atol=1e-6) for i in range(N)]))

    start_time = time.time()
    D = jacobian_loop(model, X)
    print(f"jacobian_loop time: {time.time() - start_time:.4f} seconds")
    D = D.reshape(N, d, input_dim)
    print(all([torch.allclose(D[i], W, atol=1e-6) for i in range(N)]))


    # ################################################################################################
    # ################################################################################################
    # # Try to get it with register_full_backward_hook
    # def forward(X):
    #     hat_Y = model(X) # (N, d)
    #     loss = (hat_Y * hat_Y).sum(dim=1).sum() # (N,)
    #     return loss

    # with torch.no_grad():
    #     hat_Y = model(X) # (N, d)
    #     dLdY = 2*hat_Y # (N, d)
    #     dYdX = W # (d, q)
    #     dLdX = dLdY @ dYdX # (N, q)
    #     # print("dLdY")
    #     # print(dLdY)
    #     # print("dLdX")
    #     # print(dLdX)

    #     dLdX_ = torch.autograd.functional.jacobian(forward, X, create_graph=True) # (N, *q)
    #     dLdX_ = dLdX_.reshape(-1, input_dim) # (N, q)
    #     print(torch.allclose(dLdX, dLdX_, atol=1e-6))


    # def hook(module, grad_input, grad_output):
    #     print(grad_input[0].reshape(-1, input_dim)) # dLdX
    #     print(grad_output[0]) # dLdY
    #     print(torch.allclose(grad_input[0].reshape(-1, input_dim), dLdX, atol=1e-6))
    #     print(torch.allclose(grad_output[0], dLdY, atol=1e-6))
    
    # ## Register the full backward hook on the feature extractor layers
    # handle = model.register_full_backward_hook(hook)

    # #dLdX = torch.autograd.functional.jacobian(forward, X, create_graph=True) # (N, N, q)
    # forward(X).backward()

    # print(dLdX.shape)
    # print(X.grad)

    # ## Detach the hook
    # handle.remove()
