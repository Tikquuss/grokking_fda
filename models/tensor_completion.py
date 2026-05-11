import torch
import torch.nn as nn
import torch.nn.functional as F

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.tensor_completion import data_matrix_completion
from hessian.utils import from_DF_to_DFpqmn, from_DFpqmn_to_DF, get_DFpqmn, torch_commutation_matrix, torch_vec, equals

########################################################################################
# Matrix
########################################################################################

class MatrixFactorization(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, XE):
        """
        x : (batch_size, 2, 2) or (batch_size, 2, 2, d)
        """
        E = XE[:,1] # (batch_size, 2) or (batch_size, 2, d)
        if E.dim()==2 :
            E1, E2 = E[:,0], E[:,1] # (batch_size,), (batch_size,)
            return self.get_matrix()[E1, E2] # (batch_size,)
        elif E.dim()==3:
            E1, E2 = E[:,0], E[:,1] # (batch_size, d), (batch_size, d)
            return torch.diagonal(E1 @ self.get_matrix() @ E2.T) # (batch_size,) : x1[i]^T M x2[i] forall i

class MatrixFactorization_UUT_VVT(MatrixFactorization):
    """
    https://github.com/vfleaking/grokking-dichotomy/blob/main/train_mc.py
    """
    def __init__(self, alpha, d:int, r:int=None):
        """
        alpha : init scale
        d : dimension
        r : rank
        """
        super().__init__()
        r = d if r is None else r
        self.U = nn.Parameter(alpha * torch.eye(d, r))
        self.V = nn.Parameter(alpha * torch.eye(d, r))

    def get_matrix(self) :
        return self.U @ self.U.T - self.V @ self.V.T

    def __repr__(self):
        return f"{self.__class__.__name__}(U=Parameter({self.U.shape}), V=Parameter({self.V.shape}))"


class MatrixFactorization_UUT(MatrixFactorization):
    def __init__(self, alpha, d:int, r:int=None):
        """
        alpha : init scale
        d : dimension
        r : rank
        """
        super().__init__()
        r = d if r is None else r
        self.U = nn.Parameter(alpha * torch.eye(d, r))

    def get_matrix(self) :
        return self.U @ self.U.T

    def __repr__(self):
        return f"{self.__class__.__name__}(U=Parameter({self.U.shape}))"

class MatrixFactorization_UVT(MatrixFactorization):
    def __init__(self, alpha, d:int, r:int=None):
        """
        alpha : init scale
        d : dimension
        r : rank
        """
        super().__init__()
        r = d if r is None else r
        self.U = nn.Parameter(alpha * torch.eye(d, r))
        self.V = nn.Parameter(alpha * torch.eye(d, r))

    def get_matrix(self) :
        return self.U @ self.V.T

    def __repr__(self):
        return f"{self.__class__.__name__}(U=Parameter({self.U.shape}), V=Parameter({self.V.shape}))"


class MatrixFactorization_MLP(MatrixFactorization):
    def __init__(self, alpha, widths):
        """
        alpha : init scale
        """
        super().__init__()
        self.W = nn.ParameterList([nn.Parameter(alpha * torch.randn(widths[i], widths[i+1])) for i in range(len(widths)-1)])
        
    def get_matrix(self) :
        W = self.W[0]
        for W_i in self.W[1:]:
            W = W @ W_i  # Batch matrix multiplication
        return W

    def __repr__(self):
        s = ",".join([f"W^{i}=Parameter({self.W[i].shape})" for i in range(len(self.W))])
        return f"{self.__class__.__name__}({s})"


def get_compute_dU_and_dV(A, X, E, just_U=True):
    """
    A : (d, d)
    X : (N, 2, d)
    E : (N, 2, d)
    """
    N = E.shape[0]

    # def get_loss_U(U):
    #     M = U @ U.T # (d, d)
    #     #Delta = delta = torch.cat([E[i,0].unsqueeze(1).T @ M @ E[i,1] - X[i,0].unsqueeze(1).T @ A @ X[i,1]  for i in range(N)]) # (N,)
    #     Delta = torch.diagonal(E[:,0] @ M @ E[:,1].T - X[:,0] @ A @ X[:,1].T) # (N,)
    #     #return (1/(2*N)) * torch.norm(Delta, p=2) ** 2
    #     return (1/(2*N)) * torch.dot(Delta, Delta)

    # def get_loss_UV(U):
    #     M = U @ U.T - V @ V.T # (d, d)
    #     #Delta = delta = torch.cat([E[i,0].unsqueeze(1).T @ M @ E[i,1] - X[i,0].unsqueeze(1).T @ A @ X[i,1]  for i in range(N)]) # (N,)
    #     Delta = torch.diagonal(E[:,0] @ M @ E[:,1].T - X[:,0] @ A @ X[:,1].T) # (N,)
    #     #return (1/(2*N)) * torch.norm(Delta, p=2) ** 2
    #     return (1/(2*N)) * torch.dot(Delta, Delta)
    
    def compute_dU(U, get_Q_and_Delta=False):
        M = U @ U.T # (d, d)
        #Delta = delta = torch.cat([E[i,0].unsqueeze(1).T @ M @ E[i,1] - X[i,0].unsqueeze(1).T @ A @ X[i,1]  for i in range(N)]) # (N,)
        Delta = torch.diagonal(E[:,0] @ M @ E[:,1].T - X[:,0] @ A @ X[:,1].T) # (N,)

        # #L = (1/(2*N)) * torch.norm(Delta, p=2) ** 2
        # L = (1/(2*N)) * torch.dot(Delta, Delta)
        # L.backward(retain_graph=True)
        # dU = U.grad.detach()

        Q = E[:,0].T @ torch.diag(Delta) @ E[:,1] # (d, d)
        dU = (1/N) * (Q + Q.T) @ U # (d, r)
        if get_Q_and_Delta :
            return dU, Q, Delta
        else :
            return dU

    def compute_dU_and_dV(U, V, get_Q_and_Delta=False):
        M = U @ U.T - V @ V.T # (d, d)
        #Delta = delta = torch.cat([E[i,0].unsqueeze(1).T @ M @ E[i,1] - X[i,0].unsqueeze(1).T @ A @ X[i,1]  for i in range(N)]) # (N,)
        Delta = torch.diagonal(E[:,0] @ M @ E[:,1].T - X[:,0] @ A @ X[:,1].T) # (N,)

        # #L = (1/(2*N)) * torch.norm(Delta, p=2) ** 2
        # L = (1/(2*N)) * torch.dot(Delta, Delta)
        # L.backward(retain_graph=True)
        # dU = U.grad.detach()
        # dV = V.grad.detach()

        Q = E[:,0].T @ torch.diag(Delta) @ E[:,1] # (d, d)
        dU = (1/N) * (Q + Q.T) @ U # (d, r)
        dV =  -(1/N) * (Q + Q.T) @ V # (d, r)
        if get_Q_and_Delta :
            return dU, dV, Q, Delta
        return dU, dV

    return compute_dU if just_U else compute_dU_and_dV


def get_gradient_and_hessian(A, X, E, U, V=None, ignore_R_term=False, check_if_correct=False):
    """
    A : (d, d)
    X : (N, 2, d)
    E : (N, 2, d)
    U : (d, r)
    V : (d, r)
    """
    N = X.shape[0]
    d, r = U.shape
    IN = torch.eye(N) # (N, N)
    diag_vec_IN = torch.diag(torch_vec(IN)) # (N^2, N^2)
    Ir = torch.eye(r) # (r, r)
    Kdr = torch_commutation_matrix(d, r, min_size_csr=1e10) + 0.0 # (dr, dr)

    if V is None :
        ## Get the gradient dU
        func = get_compute_dU_and_dV(A, X, E, just_U=True)
        dU, Q, _ = func(U, get_Q_and_Delta=True) # (d, r), (d, d)
        Gradient = torch_vec(dU) # (dr,)

        ## Hessian
        if ignore_R_term :
            Hessian = (1/N) * torch.kron(Ir, Q + Q.T) # (dr, dr)
        else :
            R = torch.kron(E[:,1] @ U, E[:,0]) + torch.kron(E[:,1], E[:,0] @ U) @ Kdr # (N, dr)
            Hessian = (1/N) * ( torch.kron(Ir, Q + Q.T) + R.T @ diag_vec_IN @ R ) # (dr, dr)
        
        if check_if_correct and (not ignore_R_term) :
            #DFUU = from_DF_to_DFpqmn(DF=Hess_U, m=d, n=r, p=d, q=r) # (d, r, d, r)

            if U.grad is not None : U.grad.zero_()
            DFUU_true = torch.autograd.functional.jacobian(func, U) # (d, r, d, r)
            Hessian_true = from_DFpqmn_to_DF(DFUU_true) # (dr, dr)
            assert torch.allclose(Hessian_true, Hessian, atol=1e-4), "Incorrect Hessian"

        return Gradient.detach().cpu(), Hessian.detach().cpu() # (d, r), (dr, dr)
    else :
        ## Get the gradient dU and dV
        func = get_compute_dU_and_dV(A, X, E, just_U=False)
        Gradient_U, Gradient_V, Q, _ = func(U, V, get_Q_and_Delta=True) # (d, r), (d, r)
        #Gradient = torch_vec(torch.cat([Gradient_U, Gradient_V], dim=1)) # (d, 2r) to (2dr,)
        Gradient = torch.cat([torch_vec(Gradient_U), torch_vec(Gradient_V)]) # (2dr,)

        ## Hessian
        if ignore_R_term :
            R = torch.kron(E[:,1] @ U, E[:,0]) + torch.kron(E[:,1], E[:,0] @ U) @ Kdr # (N, dr)
            S = - ( torch.kron(E[:,1] @ V, E[:,0]) + torch.kron(E[:,1], E[:,0] @ V) @ Kdr) # (N, dr)
            tmp = torch.kron(Ir, Q + Q.T)
            Hess_U = (1/N) * tmp # (dr, dr)
            Hess_V = - (1/N) * tmp # (dr, dr)
            Hess_UV = torch.zeros_like(Hess_U)  # (dr, dr)
        else :
            R = torch.kron(E[:,1] @ U, E[:,0]) + torch.kron(E[:,1], E[:,0] @ U) @ Kdr # (N, dr)
            S = - ( torch.kron(E[:,1] @ V, E[:,0]) + torch.kron(E[:,1], E[:,0] @ V) @ Kdr) # (N, dr)
            tmp = torch.kron(Ir, Q + Q.T)
            Hess_U = (1/N) * ( tmp + R.T @ diag_vec_IN @ R ) # (dr, dr)
            Hess_V = (1/N) * ( - tmp + S.T @ diag_vec_IN @ S ) # (dr, dr)
            Hess_UV = (1/N) * R.T @ diag_vec_IN @ S  # (dr, dr)
        DF = [ [Hess_U, Hess_UV], [Hess_UV.T, Hess_V] ] # (2x2) * (dr, dr)
        # Concatenate the blocks to form the full Hessian
        top_row = torch.cat([DF[0][0], DF[0][1]], dim=1) # (dr, 2dr), dGrad(U)/dU and dGrad(U)/dV
        bottom_row = torch.cat([DF[1][0], DF[1][1]], dim=1) # (dr, 2dr) dGrad(V)/dU and dGrad(V)/dV
        Hessian = torch.cat([top_row, bottom_row], dim=0) # (2dr, 2dr)

        if check_if_correct  and (not ignore_R_term) :
            ## Hessian
            if U.grad is not None : U.grad.zero_()
            if V.grad is not None : V.grad.zero_()
            DF_tuple = torch.autograd.functional.jacobian(func, (U, V)) # (2x2) * (d, r, d, r)
            # Transform each Jacobian block into (dr, dr) form
            # To avoid "TypeError: 'tuple' object does not support item assignment"
            DF_true = [[] for _ in range(len(DF_tuple))]
            for i in range(len(DF_tuple)):
                for j in range(len(DF_tuple[0])):
                    DF_true[i].append(from_DFpqmn_to_DF(DF_tuple[i][j])) # (dr, dr)
            # Concatenate the blocks to form the full Hessian
            top_row_true = torch.cat([DF_true[0][0], DF_true[0][1]], dim=1) # (dr, 2dr), dGrad(U)/dU and dGrad(U)/dV
            bottom_row_true = torch.cat([DF_true[1][0], DF_true[1][1]], dim=1) # (dr, 2dr) dGrad(V)/dU and dGrad(V)/dV
            Hessian_true = torch.cat([top_row_true, bottom_row_true], dim=0) # (2dr, 2dr)

            assert torch.allclose(Hessian_true, Hessian, atol=1e-4), "Incorrect Hessian"

        return Gradient.detach().cpu(), Hessian.detach().cpu() # (2dr,), (2dr, 2dr)

if __name__ == "__main__":

    d = 3
    r = 2
    N = 4

    A = torch.randn(size=(d, d)) # (d, d)
    X = torch.randn(size=(N, 2, d)) # (N, d)
    E = torch.randn(size=(N, 2, d)) # (N, d)

    U = torch.randn(d, r, requires_grad=True) # (d, r)
    V = torch.randn(d, r, requires_grad=True) # (d, r)

    Gradient, Hessian = get_gradient_and_hessian(A, X, E, U, V=None, check_if_correct=True)
    Gradient, Hessian = get_gradient_and_hessian(A, X, E, U, V, check_if_correct=True)
    
    print(Gradient.shape, Hessian.shape)

########################################################################################
# Tensor
########################################################################################


class TensorFactorization(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # Assuming x contains three indices (x1, x2, x3) for 3D tensor indexing
        x1, x2, x3 = x[:, 0], x[:, 1], x[:, 2]

        # Use the three indices to index the 3D tensor returned by get_matrix()
        return self.get_matrix()[x1, x2, x3]


class TensorFactorization_UUT_VVT_3D(TensorFactorization):
    def __init__(self, alpha, d: int, r: int = None):
        """
        alpha : init scale
        d : dimension
        r : rank
        """
        super().__init__()
        r = d if r is None else r
        self.U = nn.Parameter(alpha * torch.eye(d).unsqueeze(2).expand(d, r, d))
        self.V = nn.Parameter(alpha * torch.eye(d).unsqueeze(2).expand(d, r, d))

    def get_matrix(self):
        # Perform a contraction over one dimension to generalize the UUT - VVT operation
        return torch.einsum('ijk,ilk->ijl', self.U, self.U) - torch.einsum('ijk,ilk->ijl', self.V, self.V)

    def __repr__(self):
        return f"{self.__class__.__name__}(U=Parameter({self.U.shape}), V=Parameter({self.V.shape}))"


class TensorFactorization_UUT_3D(TensorFactorization):
    def __init__(self, alpha, d: int, r: int = None):
        """
        alpha : init scale
        d : dimension
        r : rank
        """
        super().__init__()
        r = d if r is None else r
        self.U = nn.Parameter(alpha * torch.eye(d).unsqueeze(2).expand(d, r, d))

    def get_matrix(self):
        # Perform a contraction over one dimension to generalize the UUT operation
        # At position (i, j, k) we have sum_l U_ijk V_ilk
        return torch.einsum('ijk,ilk->ijl', self.U, self.U)

    def __repr__(self):
        return f"{self.__class__.__name__}(U=Parameter({self.U.shape}))"


# if __name__ == "__main__":

#     decimals=3

#     d = 3
#     r = 2
#     N = 4

#     A = torch.randn(size=(d, d)) # (d, d)
#     X = torch.randn(size=(N, 2, d)) # (N, d)
#     E = torch.randn(size=(N, 2, d)) # (N, d)

#     U = torch.randn(d, r, requires_grad=True) # (d, r)
#     V = torch.randn(d, r, requires_grad=True) # (d, r)

#     M = U @ U.T - V @ V.T # (d, d)
#     #M.retain_grad() # for Grad(M)
#     #Delta = delta = torch.cat([E[i,0].unsqueeze(1).T @ M @ E[i,1] - X[i,0].unsqueeze(1).T @ A @ X[i,1]  for i in range(N)]) # (N,)
#     Delta = torch.diagonal(E[:,0] @ M @ E[:,1].T - X[:,0] @ A @ X[:,1].T) # (N,)

#     #L = (1/(2*N)) * torch.norm(Delta, p=2) ** 2
#     L = (1/(2*N)) * torch.dot(Delta, Delta)

#     ######### Loss gradient
#     L.backward(retain_graph=True)
#     Ugrad = U.grad.detach()
#     Vgrad = V.grad.detach()

#     ######### Gradient U, V

#     Q = E[:,0].T @ torch.diag(Delta) @ E[:,1] # (d, d)
#     dU = (1/N) * (Q + Q.T) @ U # (d, r)
#     dV =  -(1/N) * (Q + Q.T) @ V # (d, r)

#     # print(torch.allclose(dU, Ugrad, rtol=1e-5))
#     # print(torch.allclose(dV, Vgrad, rtol=1e-5))

#     print(equals(dU, Ugrad, dec=decimals))#, "\n", dU,"\n", Ugrad,"\n")
#     print(equals(dV, Vgrad, dec=decimals))#, "\n", dV,"\n", Vgrad,"\n")


#     ######### Hessian U    
#     IN = torch.eye(N) # (N, N)
#     diag_vec_IN = torch.diag(torch_vec(IN)) # (N^2, N^2)
#     Ir = torch.eye(r) # (r, r)
#     Kdr = torch_commutation_matrix(d, r, min_size_csr=1e10) + 0.0 # (dr, dr)
#     R = torch.kron(E[:,1] @ U, E[:,0]) + torch.kron(E[:,1], E[:,0] @ U) @ Kdr # (N, dr)
#     S = - ( torch.kron(E[:,1] @ V, E[:,0]) + torch.kron(E[:,1], E[:,0] @ V) @ Kdr) # (N, dr)
#     Hess_U = (1/N) * ( torch.kron(Ir, Q + Q.T) + R.T @ diag_vec_IN @ R ) # (dr, dr)
#     Hess_V = (1/N) * ( - torch.kron(Ir, Q + Q.T) + S.T @ diag_vec_IN @ S ) # (dr, dr)
#     Hess_UV = (1/N) * R.T @ diag_vec_IN @ S  # (dr, dr)
#     DFUU1 = from_DF_to_DFpqmn(DF=Hess_U, m=d, n=r, p=d, q=r) # (d, r, d, r)
#     DFVV1 = from_DF_to_DFpqmn(DF=Hess_V, m=d, n=r, p=d, q=r) # (d, r, d, r)
#     DFUV1 = from_DF_to_DFpqmn(DF=Hess_UV, m=d, n=r, p=d, q=r) # (d, r, d, r)
#     DFVU1 = from_DF_to_DFpqmn(DF=Hess_UV.T, m=d, n=r, p=d, q=r) # (d, r, d, r)
#     DF1 = [ [DFUU1, DFUV1], [DFVU1, DFVV1] ] # (2x2) * (d, r, d, r)

#     U.grad.zero_()
#     DFUU2 = get_DFpqmn(F=dU, X=U, p=d, q=r) # (d, r, d, r)
#     print(equals(DFUU1, DFUU2, dec=decimals))#, "\n", DFUU1,"\n", DFUU2,"\n")

#     V.grad.zero_()
#     DFVV2 = get_DFpqmn(F=dV, X=V, p=d, q=r) # (d, r, d, r)
#     print(equals(DFVV1, DFVV2, dec=decimals))#, "\n", DFVV1,"\n", DFVV2,"\n")

#     V.grad.zero_()
#     DFUV2 = get_DFpqmn(F=dU, X=V, p=d, q=r) # (d, r, d, r)
#     print(equals(DFUV1, DFUV2, dec=decimals))#, "\n", DFUV1,"\n", DFUV2,"\n")

#     U.grad.zero_()
#     DFVU2 = get_DFpqmn(F=dV, X=U, p=d, q=r) # (d, r, d, r)
#     print(equals(DFVU1, DFVU2, dec=decimals))#, "\n", DFUU1,"\n", DFUU2,"\n")

#     func = get_compute_dU_and_dV(A, X, E, just_U=True)
#     U.grad.zero_()
#     DFUU3 = torch.autograd.functional.jacobian(func, U)[0] # (d, r, d, r)
#     print(equals(DFUU2, DFUU3, dec=decimals))#, "\n", DFUU2,"\n", DFUU3,"\n")

#     func = get_compute_dU_and_dV(A, X, E, just_U=False)
#     U.grad.zero_()
#     V.grad.zero_()
#     DF3 = torch.autograd.functional.jacobian(func, (U, V)) # (2x2) * (d, r, d, r)
#     for i in range(len(DF3)):
#         for j in range(len(DF3[0])):
#             print(equals(DF1[i][j], DF3[i][j], dec=decimals))#, "\n", DF1[i][j],"\n", DF3[i][j],"\n")

