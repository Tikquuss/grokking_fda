import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import inspect
from optimizers.optim import get_params_from_string, bool_flag

########################################################################################
########################################################################################

def get_criterion(s):
    """
    Parse criterion parameters.
    Input should be of the form:
        - "cross_entropy_loss,reduction=mean"
        - "focal_loss,gamma=0.0,reduction=mean"
        - "square_loss_classification,apply_softmax=False,reduction=mean"
        - "absolute_loss_classification,apply_softmax=False,reduction=mean"
        - "hinge_loss,margin=1.0,squared_hinge_loss=True,reduction=mean"
    """
    method, loss_params = get_params_from_string(s, separator = ",", have_method=True)

    if method == 'cross_entropy_loss':     
        loss_fn = CrossEntropyLoss
    # nn.MSELoss(reduction=reduction) if squared_loss else nn.L1Loss(reduction=reduction)
    elif method == "focal_loss":
        loss_fn = FocalLoss
    elif method == 'square_loss_regression':
        #loss_fn = nn.MSELoss
        loss_fn = MSELoss
    elif method == 'absolute_loss_regression':
        #loss_fn = nn.L1Loss
        loss_fn = L1Loss
    elif method in ['square_loss_classification', 'absolute_loss_classification']:
        k = float(loss_params.pop("k", 1.0))
        M = float(loss_params.pop("M", 1.0))
        if k==1.0 and M==1.0 :
            loss_fn = SquareOrAbsoluteLossClassification
        else :
            loss_fn = RescaleSquareOrAbsoluteLossClassification
            loss_params["k"] = k
            loss_params["M"] = M
        loss_params["squared_loss"] = method=='square_loss_classification'
        loss_params["apply_softmax"] = bool_flag(loss_params.get("apply_softmax", 'True'))

    elif "hinge_loss" in method :
        loss_fn = HingeLoss
        loss_params["squared_hinge_loss"] = bool_flag(loss_params.get("squared_hinge_loss", 'True')) 
    else:
        raise Exception('Unknown loss function: "%s"' % method)

    for p in ["reduce", "size_average"] :
        v = loss_params.get(p, 'blabla')
        if v != 'blabla':
            loss_params[p] = bool_flag(v)

    # check that we give good parameters to the loss function
    # inspect.getargspec() is deprecated since Python 3.0, use inspect.signature() or inspect.getfullargspec()
    try : 
        #expected_args = inspect.getargspec(loss_fn.__init__)[0]
        expected_args = inspect.getfullargspec(loss_fn.__init__)[0]
    except ValueError: #Function has keyword-only parameters or annotations, use getfullargspec() API which can support them
        #expected_args = inspect.getfullargspec(loss_fn.__init__)[0]
        expected_args = inspect.getargspec(loss_fn.__init__)[0]

    assert expected_args[0] == 'self'
    if not all(k in expected_args[1:] for k in loss_params.keys()):
        raise Exception('Unexpected parameters: expected "%s", got "%s"' % (
            str(expected_args[2:]), str(loss_params.keys())))
    
    return loss_fn(**loss_params)

########################################################################################
########################################################################################
########################################################################################
########################################################################################

class MSELoss(nn.MSELoss):
    """
    Mean square error
    https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html
    """
    # def __init__(self, *args, **kwargs):
    #     super(MSELoss, self).__init__(*args, **kwargs)

    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super(MSELoss, self).__init__(size_average=size_average, reduce=reduce, reduction=reduction)

    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param Y: input (*), where ∗ means any number of dimensions.
        :param hat_Y: target, (*)
        """
        # return F.mse_loss(input=hat_Y, target=Y, reduction="mean") / 2
        # return ((hat_Y-Y)**2).mean() / 2
        # return (1/np.prod(hat_Y.shape))*((hat_Y-Y)**2).sum() / 2
        # return (1/np.prod(hat_Y.shape))*torch.trace((hat_Y-Y).T @ (hat_Y-Y)) / 2
        return super().forward(hat_Y, Y) / 2
 
    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        :param Y: input (*), where ∗ means any number of dimensions.
        :param hat_Y: target, (*)
        """
        Delta_Y = hat_Y-Y # (N, *)
        dhat_Y = (1/np.prod(hat_Y.shape[1:])) * Delta_Y # (N, *)
        losses = Delta_Y**2 / 2 # (N, *)
        losses = losses.mean(dim=list(range(1, losses.dim()))) # (N,)

        ### check if correct
        if check_if_correct :
            def compute_loss(hat_Y):
                #L = (hat_Y-Y)**2 / 2
                L = F.mse_loss(input=hat_Y, target=Y, reduction="none") / 2 # (N, *)
                # Compute the mean over all dimensions except the first one
                return L.mean(dim=list(range(1, L.dim()))) # (N,)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T # (N, C)
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"
  
        return losses, dhat_Y

########################################################################################
########################################################################################

class L1Loss(nn.L1Loss):
    """
    Mean Absolute error
    https://pytorch.org/docs/stable/generated/torch.nn.L1Loss.html
    """
    # def __init__(self, *args, **kwargs):
    #     super(L1Loss, self).__init__(*args, **kwargs)

    def __init__(self, size_average=None, reduce=None, reduction='mean'):
        super(L1Loss, self).__init__(size_average=size_average, reduce=reduce, reduction=reduction)

    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param Y: input (*), where ∗ means any number of dimensions.
        :param hat_Y: target, (*)
        """
        # return F.l1_loss(input=hat_Y, target=Y, reduction="mean")
        # return (hat_Y-Y).abs().mean() 
        # return (1/np.prod(hat_Y.shape))*(hat_Y-Y).abs().sum() 
        # # # return (1/np.prod(hat_Y.shape))*torch.trace((hat_Y-Y).abs() @ torch.ones(C, N).to(hat_Y.device)) 
        # # # return (1/np.prod(hat_Y.shape))*torch.trace((hat_Y-Y).T @ Delta_Y)
        return super().forward(hat_Y, Y)
 
    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        :param Y: input (*), where ∗ means any number of dimensions.
        :param hat_Y: target, (*)
        """
        Delta_Y = hat_Y-Y # (N, *)
        dhat_Y = (1/np.prod(hat_Y.shape[1:])) * torch.sign(Delta_Y) # (N, *)
        losses = Delta_Y.abs() # (N, *)
        losses = losses.mean(dim=list(range(1, losses.dim()))) # (N,)

        ### check if correct
        if check_if_correct :
            def compute_loss(hat_Y):
                #L = (hat_Y-Y).abs() # (N, *)
                L = F.l1_loss(input=hat_Y, target=Y, reduction="none") # (N, *)
                # Compute the mean over all dimensions except the first one
                return L.mean(dim=list(range(1, L.dim()))) # (N,)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T # (N, C)
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"

        return losses, dhat_Y
        
########################################################################################
########################################################################################
########################################################################################
########################################################################################

class CrossEntropyLoss(nn.CrossEntropyLoss):
    """Cross Entropy loss"""
    # def __init__(self, *args, **kwargs):
    #     super(CrossEntropyLoss, self).__init__(*args, **kwargs)

    def __init__(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0):
        super(CrossEntropyLoss, self).__init__(weight=weight, size_average=size_average, ignore_index=ignore_index, reduce=reduce, reduction=reduction, label_smoothing=label_smoothing)

    # def forward(self, hat_Y, Y, *args, **kwargs):
    #     """
    #     :param Y: true classes (N,)
    #     :param hat_Y: output logit (N, C)
    #     """
    #     N, C = hat_Y.shape
    #     P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) # (N, C)
    #     #hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
    #     hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
    #     return - (1/N) * (P * hat_P.log()).sum(dim=1).sum()
    #     return - (1/N) * (P.T @ hat_P.log()).trace()

    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        Compute the gradient of the loss with respect to the logits.
        :param Y: true classes (N,)
        :param hat_Y: output logit (N, C)
        """
        N, C = hat_Y.shape
        P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) # (N, C)
        hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
        #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
        dhat_Y = hat_P-P # (N, C)

        ##############################       
        losses = - (P * hat_P.log()).sum(dim=1) # (N,)
        ##############################

        ### check if correct
        if check_if_correct :
            def compute_loss(hat_Y):
                hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
                return - (P * hat_P.log()).sum(dim=1) # (N,)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T # (N, C)
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"

        return losses, dhat_Y


########################################################################################
########################################################################################

class FocalLoss(CrossEntropyLoss):
    """Focal loss"""
    # def __init__(self, *args, **kwargs):
    #     super(CrossEntropyLoss, self).__init__(*args, **kwargs)

    def __init__(self, gamma=0.0, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction='mean', label_smoothing=0.0):
        super(FocalLoss, self).__init__(weight=weight, size_average=size_average, ignore_index=ignore_index, reduce=reduce, reduction=reduction, label_smoothing=label_smoothing)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param Y: true classes (N,)
        :param hat_Y: output logit (N, C)
        """
        N, C = hat_Y.shape
        P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) # (N, C)

        hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
        #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C) 
        
        losses = - (P * (1 - hat_P)**self.gamma * hat_P.log()).sum(dim=1) # (N,)
        if self.reduction == 'none':
            return losses
        elif self.reduction == 'mean':
            return torch.mean(losses)
        elif self.reduction == 'sum':
            return torch.sum(losses)
        else:
            raise NotImplementedError("Invalid reduction mode: {}".format(self.reduction))

    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        Compute the gradient of the loss with respect to the logits.
        :param Y: true classes (N,)
        :param hat_Y: output logit (N, C)
        """
        N, C = hat_Y.shape
        P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) # (N, C)
        hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
        #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)

        ##############################       
        losses = - (P * (1 - hat_P)**self.gamma * hat_P.log()).sum(dim=1) # (N,)
        ##############################
        # TODO
        def compute_loss(hat_Y):
            hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
            #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
            return - (P * (1 - hat_P)**self.gamma * hat_P.log()).sum(dim=1) # (N,)
        dhat_Y = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            
        return losses, dhat_Y


########################################################################################
########################################################################################

class SquareOrAbsoluteLossClassification(nn.Module):
    """Absolute or Square loss for classification"""
    def __init__(self, squared_loss=True, apply_softmax=False, size_average=None, reduce=None, reduction='mean'):
        """
        Absolute or Square loss for classification
        """
        super(SquareOrAbsoluteLossClassification, self).__init__()
        if squared_loss :
            self.criterion = nn.MSELoss(size_average=size_average, reduce=reduce, reduction=reduction)
        else :
            self.criterion = nn.L1Loss(size_average=size_average, reduce=reduce, reduction=reduction)
        self.reduction = self.criterion.reduction
        self.squared_loss = squared_loss
        self.power = 2.0 if squared_loss else 1.0
        self.apply_softmax = apply_softmax

    def forward_from_onehot(self, hat_Y, P, *args, **kwargs):
        """
        :param hat_Y: output logit (N, C)
        :param P: one-hot vector containing the true classes (N, C)
        """
        if self.apply_softmax : 
            #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(hat_Y.shape[1], hat_Y.shape[1]).to(hat_Y.device)) # (N, C)
            hat_P = hat_Y.softmax(dim=-1) # (N, C)
            loss = (1/self.power) * self.criterion(hat_P, P, *args, **kwargs)
        else : 
            #hat_Y = hat_Y.log_softmax(dim=-1) # (N, C)
            loss = (1/self.power) * self.criterion(hat_Y, P, *args, **kwargs)

        if loss.dim()>=2:
            # Calculate the mean over all dimensions except the first one
            loss = loss.mean(dim=tuple(range(1, loss.dim())))

        return loss

    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param hat_Y: output logit (N, C)
        :param Y: true classes (N,)
        """
        N, C = hat_Y.shape
        P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) # (N, C)
        return self.forward_from_onehot(hat_Y, P, *args, **kwargs)
        
    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        Compute the gradient of the loss with respect to the logits.
        :param hat_Y: output logit (N, C)
        :param Y: true classes (N,)
        """
        N, C = hat_Y.shape
        P = torch.nn.functional.one_hot(Y, num_classes=C).float().to(hat_Y.device) # (N, C)

        if self.apply_softmax :

            #hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
            One_CC = torch.ones(C, C).to(hat_Y.device) # (C, C)
            hat_P = hat_Y.exp() / (hat_Y.exp() @ One_CC) # (N, C)
            Delta_P = hat_P-P # (N, C)

            if self.squared_loss :
                dhat_Y = (1/C) * hat_P * ( Delta_P - (Delta_P*hat_P)@One_CC ) # (N, C)
                ##############################
                # loss = (1/2)*torch.nn.MSELoss(reduction="mean")(input=hat_P, target=P) 
                # loss = (1/2)*(Delta_P**2).mean(dim=1).mean() 
                # loss = (1/(2*N*C))*(Delta_P**2).sum(dim=1).sum() 
                # loss = (1/(2*N*C))*torch.trace(Delta_P.T @ Delta_P) 

                losses = (1/2)*(Delta_P**2).mean(dim=1) # (N,)
                ##############################
            else :
                # TODO : use formula
                def compute_loss(hat_Y):
                    hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
                    return (hat_P-P).abs().mean(dim=1) # (N,)
                dhat_Y = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
                dhat_Y = dhat_Y.diagonal(dim1=0, dim2=1).T # (N, C)

                ##############################
                # loss = torch.nn.L1Loss(reduction="mean")(input=hat_P, target=P) 
                # loss = Delta_P.abs().mean(dim=1).mean() 
                # loss = (1/(N*C))*Delta_P.abs().sum(dim=1).sum() 
                # loss = (1/(N*C))*torch.trace(Delta_P.abs() @ torch.ones(C, N).to(hat_Y.device)) 
                # loss = (1/(N*C))*torch.trace(Delta_P.T @ Delta_P)

                losses = Delta_P.abs().mean(dim=1) # (N,)
                ##############################

        else :
            Delta_Y = hat_Y-P
            if self.squared_loss :
                dhat_Y = (1/C) * Delta_Y # (N, C)
                ##############################
                # loss = (1/2)*torch.nn.MSELoss(reduction="mean")(input=hat_Y, target=P) 
                # loss = (1/2)*(Delta_Y**2).mean(dim=1).mean() 
                # loss = (1/(2*N*C))*(Delta_Y**2).sum(dim=1).sum() 
                # loss = (1/(2*N*C))*torch.trace(Delta_Y.T @ Delta_Y) 

                losses = (1/2) * (Delta_Y**2).mean(dim=1) # (N,)
                ##############################
            else :
                dhat_Y = (1/C) * torch.sign(Delta_Y) # (N, C)
                ##############################
                # loss = torch.nn.L1Loss(reduction="mean")(input=hat_Y, target=P) 
                # loss = Delta_Y.abs().mean(dim=1).mean() 
                # loss = (1/(N*C))*Delta_Y.abs().sum(dim=1).sum() 
                # loss = (1/(N*C))*torch.trace(Delta_Y.abs() @ torch.ones(C, N).to(hat_Y.device)) 
                # loss = (1/(N*C))*torch.trace(Delta_Y.T @ Delta_Y)

                losses = Delta_Y.abs().mean(dim=1) # (N,)
                ##############################

        ### check if correct
        if check_if_correct :
            def compute_loss(hat_Y):
                if self.apply_softmax :
                    #hat_P = torch.softmax(hat_Y, dim=1) # (N, C)
                    One_CC = torch.ones(C, C).to(hat_Y.device) # (C, C)
                    hat_P = hat_Y.exp() / (hat_Y.exp() @ One_CC) # (N, C)
                    Delta_P = hat_P-P # (N, C)
                    return (1/2)*(Delta_P**2).mean(dim=1) if self.squared_loss else Delta_P.abs().mean(dim=1) # (N,)
                else :
                    Delta_Y = hat_Y-P
                    return (1/2)*(Delta_Y**2).mean(dim=1) if self.squared_loss else Delta_Y.abs().mean(dim=1) # (N,)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T # (N, C)
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"

        return losses, dhat_Y

    def __repr__(self):
        class_name = self.criterion.__repr__() # MSELoss(), L1Loss()
        #return class_name.split(")")[0] + f"apply_softmax={self.apply_softmax})"

        # Get the arguments passed to the __init__ method
        init_signature = inspect.signature(self.__init__)
        init_params = init_signature.parameters
        
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        
        # Print them in the desired format
        class_name = self.__class__.__name__ # SquareOrAbsoluteLossClassification
        class_name = self.criterion.__class__.__name__ # MSELoss, L1Loss
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'{class_name}({formatted_params})'

########################################################################################
########################################################################################

class HingeLoss(nn.Module):
    """Hinge loss"""
    def __init__(self, margin, squared_hinge_loss=True, size_average=None, reduce=None, reduction='mean'):
        """
        margin : margin for hinge loss
        squared_hinge_loss : with the vanilla hinge loss of the square version
        """
        super(HingeLoss, self).__init__()
        assert reduction in [None, "sum", "mean"]
        self.margin = margin 
        self.squared_hinge_loss = squared_hinge_loss
        self.power = 2.0 if squared_hinge_loss else 1.0
        self.reduction = reduction

    def forward(self, hat_Y, Y):
        """
        Hinge loss for classification
        Thanks https://ljvmiranda921.github.io/notebook/2017/02/11/multiclass-svm/

        :param Y: true classes (N,)
        :param hat_Y: output logit (N, C)
        """
        N = hat_Y.shape[0]
        hat_Y_iyi = hat_Y[torch.arange(N), Y].unsqueeze(1) # (N, 1)
        margins = hat_Y - hat_Y_iyi + self.margin # (N, C)
        max_margins = torch.maximum(torch.zeros_like(margins), margins)**self.power # (N, C)
        max_margins[torch.arange(N), Y] = 0
        loss = (1/self.power) * max_margins.sum(dim=-1) # (N,)
        if self.reduction == "sum" : loss = loss.sum()
        if self.reduction == "mean" : loss = (1/N) * loss.sum()
        return loss

    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        Compute the gradient of the loss with respect to the logits.
        :param Y: true classes (N,)
        :param hat_Y: output logit (N, C)
        """
        N, C = hat_Y.shape
        hat_Y_iyi = hat_Y[torch.arange(N), Y].unsqueeze(1) # (N, 1)
        margins = hat_Y - hat_Y_iyi + self.margin # (N, C)

        if self.squared_hinge_loss :
            mathcal_N = margins*(margins >= 0) # (N, C)
            mathcal_N[torch.arange(N), Y] = margins[torch.arange(N), Y] -  torch.sum(margins*(margins >= 0), dim=1)
            dhat_Y =  mathcal_N # (N, C)
        else :
            mathcal_M = 1.0*(margins >= 0) # (N, C)
            mathcal_M[torch.arange(N), Y] -= torch.sum(mathcal_M, dim=1) # (N,)
            dhat_Y = mathcal_M # (N, C)

        ##############################
        max_margins = torch.maximum(torch.zeros_like(margins), margins)**self.power # (N, C)
        max_margins[torch.arange(N), Y] = 0
        losses = (1/self.power) * max_margins.sum(dim=-1) # (N,)
        ##############################

        ### check if correct
        if check_if_correct :
            def compute_loss(hat_Y):
                hat_Y_iyi = hat_Y[torch.arange(N), Y].unsqueeze(1) # (N, 1)
                margins = hat_Y - hat_Y_iyi + self.margin # (N, C)
                max_margins = torch.maximum(torch.zeros_like(margins), margins)**self.power # (N, C)
                max_margins[torch.arange(N), Y] = 0
                return (1/self.power) * max_margins.sum(dim=-1) # (N,)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T # (N, C)
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"
        
        return losses, dhat_Y

    def __repr__(self):
        #return f"HingeLoss(margin={self.margin},squared_hinge_loss={self.squared_hinge_loss})"

        # Get the arguments passed to the __init__ method
        init_signature = inspect.signature(self.__init__)
        init_params = init_signature.parameters
        
        # Get the values of these parameters from the instance
        init_args = {name: getattr(self, name, None) for name in init_params if name != 'self'}
        
        # Print them in the desired format
        class_name = self.__class__.__name__ # HingeLoss
        formatted_params = ', '.join(f'{name}={value}' for name, value in init_args.items())
        return f'{class_name}({formatted_params})'

########################################################################################
########################################################################################

class RescaleSquareOrAbsoluteLossClassification(SquareOrAbsoluteLossClassification):
    """Absolute of Square loss"""
    def __init__(self, squared_loss=True, apply_softmax=False, k=1.0, M=1.0, size_average=None, reduce=None, reduction='mean'):
        """
        Rescaled Absolute or Square loss. 

        If we have an expected class label $y \in [C]$ and a predicted logit (or probability when softmax is applied) $\hat{y} \in \mathbb{R}^C$, 
        the square ($q=2$) or absolute ($q=1$) loss writes 
        $\frac{1}{qC} \| \hat{y} - \texttt{onehot}(y) \|_q^q = \frac{1}{qC} \left( |\hat{y}_y - 1|^q + \sum_{i \ne y} |\hat{y}_i|^q  \right)$

        In the rescale loss, 
        * the loss value at the true label is rescaled by a constant $k>0$
        * the one hot encoding is rescaled by a constant $M>0$ (the one hot vector is multiplied by $M$) 

        So that the rescaled loss writes 
        $$
        \frac{1}{qC} \left( k \times |\hat{y}_y - M|^q + \sum_{i \ne y} |\hat{y}_i|^q  \right)
        = \frac{1}{qC} \left( | k^{1/q} * \hat{y}_y - k^{1/q} * M |^q + \sum_{i \ne y} |\hat{y}_i|^q  \right)
        = \frac{1}{qC} \| \hat{y}' - k^{1/q} \times M \times \texttt{onehot}(y) \|_q^q
        $$
        with $\hat{y}'_i = k^{1/q} \hat{y}_i$ if $i=y$, and $\hat{y}'_i = \hat{y}_i$ if $i \ne y$.

        The rescale **square** loss was used in the classification setting :
        * by Ahmet Demirkaya, Jiasi Chen and Samet Oymak in the paper (2020)
            "Exploring the Role of Loss Functions in Multiclass Classification" (https://ieeexplore.ieee.org/document/9086269)
            They introduced the parameter k and used it to increase the emphasis on the correct class in multiclass classification
        * by Like Hui and Mikhail Belkin in the paper  (2021)
            "Evaluation of Neural Architectures Trained with Square Loss vs Cross-Entropy in Classification Tasks" (https://arxiv.org/abs/2006.07322)
            They proved how adding k can simplify the optimization landscape, and find that for very large class numbers (≥ 42 in they experiments)
            additional parameter M further improves performance.
            So, as C increases, M should also be increased
        * by Jinxin Zhou, Xiao Li, Tianyu Ding, Chong You, Qing Qu and Zhihui Zhu in the paper (2022)
            "On the Optimization Landscape of Neural Collapse under MSE Loss: Global Optimality with Unconstrained Features" (https://arxiv.org/abs/2203.01238)
            They analysed neural collapse on this rescaled version of the MSE
        """
        super(RescaleSquareOrAbsoluteLossClassification, self).__init__(squared_loss, apply_softmax, size_average, reduce, reduction)
        self.k = k
        self.M = M
        self.scaling_factor = self.k ** (1 / self.power)

    # def forward(self, hat_Y, Y, *args, **kwargs):
    #     N, C = hat_Y.shape
    #     P = F.one_hot(Y, num_classes=C).to(hat_Y.device, dtype=hat_Y.dtype)

    #     # Rescale the logits for the true class 
    #     # hat_Y[range(N), Y] *= self.scaling_factor 
    #     hat_Y_rescaled = hat_Y.clone()
    #     hat_Y_rescaled[range(N), Y] *= self.scaling_factor
    #     # Rescale the one-hot encoded targets
    #     P_rescaled = self.scaling_factor * self.M * P

    #     return self.forward_from_onehot(hat_Y_rescaled, P_rescaled, *args, **kwargs)
    #     return super().forward_from_onehot(hat_Y_rescaled, P_rescaled, *args, **kwargs)

        
    # def gradient_logits(self, hat_Y, Y, check_if_correct=False):
    #     """
    #     Compute the gradient of the loss with respect to the logits.
    #     :param hat_Y: output logit (N, C)
    #     :param Y: true classes (N,)
    #     """
    #     N, C = hat_Y.shape
    #     P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype)  # (N, C)
        
    #     # Scale the logits for the true class
    #     hat_Y_rescaled = hat_Y.clone()
    #     hat_Y_rescaled[range(N), Y] *= self.scaling_factor

    #     # Scale the one-hot encoded target by M
    #     P_rescaled = self.scaling_factor * self.M * P

    #     # Calculate the gradient
    #     if self.apply_softmax:
    #         hat_P = hat_Y_rescaled.softmax(dim=-1)  # (N, C)
    #         Delta_P = hat_P - P_rescaled  # (N, C)

    #         if self.squared_loss:
    #             dhat_Y = (1/C) * hat_P * (Delta_P - (Delta_P * hat_P).sum(dim=-1, keepdim=True))  # (N, C)
    #             losses = (1 / 2) * (Delta_P ** 2).mean(dim=1)  # (N,)
    #         else:
    #             def compute_loss(hat_Y):
    #                 hat_Y_rescaled = hat_Y.clone()
    #                 hat_Y_rescaled[range(N), Y] *= self.scaling_factor
    #                 hat_P = hat_Y_rescaled.softmax(dim=-1)  # (N, C)
    #                 #hat_P = hat_Y.exp() / (hat_Y.exp() @ torch.ones(C, C).to(hat_Y.device)) # (N, C)
    #                 return (hat_P-P_rescaled).abs().mean(dim=1) # (N,)
    #             dhat_Y = torch.autograd.functional.jacobian(compute_loss, hat_Y) # (N, N, C)
    #             dhat_Y = dhat_Y.diagonal(dim1=0, dim2=1).T # (N, C)

    #             # dhat_Y = torch.autograd.functional.jacobian(lambda x: (hat_P - P_rescaled).abs().mean(dim=1), hat_Y)  # (N, N, C)
    #             # dhat_Y = dhat_Y.diagonal(dim1=0, dim2=1).T  # (N, C)
    #             losses = Delta_P.abs().mean(dim=1)  # (N,)
    #     else:
    #         Delta_Y = hat_Y_rescaled - P_rescaled
    #         if self.squared_loss:
    #             dhat_Y = (1/C) * Delta_Y  # (N, C)
    #             losses = (1 / 2) * (Delta_Y ** 2).mean(dim=1)  # (N,)
    #         else:
    #             dhat_Y = (1/C) * torch.sign(Delta_Y)  # (N, C)
    #             losses = Delta_Y.abs().mean(dim=1)  # (N,)

    #     if check_if_correct:
    #         def compute_loss(hat_Y_rescaled):
    #             if self.apply_softmax:
    #                 hat_P = hat_Y_rescaled.softmax(dim=-1)
    #                 Delta_P = hat_P - P_rescaled
    #                 return (1 / 2) * (Delta_P ** 2).mean(dim=1) if self.squared_loss else Delta_P.abs().mean(dim=1)
    #             else:
    #                 Delta_Y = hat_Y_rescaled - P_rescaled
    #                 return (1 / 2) * (Delta_Y ** 2).mean(dim=1) if self.squared_loss else Delta_Y.abs().mean(dim=1)
            
    #         dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y_rescaled)
    #         dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T
    #         print(dhat_Y, dhat_Y_true)
    #         assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"

    #     return losses, dhat_Y

    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param hat_Y: output logit (N, C)
        :param Y: true classes (N,)
        """
        N, C = hat_Y.shape
        # Rescale the one-hot encoding by k^(1/q) * M
        P = F.one_hot(Y, num_classes=C).to(device=hat_Y.device, dtype=hat_Y.dtype) * (self.scaling_factor * self.M)
        
        # Apply softmax if needed
        if self.apply_softmax:
            hat_Y_softmax = hat_Y.softmax(dim=-1)
            hat_Y_scaled = hat_Y_softmax.clone()
            # Scale logits of the true class by k^(1/q)
            hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
        else:
            # If softmax is not applied, directly scale the logits
            hat_Y_scaled = hat_Y.clone()
            hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
        
        # Compute the rescaled loss
        loss = (1 / self.power) * self.criterion(hat_Y_scaled, P, *args, **kwargs)

        # Reduce loss if needed
        if loss.dim() >= 2:
            loss = loss.mean(dim=tuple(range(1, loss.dim())))

        return loss

    def gradient_logits(self, hat_Y, Y, check_if_correct=False):
        """
        :param hat_Y: output logit (N, C)
        :param Y: true classes (N,)
        """
        N, C = hat_Y.shape
        # Rescale the one-hot encoding by k^(1/q) * M
        P = torch.nn.functional.one_hot(Y, num_classes=C).float().to(hat_Y.device) * (self.scaling_factor * self.M)

        # Apply softmax if needed
        if self.apply_softmax:
            hat_Y_softmax = hat_Y.softmax(dim=-1)
            hat_Y_scaled = hat_Y_softmax.clone()
            hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
            
            One_CC = torch.ones(C, C).to(hat_Y.device)
            Delta_P = hat_Y_scaled - P

            # if self.squared_loss:
            #     # Gradient computation with the softmax case
            #     dhat_Y = (1 / C) * (Delta_P - (Delta_P * hat_Y_softmax) @ One_CC)
            #     dhat_Y[torch.arange(N), Y] *= self.scaling_factor
            #     losses = (1 / 2) * (Delta_P ** 2).mean(dim=1)
            # else:
            #     # Use autograd for absolute loss due to complexity
            #     def compute_loss(hat_Y):
            #         hat_Y_softmax = hat_Y.softmax(dim=-1)
            #         hat_Y_scaled = hat_Y_softmax.clone()
            #         hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
            #         return (hat_Y_scaled - P).abs().mean(dim=1)
            #     dhat_Y = torch.autograd.functional.jacobian(compute_loss, hat_Y)
            #     dhat_Y = dhat_Y.diagonal(dim1=0, dim2=1).T
            #     losses = Delta_P.abs().mean(dim=1)

            # Use autograd to compute the gradient correctly due to the complexity of softmax and scaling
            def compute_loss(hat_Y):
                hat_Y_softmax = hat_Y.softmax(dim=-1)
                hat_Y_scaled = hat_Y_softmax.clone()
                hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
                Delta_P = hat_Y_scaled - P
                if self.squared_loss:
                    return (1 / 2) * (Delta_P ** 2).mean(dim=1)  # (N,)
                else:
                    return Delta_P.abs().mean(dim=1)  # (N,)

            # Compute gradients via autograd
            dhat_Y = torch.autograd.functional.jacobian(compute_loss, hat_Y)
            dhat_Y = dhat_Y.diagonal(dim1=0, dim2=1).T

            # Compute losses
            if self.squared_loss:
                losses = (1 / 2) * (Delta_P ** 2).mean(dim=1)  # (N,)
            else:
                losses = Delta_P.abs().mean(dim=1)  # (N,)
                
        else:
            hat_Y_scaled = hat_Y.clone()
            hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
            Delta_Y = hat_Y_scaled - P

            if self.squared_loss:
                dhat_Y = (1 / C) * Delta_Y
                dhat_Y[torch.arange(N), Y] *= self.scaling_factor
                losses = (1 / 2) * (Delta_Y ** 2).mean(dim=1)
            else:
                dhat_Y = (1 / C) * torch.sign(Delta_Y)
                dhat_Y[torch.arange(N), Y] *= self.scaling_factor
                losses = Delta_Y.abs().mean(dim=1)

        if check_if_correct:
            def compute_loss(hat_Y):
                hat_Y_scaled = hat_Y.softmax(dim=-1).clone() if self.apply_softmax else hat_Y.clone()
                hat_Y_scaled[torch.arange(N), Y] *= self.scaling_factor
                Delta_Y = hat_Y_scaled - P
                return (1 / 2) * (Delta_Y ** 2).mean(dim=1) if self.squared_loss else Delta_Y.abs().mean(dim=1)
            dhat_Y_true = torch.autograd.functional.jacobian(compute_loss, hat_Y)
            dhat_Y_true = dhat_Y_true.diagonal(dim1=0, dim2=1).T
            assert torch.allclose(dhat_Y, dhat_Y_true, atol=1e-4), "Incorrect gradient"

        return losses, dhat_Y
        
    def __repr__(self):
        return f'Rescaled{super().__repr__()}'


class Rescale_Square_Loss(nn.Module):
    """
    https://github.com/jinxinzhou/neural-collapse-MSE/blob/main/utils.py#L136
    """
    def __init__(self, k=1, M=1,  reduction='mean'):
        """
        param k: k rescales the loss value at the true label,
        param M: M rescales the one-hot encoding
        """
        super(Rescale_Square_Loss, self).__init__()
        self.k = k
        self.M = M
        self.reduction = reduction

    def forward(self, output, target):
        # First, transfer class labels to one-hot targets
        num_classes = output.shape[1]
        one_hot_target = F.one_hot(target.type(torch.LongTensor), num_classes=num_classes).type(torch.FloatTensor).to(target.device)
        diff = (output - self.M * one_hot_target) ** 2
        diff = diff * (1-one_hot_target) + diff * one_hot_target * self.k
        #print(diff)
        loss_tmp = torch.mean(diff, dim=1, keepdim=True)

        if self.reduction == 'none':
            loss = loss_tmp
        elif self.reduction == 'mean':
            loss = torch.mean(loss_tmp)
        elif self.reduction == 'sum':
            loss = torch.sum(loss_tmp)
        else:
            raise NotImplementedError("Invalid reduction mode: {}".format(self.reduction))
        return loss / 2

class RescaleSquareOrAbsoluteLossClassification_(nn.Module):
    """Rescaled Absolute or Square loss for classification."""
    def __init__(self, squared_loss=True, apply_softmax=False, k=1.0, M=1.0, size_average=None, reduce=None, reduction='mean'):
        """
        Rescaled Absolute or Square loss.
        """
        super(RescaleSquareOrAbsoluteLossClassification, self).__init__()
        self.k = k
        self.M = M
        self.reduction = reduction
        self.squared_loss = squared_loss
        self.apply_softmax = apply_softmax
    
    def forward(self, hat_Y, Y, *args, **kwargs):
        """
        :param hat_Y: output logit (N, C)
        :param Y: true classes (N,)
        """
        N, C = hat_Y.shape
        # Convert class labels to one-hot targets
        P = F.one_hot(Y, num_classes=C).to(hat_Y.device, dtype=hat_Y.dtype)

        if self.apply_softmax:
            hat_Y = hat_Y.softmax(dim=-1)  # (N, C)

        # Compute the squared difference with scaling
        diff = (hat_Y - self.M * P) ** 2
        # Scale the loss contributions for true labels by k
        diff = diff * (1 - P) + diff * P * self.k

        # Reduce loss across the batch
        loss = torch.mean(diff, dim=1, keepdim=True) / 2  # Mean over classes and divide by 2

        if self.reduction == 'none':
            return loss
        elif self.reduction == 'mean':
            return torch.mean(loss)
        elif self.reduction == 'sum':
            return torch.sum(loss)
        else:
            raise NotImplementedError(f"Invalid reduction mode: {self.reduction}")

########################################################################################
########################################################################################
        
if __name__ == "__main__":

    device = 'cpu' # "cuda" if torch.cuda.is_available() else "cpu"
    N, C = 5, 3
    hat_Y = torch.randn(size=(N, C)) # (N, C)
    
    ### Regression
    criterion_str = "square_loss_regression,reduction=mean"
    criterion_str = "absolute_loss_regression,reduction=mean"
    Y = torch.randn(size=(N, C)) # (N,)

    # ### Classifition
    # criterion_str = "cross_entropy_loss,reduction=mean"
    # criterion_str = "square_loss_classification,apply_softmax=False,k=2.0,M=4.0,reduction=mean"
    # #criterion_str = "absolute_loss_classification,apply_softmax=False,k=1.0,M=4.0,reduction=mean"
    # #criterion_str = "hinge_loss,margin=1.0,squared_hinge_loss=False,reduction=mean"
    # Y = torch.randint(low=0, high=C, size=(N,)) # (N,)
    
    criterion = get_criterion(criterion_str).to(device)
    print(criterion)

    loss = criterion(hat_Y, Y)
    print(loss)

    losses, dhat_Y = criterion.gradient_logits(hat_Y, Y, check_if_correct=True) # (N,), (N, C)
    print(losses.shape, dhat_Y.shape)
    print("losses.mean(), losses.mean() == loss", losses.mean(), round(losses.mean().item(), 5) == round(loss.item(), 5))
    