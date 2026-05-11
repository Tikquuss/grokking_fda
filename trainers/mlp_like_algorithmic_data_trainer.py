import torch
from torch import Tensor
import torch.nn.functional as F

def get_loss(model, batch_x, batch_y, criterion) :
    model.train()
    scores = model(batch_x)
    
    batch_y = batch_y.squeeze()
    scores = scores.squeeze()

    # # Reshape batch_y to (batch_size, 1) if it's (batch_size,)
    # if batch_y.dim() == 1:
    #     batch_y = batch_y.unsqueeze(1) # (batch_size, _)
    # # Ensure scores also have the same shape as batch_y
    # if scores.shape != batch_y.shape:
    #     scores = scores.view_as(batch_y) # (batch_size, _)

    loss = criterion(scores, batch_y)
    return loss, scores

@torch.no_grad()
def eval_model_classification(model, loader, criterion, device, threshod=None):
    model.eval()

    acc = 0
    loss = 0
    n = 0
    all_corrects = []
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        scores = model(batch_x)
        scores = scores.squeeze()
        n += batch_x.shape[0]
        loss += criterion(scores, batch_y).item() * batch_x.shape[0]
        _, preds = scores.max(1)
        corrects = (preds == batch_y).int()
        acc += corrects.sum().item()
        all_corrects.append(corrects.cpu()) # (bs,)
    all_corrects = torch.cat(all_corrects) # (N,)
    #return loss / n, acc / n, all_corrects
    metrics = {"loss" : loss / n, "accuracy": acc / n}#, "n":n}
    return metrics, all_corrects

@torch.no_grad()
def eval_model_regression(model, loader, criterion, device, threshod=1e-4):
    model.eval()
    
    acc = 0
    loss = 0
    n = 0
    all_corrects = []
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        scores = model(batch_x)

        #batch_y = batch_y.squeeze()
        #scores = scores.squeeze()

        # Reshape batch_y to (batch_size, 1) if it's (batch_size,)
        if batch_y.dim() == 1:
            batch_y = batch_y.unsqueeze(1) # (batch_size, _)
        # Ensure scores also have the same shape as batch_y
        if scores.shape != batch_y.shape:
            scores = scores.view_as(batch_y) # (batch_size, _)

        n += batch_x.shape[0]
        loss += criterion(scores, batch_y).item() * batch_x.shape[0]

        if "MSELoss" in str(type(criterion)) : 
            errors = F.mse_loss(scores, batch_y, reduction='none').mean(dim=1) # (batch_size,)
        elif "L1Loss" in str(type(criterion)) : 
            errors = F.l1_loss(scores, batch_y, reduction='none').mean(dim=1) # (batch_size,)
        #loss += errors.mean().item()
        corrects = (errors < threshod).int()
        acc += corrects.sum().item()
        all_corrects.append(corrects.cpu()) # (bs,)

    all_corrects = torch.cat(all_corrects) # (N,)
    
    metrics = {"loss" : loss / n, "accuracy": acc / n}#, "n":n}
    return metrics, all_corrects
    