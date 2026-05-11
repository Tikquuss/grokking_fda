import torch
from torch import Tensor

def get_loss(model, batch_x, batch_y, criterion) :
    model.train()
    y_hat_rhs, y_rhs = model(batch_x, batch_y) # (batch size, output dim, num_rhs_tokens), (batch size, num_rhs_tokens)
    # TODO : only cross entropy work for the moment
    loss = criterion(y_hat_rhs, y_rhs)
    return loss, y_hat_rhs

def get_accuracy(y_hat: Tensor, y: Tensor, reduction = "mean") -> Tensor:
    """
    Takes the most likely solution predicted for each equation and
    calculates the frac of equations in the batch for which these answers were correct

    :param y_hat (batch size, output dim, num_rhs_tokens): The softmax tensor output of the transformer
    :param y (batch size, num_rhs_tokens): A tensor of the token ids for the correct answers to each equation in the batch
    :returns: the fraction of equations correctly answered
    """
    # find max prediction from output
    y_hat = torch.max(y_hat, dim=-2).indices  # (batch size, num_rhs_tokens)
    row_accuracy = torch.min((y_hat == y), dim=-1).values  # (batch size,)
    if reduction == "mean": return row_accuracy.mean().item() # *100
    return row_accuracy.sum().item() # *100

@torch.no_grad()
def eval_model(model, loader, criterion, device, threshod=None):
    model.eval()
    
    acc = 0
    loss = 0
    n = 0
    all_corrects = [] # TODO
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        y_hat_rhs, y_rhs = model(batch_x, batch_y) # (batch size, output dim, num_rhs_tokens), (batch size, num_rhs_tokens)
        n += batch_x.shape[0]
        loss += criterion(y_hat_rhs, y_rhs).item() * batch_x.shape[0]
        acc += get_accuracy(y_hat_rhs, y_rhs, reduction = "sum")
    #return loss / n, acc / n, all_corrects
    return {"loss" : loss / n, "accuracy": acc / n}, all_corrects