import torch

########################################################################################
########################################################################################

def get_get_loss(lambda_vq):
    def get_loss(model, batch_x, batch_y, criterion) :
        model.train()
        scores, loss_vq = model(batch_x)

        batch_y = batch_y.squeeze()
        scores = scores.squeeze()

        # # Reshape batch_y to (batch_size, 1) if it's (batch_size,)
        # if batch_y.dim() == 1:
        #     batch_y = batch_y.unsqueeze(1) # (batch_size, _)
        # # Ensure scores also have the same shape as batch_y
        # if scores.shape != batch_y.shape:
        #     scores = scores.view_as(batch_y) # (batch_size, _)

        loss = criterion(scores, batch_y)

        if lambda_vq is not None : 
            loss = loss + lambda_vq * loss_vq
        return loss, scores

    return get_loss
    
########################################################################################
########################################################################################

@torch.no_grad()
def eval_model_classification(model, loader, criterion, device, threshod=None):
    model.eval()

    acc = 0
    loss = 0
    loss_vq = 0
    n = 0
    all_corrects = []
    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        scores, loss_vq_batch = model(batch_x)
        scores = scores.squeeze()
        #print(scores.shape, batch_y.max())
        n += batch_x.shape[0]
        loss += criterion(scores, batch_y).item() * batch_x.shape[0]
        _, preds = scores.max(1)
        corrects = (preds == batch_y).int()
        acc += corrects.sum().item()
        all_corrects.append(corrects.cpu()) # (bs,)

        loss_vq += loss_vq_batch.item() * batch_x.shape[0]

    all_corrects = torch.cat(all_corrects) # (N,)
    return {"loss" : loss / n, "accuracy": acc / n, "loss_vq": loss_vq / n}, all_corrects


