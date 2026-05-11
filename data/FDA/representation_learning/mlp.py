import torch

@torch.no_grad()
def get_features_per_tokens_internal(model, X, layer, layer_key=None, batch_size: int = 2**13, split_concat: bool = False):
    """
    Position-conditioned average activations at `layer_key`.

    Inputs:
      model: your Multilinear_Encoder_Decoder (on device; .eval() recommended)
      X: (N, 2, q) one-hot pairs
      layer: integer index of layer to use if layer_key is None
      layer_key: a key from model.get_activations(x), e.g. 'encoder', 'readout.0', 'readout.1', ..., 'fc'
      batch_size: minibatch size for the forward pass
      split_concat: if True AND layer_key=='encoder' AND aggregation_mode=='concat',
                    return per-position halves of the concatenated encoder vector.

    Returns:
      matrix: (q, 2, D_layer_or_half)   # see split_concat note
      counts: (q, 2)  occurrence counts per token & position
    """
    dev = next(model.parameters()).device
    N, two, q = X.shape
    assert two == 2, "Expected pairs (N, 2, q)"

    # token ids at each position (from one-hot)
    tok0 = X[:, 0, :].argmax(dim=1).to(dev)  # (N,)
    tok1 = X[:, 1, :].argmax(dim=1).to(dev)  # (N,)

    # probe to get D and check available keys
    probe = X[:2].to(dev).float()
    probe_acts = model.get_activations(probe)
    # print("Available activation keys:", list(probe_acts.keys()))
    keys_available = list(probe_acts.keys())
    if layer_key is None:
        assert layer < len(keys_available), f"Invalid layer '{layer}'. Available layer values: {len(keys_available)}"
        layer_key = keys_available[layer]
    else :
        assert layer_key in keys_available, f"Invalid layer_key '{layer_key}'. Available layer_key values: {keys_available}"

    D = probe_acts[layer_key].shape[1]

    # accumulators
    sums0 = torch.zeros(q, D, device=dev)
    sums1 = torch.zeros(q, D, device=dev)
    cnt0  = torch.zeros(q, device=dev)
    cnt1  = torch.zeros(q, device=dev)

    # collect activations in batches
    for s in range(0, N, batch_size):
        Xb = X[s:s+batch_size].to(dev).float()                 # (B, 2, q)
        Yb = model.get_activations(Xb)[layer_key].detach()         # (B, D)
        bsz = Yb.size(0)
        i0 = tok0[s:s+bsz]
        i1 = tok1[s:s+bsz]

        sums0.index_add_(0, i0, Yb)
        sums1.index_add_(0, i1, Yb)
        cnt0.index_add_(0, i0, torch.ones_like(i0, dtype=Yb.dtype))
        cnt1.index_add_(0, i1, torch.ones_like(i1, dtype=Yb.dtype))

    mean0 = sums0 / cnt0.clamp_min(1).unsqueeze(1)
    mean1 = sums1 / cnt1.clamp_min(1).unsqueeze(1)
    counts = torch.stack([cnt0, cnt1], dim=1).long()

    # Optional: for encoder with concat aggregation, split halves to mimic per-position views
    if split_concat and layer_key == "encoder" and getattr(model, "aggregation_mode", "") == "concat":
        d_half = D // 2
        mat = torch.empty(q, 2, d_half, device=dev)
        mat[:, 0, :] = mean0[:, :d_half]   # part corresponding to position 0
        mat[:, 1, :] = mean1[:, d_half:]   # part corresponding to position 1
    else:
        mat = torch.stack([mean0, mean1], dim=1)  # (q, 2, D)

    return mat.cpu(), counts.cpu()

@torch.no_grad()
def get_features_per_tokens(model, X, layer, layer_key=None, batch_size=2**13, split_concat=False):
    if layer==-1:
        # Embedding layer
        E = model.get_encoders(aggregate=False).detach().cpu() # (q, 2, d)
        all_F_left, all_F_right = E[:, 0, :], E[:, 1, :] # (q, d), (q, d)
    else:
        matrix_pos, _ = get_features_per_tokens_internal(model, X, layer, layer_key, batch_size, split_concat) # (q, 2, m_1^2)
        all_F_left = matrix_pos[:, 0, :] # (q, m_1^2)
        all_F_right = matrix_pos[:, 1, :] # (q, m_1^2)

    all_F = model.fc.weight.detach().cpu() # (q, m^2)

    return all_F_left, all_F_right, all_F # (q, m_1^2), (q, m_1^2), (q, m^2)

