import torch
import torch.nn as nn
import numpy as np

@torch.no_grad()
def lstm_per_layer_outputs(stacked_lstm: nn.LSTM, x):
    """
    x: (N, T, Din) if batch_first=True
    Returns:
      layer_outputs: (L, N, T, D_out) where D_out = hidden_size * num_directions
      final_h:      (L, num_directions, N, H)
      final_c:      (L, num_directions, N, H)
    """
    assert stacked_lstm.batch_first, "Assumes batch_first=True for brevity."

    L = stacked_lstm.num_layers
    nd = 2 if stacked_lstm.bidirectional else 1
    H  = stacked_lstm.hidden_size

    current = x
    layer_outputs = []
    Hs, Cs = [], []

    for l in range(L):
        # Build a single-layer LSTM with the same settings
        one = nn.LSTM(
            input_size=current.size(-1),
            hidden_size=H,
            num_layers=1,
            batch_first=True,
            bidirectional=stacked_lstm.bidirectional,
            dropout=0.0,           # PyTorch applies dropout *between* layers; we’re doing layer-by-layer
            proj_size=stacked_lstm.proj_size if hasattr(stacked_lstm, "proj_size") else 0
        ).to(x.device)

        # Copy the parameters from the stacked LSTM’s layer l into this 1-layer LSTM
        for name, p in one.named_parameters():
            name_in_stacked = name.replace("_l0", f"_l{l}")
            p.copy_(getattr(stacked_lstm, name_in_stacked).data)

        out_l, (h_l, c_l) = one(current)   # out_l: (N, T, nd*H)
        layer_outputs.append(out_l)
        # h_l, c_l: (num_layers(=1)*nd, N, H) -> reshape to (nd, N, H)
        Hs.append(h_l.view(nd, x.size(0), H))
        Cs.append(c_l.view(nd, x.size(0), H))

        # Feed next layer
        current = out_l

    layer_outputs = torch.stack(layer_outputs, dim=0)  # (L, N, T, nd*H)
    final_h = torch.stack(Hs, dim=0)                   # (L, nd, N, H)
    final_c = torch.stack(Cs, dim=0)                   # (L, nd, N, H)
    return layer_outputs, final_h, final_c

@torch.no_grad()
def get_features_per_tokens_internal(model, X, q, non_special_tokens_positions, layer):
    """
    Build a (q, 2, d) matrix of position-specific token reps from the LSTM.

    Args:
        model: your trained model with .embedding (q_full, d) and .rnn (LSTM)
        X_one_hot: LongTensor of shape (N, T) with token indices in the *reduced* space [0..q-1]
                     (these are your X_train_processed / X_test_processed concatenated)
        q: number of algebra tokens (excludes the operator): q = p**n
        operator_id_full: index of the operator in the *full* vocab (0..q_full-1)
        device: "cpu" or "cuda"

    Returns:
        matrix_pos: (q, 2, d) tensor. matrix_pos[a, 0] is rep of token a at position 0,
                                  matrix_pos[a, 1] is rep at position 1.
    """

    device=X.device
    model = model.to(device).eval()
    embedding = model.embedding
    lstm = model.rnn

    # Run through embedding + LSTM to get per-time-step outputs
    Z = embedding(X) # (N, T, d)
    if layer==0:
        out = Z[:, non_special_tokens_positions, :] # (N, 2, d)
    else:
        
        #_, (outs_all, _) = lstm(Z) # (batch_size, seq_len, hidden_size), (num_layers + 1) x (N, T, hidden_size) x 2
        #out = outs_all[layer][:, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

        layer = layer - 1
        outs_all, *_ = lstm_per_layer_outputs(lstm, Z) # (num_layers, N, T, hidden_size * num_directions), 2 x (num_layers, num_directions, N, hidden_size)
        out = outs_all[layer, :, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

    reps_pos0, reps_pos1 = out[:, 0, :], out[:, 1, :]  # (N, hidden_size * num_directions) rep when token is at pos 0 and 1

    # For each token a in reduced space, gather and average reps when it appears at pos 0/1
    d = reps_pos0.shape[1]
    matrix_pos = torch.zeros(q, 2, d, device=device)
    counts = torch.zeros(q, 2, dtype=torch.long, device=device)

    # reduced token ids per position
    X_pairs_idx = X[:,non_special_tokens_positions] # (N,2)
    tok_pos0 = X_pairs_idx[:, 0]
    tok_pos1 = X_pairs_idx[:, 1]

    for a in range(q):
        mask0 = (tok_pos0 == a)
        mask1 = (tok_pos1 == a)
        if mask0.any():
            matrix_pos[a, 0] = reps_pos0[mask0].mean(dim=0)
            counts[a, 0] = mask0.sum()
        if mask1.any():
            matrix_pos[a, 1] = reps_pos1[mask1].mean(dim=0)
            counts[a, 1] = mask1.sum()

    # Backfill any missing side (rare but possible) by probing with operator as the "other" token
    missing0 = (counts[:, 0] == 0).nonzero(as_tuple=False).flatten()
    missing1 = (counts[:, 1] == 0).nonzero(as_tuple=False).flatten()

    # TODO
    operator_id_full = None
    
    # Map reduced indices [0..q-1] back to full vocab indices [0..q_full-1]
    # skipping operator_id_full
    def to_full(idx_reduced):
        # idx_reduced: LongTensor
        add = (idx_reduced >= operator_id_full).long()
        return idx_reduced + add
    
    #print("len(missing0) > 0 or len(missing1) > 0", len(missing0) > 0 or len(missing1) > 0)
    if len(missing0) > 0 or len(missing1) > 0:
        # Build synthetic sequences with operator as the other position
        # For a at pos 0: [a_full, operator]; for pos 1: [operator, a_full]
        a_red = torch.arange(q, device=device)
        a_full = to_full(a_red)

        operator_id = operator_id_full
        if len(missing0) > 0:
            seq0 = torch.stack([a_full[missing0], torch.full_like(a_full[missing0], operator_id_full)], dim=1)


            z0 = embedding(seq0) # (N, T, d)
            if layer==0:
                out0 = z0[:, non_special_tokens_positions, :] # (N, 2, d)
            else:
                #_, (outs_all, _) = lstm(z1) # (batch_size, seq_len, hidden_size), (num_layers + 1) x (N, T, hidden_size) x 2
                #out0 = outs_all[layer][:, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

                outs_all, *_ = lstm_per_layer_outputs(lstm, z0) # (num_layers, N, T, hidden_size * num_directions), 2 x (num_layers, num_directions, N, hidden_size)
                out0 = outs_all[layer, :, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

            matrix_pos[missing0, 0] = out0[:, 0, :]  # take rep at position 0
            counts[missing0, 0] = 1

        if len(missing1) > 0:
            seq1 = torch.stack([torch.full_like(a_full[missing1], operator_id_full), a_full[missing1]], dim=1)
            z1 = embedding(seq1) # (N, T, d)
            if layer==0:
                out1 = z1[:, non_special_tokens_positions, :] # (N, 2, d)
            else:
                #_, (outs_all, _) = lstm(z1) # (batch_size, seq_len, hidden_size), (num_layers + 1) x (N, T, hidden_size) x 2
                #out1 = outs_all[layer][:, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

                outs_all, *_ = lstm_per_layer_outputs(lstm, z1) # (num_layers, N, T, hidden_size * num_directions), 2 x (num_layers, num_directions, N, hidden_size)
                out1 = outs_all[layer, :, non_special_tokens_positions, :] # (N, 2, hidden_size * num_directions)

            matrix_pos[missing1, 1] = out1[:, 1, :]
            counts[missing1, 1] = 1

    return matrix_pos.cpu()


@torch.no_grad()
def get_features_per_tokens(model, X, layer, q, special_tokends_ids, non_special_tokens_positions):
    if layer==-1:
        # Embedding layer
        E = model.embedding.weight.detach().detach().cpu() # (q+?, d)
        # remove special tokens from embedding and keep only others tokens to have tensor of shape (q, d)
        E = torch.stack([E[i] for i in range(E.shape[0]) if i not in special_tokends_ids], dim=0) # (q, d)
        all_F_left, all_F_right = E+0, E+0
    else:
        matrix_pos = get_features_per_tokens_internal(model, X, q, non_special_tokens_positions, layer=layer) # (q, 2, m_1^2)
        all_F_left = matrix_pos[:, 0, :] # (q, m_1^2)
        all_F_right = matrix_pos[:, 1, :] # (q, m_1^2)

    all_F = model.fc.weight.detach().cpu() # (q, m^2)

    return all_F_left, all_F_right, all_F # (q, m_1^2), (q, m_1^2), (q, m^2)


