import torch
import numpy as np

@torch.no_grad()
def get_features_per_tokens_internal(model, X, layer, q, non_special_tokens_positions):
    """
    Build a (q, 2, d) matrix of position-specific token reps from the LSTM.

    Args:
        model: your trained model with .embedding (q_full, d) and .rnn (LSTM)
        X_pairs_idx: LongTensor of shape (N, 2) with token indices in the *reduced* space [0..q-1]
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
    #embedding  = model.backbone.embedding
    #backbone = model.backbone

    # # Run through embedding + backbone to get per-time-step outputs
    _, hidden_states, *_ =  model.backbone(X) # (n_layers + 1) x (N, T, output dim)
    hidden_states = hidden_states[layer][:, non_special_tokens_positions] # (N, 3, output dim)
    reps_pos0, reps_pos1, reps_pos3 = hidden_states[:, 0, :], hidden_states[:, 1, :], hidden_states[:, 2, :]  # (N, d) rep when token is at pos 0 and 1

    # For each token a in reduced space, gather and average reps when it appears at pos 0/1
    d = reps_pos0.shape[1]
    n_non_special_tokens = len(non_special_tokens_positions)
    matrix_pos = torch.zeros(q,  n_non_special_tokens, d, device=device)
    counts = torch.zeros(q,  n_non_special_tokens, dtype=torch.long, device=device)

    # reduced token ids per position
    X_pairs_idx = X[:,non_special_tokens_positions] # (N,3)
    tok_pos0 = X_pairs_idx[:, 0]
    tok_pos1 = X_pairs_idx[:, 1]
    tok_pos3 = X_pairs_idx[:, 2]

    for a in range(q):
        mask0 = (tok_pos0 == a)
        mask1 = (tok_pos1 == a)
        mask3 = (tok_pos3 == a)
        if mask0.any():
            matrix_pos[a, 0] = reps_pos0[mask0].mean(dim=0)
            counts[a, 0] = mask0.sum()
        if mask1.any():
            matrix_pos[a, 1] = reps_pos1[mask1].mean(dim=0)
            counts[a, 1] = mask1.sum()
        if mask3.any():
            matrix_pos[a, 2] = reps_pos3[mask3].mean(dim=0)
            counts[a, 2] = mask3.sum()

    # Backfill any missing side (rare but possible) by probing with operator as the "other" token
    missing0 = (counts[:, 0] == 0).nonzero(as_tuple=False).flatten()
    missing1 = (counts[:, 1] == 0).nonzero(as_tuple=False).flatten()
    missing3 = (counts[:, 2] == 0).nonzero(as_tuple=False).flatten()

    # print("len(missing0) > 0 or len(missing1) > 0", len(missing0) > 0 or len(missing1) > 0)
    # if len(missing0) > 0 or len(missing1) > 0 or len(missing3) > 0:
    #     # Build synthetic sequences with operator as the other position
    #     # For a at pos 0: [a_full, operator]; for pos 1: [operator, a_full]
    #     a_red = torch.arange(q, device=device)
    #     a_full = to_full(a_red)

    #     if len(missing0) > 0:
    #         seq0 = torch.stack([a_full[missing0], torch.full_like(a_full[missing0], operator_id_full)], dim=1)
    #         _, hidden_states, *_ =  model.backbone(seq0 ) # (n_layers + 1) x (N, T, output dim)
    #         hidden_states = hidden_states[layer][:, non_special_tokens_positions] # (N, 3, output dim)
    #         matrix_pos[missing0, 0] = hidden_states[:, 0, :]  # take rep at position 0
    #         counts[missing0, 0] = 1

    #     if len(missing1) > 0:
    #         seq1 = torch.stack([torch.full_like(a_full[missing1], operator_id_full), a_full[missing1]], dim=1)
    #         _, hidden_states, *_ =  model.backbone(seq1 ) # (n_layers + 1) x (N, T, output dim)
    #         hidden_states = hidden_states[layer][:, non_special_tokens_positions] # (N, 3, output dim)
    #         matrix_pos[missing1, 1] = hidden_states[:, 1, :]
    #         counts[missing1, 1] = 1

    #     if len(missing3) > 0:
    #         seq3 = torch.stack([torch.full_like(a_full[missing3], operator_id_full), a_full[missing3]], dim=1)
    #         _, hidden_states, *_ =  model.backbone(seq1 ) # (n_layers + 1) x (N, T, output dim)
    #         hidden_states = hidden_states[layer][:, non_special_tokens_positions] # (N, 3, output dim)
    #         matrix_pos[missing3, 2] = hidden_states[:, 2, :]

    return matrix_pos.cpu()#, counts.cpu()


@torch.no_grad()
def get_features_per_tokens(model, X, layer, q, special_tokends_ids, non_special_tokens_positions):
    if layer==0:
        # Embedding layer
        E = model.backbone.embedding.weight.detach().detach().cpu() # (q+?, d)
        # remove special tokens from embedding and keep only others tokens to have tensor of shape (q, d)
        E = torch.stack([E[i] for i in range(E.shape[0]) if i not in special_tokends_ids], dim=0) # (q, d)
        all_F_left, all_F_right = E+0, E+0
    else:
        matrix_pos = get_features_per_tokens_internal(model, X, layer, q, non_special_tokens_positions) # (q, 2, m_1^2)
        all_F_left = matrix_pos[:, 0, :] # (q, m_1^2)
        all_F_right = matrix_pos[:, 1, :] # (q, m_1^2)

    # This contains the output representation for every token in the vocabulary.
    unembedding_matrix = model.backbone.fc.weight.detach().cpu() # Shape: (vocab_size, m^2)
    all_F = torch.stack([unembedding_matrix[i] for i in range(unembedding_matrix.shape[0]) if i not in special_tokends_ids], dim=0) # (q, m^2)

    return all_F_left, all_F_right, all_F # (q, m_1^2), (q, m_1^2), (q, m^2)