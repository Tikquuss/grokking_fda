import torch
import torch.nn as nn

class GPTModel(nn.Module):
    """
    Transformer
    """
    def __init__(self, backbone, eq_token_index, eq_position=None, alpha=1.0, beta=1.0):
        """
        """
        super().__init__()

        self.backbone = backbone
        self.eq_token_index = eq_token_index
        self.eq_position = eq_position 
        self.alpha = alpha
        self.beta = beta
        
    def get_representation(self, text) :
        """
        text : (batch_size, sent_length)
        """
        # NOTE : hidden_states[-1] = decoded

        # _, hidden_states, _, _ =  self.backbone(text) # (n_layers+1) * (batch_size, sent_length, emb_dim)
        # TODO : sum?
        # h = hidden_states[-1][:, -1, :] # (batch_size, emb_dim)

        decoded, *_ =  self.backbone(text) # (batch_size, sent_length, emb_dim)
        # TODO : sum?
        h = decoded[:, -1, :] # (batch_size, emb_dim)

        return self.alpha * h
        
    def forward(self, batch_x, batch_y=None, activation=False):
        """
        batch_x, batch_y : (batch_size, sent_length)
        """
        y_hat, hidden_states, *_ = self.backbone(batch_x) # (batch size, seq length, output dim)
        # hidden_states : (n_layers + 1) x (batch_size, seq_length, hidden_dim) 
        # print(len(hidden_states), hidden_states[-1].shape)
        y_hat = self.beta * y_hat # (batch size, seq length, output dim)

        ############## TODO
        if activation : 
            logits = y_hat[:,-1,:] # (batch size, n_class)
            h = hidden_states[-1][:, -1, :] # (batch size, emb dim)
            return logits, h
        ############## TODO

        y_hat = y_hat.transpose(-2, -1)  # (batch size, output dim, seq length)
        # Note: each sample must have exactly one '=' and all of them must have it in the same position.
        if self.eq_position is not None:
            eq_position = self.eq_position
        else:
            # find the position of the EQ_TOKEN in the first sample
            eq_position_t = torch.nonzero(batch_y[0, :] == self.eq_token_index, as_tuple=False)
            eq_position = int(eq_position_t.squeeze())
        # only calculate loss/accuracy on right hand side of the equation
        y_rhs = batch_y[..., eq_position + 1 :] # (batch size, num_rhs_tokens)
        y_hat_rhs = y_hat[..., eq_position + 1 :] # (batch size, output dim, num_rhs_tokens)
        #x_lhs = batch_x[..., : eq_position + 1] # (batch size, ...)

        return y_hat_rhs, y_rhs

## TODO : LSTM/RNN/CNN like model


########################################################################################
########################################################################################

if __name__ == "__main__":

    vocab_size, embedding_dim, hidden_dim, output_dim = 10, 8, 32, 6 
    num_layers = 2
    widths_readout = [] 

    eq_token_index = 0
    batch_size, sentence_length = 4, 5
    text = torch.randint(low=1, high=vocab_size, size=(batch_size, sentence_length+1)) # (batch_size, sentence_length)
    text[:, -2] = eq_token_index # set the second last token to be the EQ_TOKEN
    # y is x shifted by one position to the right
    batch_x = text[:, :-1] # (batch_size, sentence_length)
    batch_y = text[:, 1:]  # (batch_size, sentence_length)


    from transformer import Transformer
    from lstm import LSTMLM

    backbone = Transformer(
            n_layers=num_layers, n_heads=2, d_model=hidden_dim, multiplier=4,
            dropout=0.1, max_context_len=20, vocab_len=vocab_size, output_dim=output_dim, non_linearity="relu", bias_classifier=True).float()
        
    backbone = LSTMLM(
        vocabulary_size = vocab_size, embedding_size = embedding_dim, hidden_size = hidden_dim, num_layers=num_layers, 
        dropout = 0.0, padding_index = None, bias_lstm=True, bias_classifier = True, share_embeddings = False
    )

    
    model = GPTModel(backbone, eq_token_index, alpha=1.0, beta=1.0)
    
    # print(model)

    #y_hat_rhs, y_rhs = model(batch_x, activation=True)
    y_hat_rhs, y_rhs = model(batch_x, batch_y)
    print(y_hat_rhs.shape, y_rhs.shape)

    with torch.no_grad():
        y_hat, hidden_states, *_ =  model.backbone(batch_x) # (n_layers + 1) x (batch_size, seq_length, hidden_dim) 
    
    layer=0
    print(hidden_states[layer].shape)