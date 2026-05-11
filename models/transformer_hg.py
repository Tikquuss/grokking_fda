import torch
from torch import Tensor
import torch.nn as nn

from transformers import GPT2Model, GPT2Config

import numpy as np
from typing import Tuple, List, Dict, Union

# import os, sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.transformer import Embedding, Linear

########################################################################################
########################################################################################

class Embedding_with_Position(nn.Module):
    def __init__(self, vocab_len: int, d_model: int, max_context_len: int = 1024, weight_noise: float = 0.0, padding_idx: int = None) -> None:
        """
        """
        super().__init__()
        self.embedding = Embedding(vocab_len, d_model, weight_noise=weight_noise, padding_idx=padding_idx)
        self.register_buffer(
            "position_encoding", self._position_encoding(max_context_len, d_model)
        )

    @classmethod
    def _position_encoding(cls, context_len: int, d_model: int) -> Tensor:
        rows = [
            torch.tensor(
                [
                    np.sin(pos / (10000 ** (i / d_model)))
                    if i % 2 == 0
                    else np.cos(pos / (10000 ** ((i - 1) / d_model)))
                    for i in range(d_model)
                ]
            )
            for pos in range(context_len)
        ]
        stack = torch.stack(rows, dim=1)

        return stack.T  # type: ignore
    
    def forward(self, indices: Tensor) -> Tensor:
        """
        indices : (batch_size, sentence_length)
        """
        context_length = indices.shape[-1]
        pe = self.position_encoding[:context_length, :] # (batch_size, sentence_length, embedding_dimension)
        embedded = self.embedding(indices) # (batch_size, sentence_length, embedding_dimension)
        return pe + embedded  # (batch_size, sentence_length, embedding_dimension)

########################################################################################
########################################################################################

class Transformer(nn.Module):
    def __init__(
        self,
        n_layers: int = 4,
        n_heads: int = 4,
        d_model: int = 256,
        multiplier: int = 4,
        dropout: float = 0.1,
        max_context_len: int = 1024,
        vocab_len: int = 2000,
        output_dim: int = None,
        non_linearity: str = "relu",
        weight_noise: float = 0.0,
        pad_idx:int=None,
        bias_classifier:bool=True
    ) -> None:
        super().__init__()

        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_model = d_model
        self.dropout = dropout
        self.max_context_len = max_context_len
        self.non_linearity = non_linearity
        self.vocab_len = vocab_len

        # #self.embedding = Embedding(vocab_len, d_model, weight_noise=weight_noise, padding_idx=pad_idx)  
        # self.embedding = Embedding_with_Position(vocab_len, d_model, max_context_len=max_context_len, weight_noise=weight_noise, padding_idx=pad_idx)
        # self.register_buffer("self_attn_mask", self.make_mask(max_context_len))

        dropout = 0
        configuration = GPT2Config(
            # Vocabulary size of the GPT-2 model. 
            # Defines the number of different tokens that can be represented by the inputs_ids passed when calling GPT2Model or TFGPT2Model.
            vocab_size=vocab_len, 
            # The maximum sequence length that this model might ever be used with. Typically set this to something large just in case.
            n_positions=max_context_len,
            n_embd=d_model, # Dimensionality of the embeddings and hidden states.
            n_layer=n_layers, # Number of hidden layers in the Transformer encoder.
            n_head=n_heads, # Number of attention heads for each attention layer in the Transformer encoder.
            # Dimensionality of the inner feed-forward layers. None will set it to 4 times n_embd
            n_inner = d_model * multiplier if multiplier > 0 else None,
            # Activation function, to be selected in the list ["relu", "silu", "gelu", "tanh", "gelu_new"].
            activation_function = non_linearity,
            resid_pdrop = dropout, # The dropout probability for all fully connected layers in the embeddings, encoder, and pooler.
            embd_pdrop = dropout, # The dropout ratio for the embeddings.
            attn_pdrop = dropout, # The dropout ratio for the attention.
            layer_norm_epsilon = 1e-05, #  The epsilon to use in the layer normalization layers.
            initializer_range = 0.02, # The standard deviation of the truncated_normal_initializer for initializing all weight matrices.
            summary_type = 'cls_index', # Argument used when doing sequence summary, used in the models GPT2DoubleHeadsModel and TFGPT2DoubleHeadsModel.
            summary_use_proj = True,
            summary_activation = None,
            summary_proj_to_labels = True,
            summary_first_dropout = 0.1,
            scale_attn_weights = True,
            use_cache = True,
            bos_token_id = 50256,
            eos_token_id = 50256,
            scale_attn_by_inverse_layer_idx = False,
            reorder_and_upcast_attn = False
        )

        self.decoder = GPT2Model(configuration)
        self.embedding = self.decoder.wte  # Token embeddings

        if output_dim is None : output_dim = vocab_len
        self.fc = Linear(d_model, output_dim, bias=bias_classifier, weight_noise=weight_noise)

    # @staticmethod
    # def make_mask(context_len: int) -> Tensor:
    #     return torch.ones([context_len, context_len]).tril()
    
    def tokens_to_embeddings(self, indices: Tensor) -> Tensor:
        """
        Turn token indices into GPT-2-style input embeddings.

        Args:
            indices: LongTensor of shape (batch_size, seq_len)

        Returns:
            Tensor of shape (batch_size, seq_len, d_model)
        """
        # Safety checks
        assert indices.dim() == 2, f"indices must be (B, T), got {tuple(indices.shape)}"
        _, T = indices.shape
        # assert T <= self.decoder.wpe.num_embeddings, (
        #     f"Sequence length {T} exceeds configured n_positions={self.decoder.wpe.num_embeddings}."
        # )
        # Create position ids
        position_ids = torch.arange(T, device=indices.device).unsqueeze(0)  # (1, T)
        # Token embeddings + position embeddings
        return self.decoder.wte(indices) + self.decoder.wpe(position_ids)  # (B, T, d_model) + (1, T, d_model) -> (B, T, d_model)

    def embeddings_to_representation(
        self,
        x: Tensor,
        pos: int = None,
        save_activations: bool = False,
    ) -> Tuple[Tensor, Union[List[Tensor], None], Union[List[Tensor], None]]:
        """
        Run embeddings through GPT-2 and project to outputs.

        Args:
            x:   FloatTensor of shape (batch_size, seq_len, d_model)
            pos: If not None, return predictions for this token position only
            save_activations: If True, also return hidden_states and attentions

        Returns:
            y_hat:          (B, seq_len, output_dim) if pos is None
                           (B, output_dim)          if pos is not None
            hidden_states:  list(Tensor) | None
            attentions:     list(Tensor) | None
        """
        assert x.dim() == 3, f"x must be (B, T, d_model), got {tuple(x.shape)}"

        """
        past_key_values: typing.Union[tuple[tuple[torch.Tensor]], transformers.cache_utils.Cache, NoneType] = Nonecache_position: typing.Optional[torch.LongTensor] = Noneattention_mask: typing.Optional[torch.FloatTensor] = Nonetoken_type_ids: typing.Optional[torch.LongTensor] = Noneposition_ids: typing.Optional[torch.LongTensor] = Nonehead_mask: typing.Optional[torch.FloatTensor] = Noneinputs_embeds: typing.Optional[torch.FloatTensor] = Noneencoder_hidden_states: typing.Optional[torch.Tensor] = Noneencoder_attention_mask: typing.Optional[torch.FloatTensor] = Noneuse_cache: typing.Optional[bool] = Noneoutput_attentions: typing.Optional[bool] = Noneoutput_hidden_states: typing.Optional[bool] = Nonereturn_dict: typing.Optional[bool] = None**kwargs ) → transformers.modeling_outputs.BaseModelOutputWithPastAndCrossAttentions or tuple(torch.FloatTensor)
        """

        # Ask HF to give us the extras only when requested
        out = self.decoder(
            input_ids=None,  #  Indices of input sequence tokens in the vocabulary (we are not using input_ids)
            # Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention blocks) 
            # that can be used to speed up sequential decoding
            past_key_values=None,  # No past key values for now
            # Segment token indices to indicate first and second portions of the inputs. Indices are selected in [0, 1]
            token_type_ids=None,  # No token type ids for now
            # Position IDs to compute the positional embeddings from the input sequence itself.
            # Indices of positions of each input sequence tokens in the position embeddings. 
            # Selected in the range [0, config.n_positions - 1].
            position_ids=None,  # No position ids for now
    
            inputs_embeds=x,  # <-- disables wte/wpe inside GPT-2
            use_cache=False,   # cache not needed here
            output_hidden_states=save_activations,
            output_attentions=save_activations,
            return_dict=True,
        )

        decoded = out.last_hidden_state  # (B, T, d_model)

        # Optional single-position selection
        if pos is not None:
            # allow negative indexing like Python lists
            decoded = decoded[:, pos, :]  # (B, d_model)

        # Classification/projection head
        y_hat = self.fc(decoded)  # (B, T, output_dim) or (B, output_dim)

        # hidden_states[i][b, t, d_model] = hidden state for layer i, batch b, token position t
        # i=0 is the input embeddings, i=1 is the first layer, etc.
        hidden_states = out.hidden_states if save_activations else None # (n_layers + 1) x (batch_size, seq_length, d_model)
        # out.attentions[i][b, h, q, k] = attention weight for head h in layer i, query position q, key position k
        attentions    = out.attentions    if save_activations else None # n_layers x (batch_size, n_heads, seq_length, seq_length)
        values       = []  # values are not returned by GPT2Model

        # # Check if the first hidden state matches the input embeddings
        # T = x.size(1)
        # pos = torch.arange(T, device=x.device).unsqueeze(0)
        # A = x + self.decoder.wpe(pos) # expected input embeddings
        # B = out.hidden_states[0] # (batch_size, seq_length, d_model)
        # print("max|diff| =", (A - B).abs().max().item())  # should be ~0 in eval
        # print(A[0, 0, 0], B[0, 0, 0])  # Print the first element of the first batch and first token

        return y_hat, hidden_states, attentions, values

    def forward(
        self,
        x: Tensor,
        pos: int = None,
        save_activations: bool = False,
    ) -> Tuple[Tensor, Union[List[Tensor], None], Union[List[Tensor], None]]:
        """
        Complete forward pass: indices -> embeddings -> transformer -> predictions.

        Args:
            x:  LongTensor token indices of shape (batch_size, seq_len)
            pos, save_activations: see embeddings_to_representation

        Returns:
            (y_hat, hidden_states, attentions) as documented above
        """
        embeds = self.tokens_to_embeddings(x)  # (B, T, d_model)
        return self.embeddings_to_representation(
            embeds, pos=pos, save_activations=save_activations
        )

########################################################################################
########################################################################################

if __name__ == "__main__":

    vocab_size, embedding_dim, hidden_dim, output_dim = 10, 8, 7, 6 

    model = Transformer(
            n_layers=3, n_heads=2, d_model=128, multiplier=4,
            dropout=0.1, max_context_len=20, vocab_len=vocab_size, output_dim=output_dim, non_linearity="relu", bias_classifier=True).float()
    model.eval()  # Set to evaluation mode to disable dropout
    #print(model)

    batch_size, sentence_length = 10, 7
    text = torch.randint(low=0, high=vocab_size, size=(batch_size, sentence_length)) # (batch_size, sentence_length)
    y_hat, hidden_states, attentions, _ = model(text, save_activations=True) # (batch_size, sent_length, output_dim)
    print(y_hat.shape, len(hidden_states), hidden_states[0].shape, len(attentions), attentions[0].shape)

    # with torch.no_grad():
    #     token_only = model.tokens_to_embeddings(text)  # wte only
    #     T = text.size(1)
    #     pos = torch.arange(T, device=text.device).unsqueeze(0)
    #     expected = token_only + model.decoder.wpe(pos)

    #     # Run the model to get the hidden states
    #     out = model.decoder(inputs_embeds=token_only, output_hidden_states=True, return_dict=True)
    #     hs0 = out.hidden_states[0]  # = drop( wte + wpe )

    #     # Now compare hs0 with token_only + model.decoder.wpe(arange(T))
    #     print("max|diff| =", (hs0 - expected).abs().max().item())  # should be ~0 in eval
    #     print(hs0[0, 0, 0], expected[0, 0, 0])  # Print the first element of the first batch and first token

"""
False
torch.Size([10, 7, 6]) 4 torch.Size([10, 7, 128]) 3 torch.Size([10, 2, 7, 7])
"""

# """
# PS D:\DATA\MILA\UdeM\Cours\Grokking\grokking> & D:/anaconda3/python.exe D:\DATA\MILA\UdeM\Cours\Grokking\grokking\models\transformer_hg.py
# Transformer(
#   (decoder): GPT2Model(
#     (wte): Embedding(10, 128)
#     (wpe): Embedding(20, 128)
#     (drop): Dropout(p=0.1, inplace=False)
#     (h): ModuleList(
#       (0): GPT2Block(
#         (ln_1): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
#         (attn): GPT2Attention(
#           (c_attn): Conv1D()
#           (c_proj): Conv1D()
#           (attn_dropout): Dropout(p=0.1, inplace=False)
#           (resid_dropout): Dropout(p=0.1, inplace=False)
#         )
#         (ln_2): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
#         (mlp): GPT2MLP(
#           (c_fc): Conv1D()
#           (c_proj): Conv1D()
#           (act): ReLU()
#           (dropout): Dropout(p=0.1, inplace=False)
#         )
#       )
#     )
#     (ln_f): LayerNorm((128,), eps=1e-05, elementwise_affine=True)
#   )
#   (fc): Linear(in_features=128, out_features=6, bias=True)
# )
# torch.Size([4, 5, 6])
# """

# Help me with the Transformer class. Mainly, the methods tokens_to_embeddings and embeddings_to_representation. 
# The tokens_to_embeddings method should convert token indices to embeddings, while the embeddings_to_representation method should 
# process these embeddings through the transformer model and return the output predictions along with any hidden states or attention values. 

# The forward method should combine these functionalities to provide a complete forward pass through the model.