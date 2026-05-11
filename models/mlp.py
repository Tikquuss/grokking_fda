import torch
import torch.nn as nn
import numpy as np

import math

from typing import List, Dict, Tuple, Set, Optional, Union, Any
import itertools

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.utils import face_splitting_product, kron_batch

########################################################################################
########################### Number of parameters for MLP ###############################
########################################################################################

def get_num_parameters_mlp(widths, bias_last_layer=True):
    """
    Return the number of parameters of a multi-layer perceptron given 
    the widths [h_0, ..., h_L, h_{L+1}], with L the number of hidden layers
    """
    assert len(widths) > 1
    L = len(widths) - 1 # number of hidden layers
    if L==0: # 2 layers, linear model
        n_params = (widths[0] + bias_last_layer) * widths[1]
    else :
        n_params = 0
        for l in range(L-1): # 0, ..., L-2
            n_params += (widths[l] + 1) * widths[l+1]
        n_params += (widths[-2] + bias_last_layer) * widths[-1]
    return n_params
    
def get_hidden_dimension(q, C, L, p, bias_last_layer=True):
    """
    Return the number of hidden neuron of a multi-layer perceptron given :
    - the input dimension q
    - the output dimension C
    - the number of hidden layer L
    - and the number of parameter p  

    Let δ = 1 if bias_last_layer, 0 otherwise
    We need to find h such that (q+1)h + (L-1)(h+1)h + (h+δ)C = p, that is (L-1)h^2 + (q+L+C)h + δC - p = 0.
    If L = 1, then h = (p - δC) / (q+L+C).
    Assume  L > 1. The discriminant is Δ = (q+L+C)^2 - 4(L-1)(δC - p), and is positive since δC - p <= 0
    The optimal h is therefore h = ( -(q+L+C) + Δ^0.5 ) / 2(L-1) 
    """
    assert L > 0
    assert p >= get_lower_bound_n_params(q, C, L, bias_last_layer=bias_last_layer)
    if L == 1 : return (p - bias_last_layer*C) / (q+L+C)
    else : return ( -(q+L+C) + ((q+L+C)**2 - 4*(L-1)*(bias_last_layer*C - p))**0.5 ) / (2*(L-1)) 

def get_lower_bound_n_params(q, C, L, bias_last_layer=True):
    """
    Return the lower bound on the number paramater for a MLP to have a hidden dimension >= 1, with :
    - the input dimension q
    - the output dimension C
    - the number of hidden layer L

    Given p, we have 
        - If L = 1, h = (p - δC) / (q+L+C). 
            h>=1 implies p >= q + L + (1+δ)C
        - If L >= 1, h = ( -(q+L+C) + Δ^0.5 ) / 2(L-1) with Δ = (q+L+C)^2 - 4(L-1)(δC - p)
            h>=1 implies p >= q + 2L + (1+δ)C - 1
    """
    assert L > 0
    return ( q + L + (1+bias_last_layer)*C ) if L==1 else ( q + 2*L + (1+bias_last_layer)*C - 1 )

# if __name__ == "__main__":

#     q, h, C = 5, 10, 2
#     L = 3
#     widths = [q] + [h]*L + [C]
#     print(widths)
#     bias_last_layer=True
#     p = get_num_parameters_mlp(widths, bias_last_layer=bias_last_layer)

#     model = MLP(widths, bias_classifier=bias_last_layer)
#     p_true = sum([np.prod(p.size()) for p in model.parameters()])
#     print(p, p_true)
    
#     p = 12 + C # 2
#     h_opt = get_hidden_dimension(q, C, L, p, bias_last_layer=bias_last_layer)
#     print(h_opt)

########################################################################################
#### Linear classifier that calculates the exact distance to seperating hyperplanes ####
########################################################################################

class LinearClassifier(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, eps=1e-8):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.eps = eps

    def forward(self, x):
        """x : (batch_size, in_features)"""
        norm_W = self.weight.norm(dim=1).unsqueeze(0)  # (1, out_features)
        logits = super().forward(x) / (norm_W + self.eps)  # (batch_size, out_features)
        return logits

# class LinearClassifier(nn.Linear):
#     def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, eps=1e-12):
#         super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
#         self.eps = eps
#         self.norm_W = None  # Initialize norm_W
#         # Initialize norm_W based on the initial weight
#         self.update_norm_W()

#     def forward(self, x):
#         """x : (batch_size, in_features)"""
#         # Normalize logits using the precomputed norm_W
#         logits = super().forward(x) / (self.norm_W + self.eps)  # (batch_size, out_features)
#         return logits

#     def update_norm_W(self):
#         """Update the norm_W attribute based on the current weight."""
#         self.norm_W = self.weight.norm(dim=1).unsqueeze(0)  # (1, out_features)

#     def state_dict(self, *args, **kwargs):
#         """Ensure norm_W is updated before saving the state."""
#         self.update_norm_W()  # Update norm_W before saving state
#         return super().state_dict(*args, **kwargs)

#     def load_state_dict(self, state_dict, strict=True):
#         """Load the state and update norm_W."""
#         super().load_state_dict(state_dict, strict)
#         self.update_norm_W()  # Update norm_W after loading state

#     def _apply(self, fn):
#         """Override _apply to ensure norm_W is updated when the weights are moved to a different device."""
#         super()._apply(fn)
#         self.update_norm_W()  # Update norm_W after applying changes to the model

########################################################################################
############################################ FNN #######################################
########################################################################################

class Feed_Forward_Neural_Network(nn.Module):
    """
    Feed Forward Neural Network
    """
    def __init__(self):
        super(Feed_Forward_Neural_Network, self).__init__()

    def get_representation(self, x) :
        """
        x : (batch_size, input_dim*)
        """
        raise NotImplementedError("get_representation() must be implemented in subclasses.")

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        raise NotImplementedError("get_logits() must be implemented in subclasses.")

    def forward(self, x, activation=False):
        """
        x : (batch size, input_dim*)
        """
        h = self.get_representation(x) # (batch_size, rep_dim*)
        logits = self.get_logits(h) # (batch_size, output_dim*)
        if activation : return logits, h
        return logits

def initialize_weights(cls, init_params, widths, readout, fc=None, type_init='normal', init_scale=None, last_layer_zero_init=False, seed=None):
    """
    Initialize the weights of each trainable layer of your network using Normal or Kaming/Xavier uniform initialization.
    """
    assert type_init in ['kaiming', 'xavier', 'normal']

    if seed is not None:
        # Save the current random state
        torch_state = torch.get_rng_state()
        torch.manual_seed(seed)

    if init_params:
        with torch.no_grad():
            if len(widths)>=3:
                for layer in readout:
                    if isinstance(layer, nn.Linear):
                        if type_init=="normal":
                            torch.nn.init.normal_(layer.weight, mean=0.0, std=1.0 / math.sqrt(layer.weight.shape[0]))
                            # torch.nn.init.normal_(layer.weight, mean=0.0, std=0.25**0.5 / np.power(2*layer.weight.shape[0], 1/3))
                        elif type_init=="kaiming":
                            nn.init.kaiming_uniform_(layer.weight)
                        elif type_init=="xavier":
                            nn.init.xavier_uniform_(layer.weight)
                        if layer.bias is not None:
                            nn.init.zeros_(layer.bias)

            if isinstance(fc, nn.Linear):
                if type_init=="normal":
                    torch.nn.init.normal_(fc.weight, mean=0.0, std=1.0 / math.sqrt(fc.weight.shape[0]))
                    # torch.nn.init.normal_(fc.weight, mean=0.0, std=0.25**0.5 / np.power(2*fc.weight.shape[0], 1/3))
                elif type_init=="kaiming":
                    nn.init.kaiming_uniform_(fc.weight)
                elif type_init=="xavier":
                    nn.init.xavier_uniform_(fc.weight)
                if fc.bias is not None:
                    nn.init.constant_(fc.bias, 0)

    if (init_scale!=1.0) and (init_scale is not None):
        with torch.no_grad():
            for p in cls.parameters():
                p.data = init_scale * p.data

    if last_layer_zero_init and isinstance(fc, nn.Linear):
        fc.weight.data.zero_()
        if fc.bias is not None:
            fc.bias.data.zero_()

    # Restore the previous random state
    if seed is not None:
        torch.set_rng_state(torch_state)

########################################################################################
############################################ MLP #######################################
########################################################################################

def make_mlp(widths, activation_class=None, bias=True, head=[], tail=[]):
    L = len(widths)
    if L <= 1 : return torch.nn.Identity()
    return torch.nn.Sequential(*(head + sum(
        [[torch.nn.Linear(i, o, bias=bias)] + ([activation_class()] if (n < L-2 and activation_class is not None) else [])
         for n, (i, o) in enumerate(zip(widths, widths[1:]))], []) + tail))

class MLP(Feed_Forward_Neural_Network):
    """
    MultiLayer Perceptron
    """
    def __init__(
        self, widths, activation_class=nn.ReLU, bias=True, bias_classifier=True, dropout=0.0, 
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None,
        alpha=1.0, beta=1.0):

        super(MLP, self).__init__()

        #assert len(widths) >= 3
        assert len(widths) >= 2
        self.widths = widths

        # Input transformation
        self.input_transform = nn.Flatten()

        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_class, bias=bias, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class()] if activation_class is not None else []))
    
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
        #self.fc = LinearClassifier(widths[-2], widths[-1], bias=bias_classifier)

        self.alpha=alpha
        self.beta=beta

        initialize_weights(self, init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def get_representation(self, x) :
        """
        x : (batch_size, input_dim*)
        """
        return self.alpha * self.readout(
            self.input_transform(x)
            ) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        return self.beta * self.fc(representation) # (batch_size, output_dim*)

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        # x = self.input_transform(x)
        # l = 0
        # activations = {str(l) : x}
        # # Readout
        # if len(self.widths)>2:
        #     for layer in self.readout:
        #         x = layer(x) # (batch_size, _*)
        #         l+=1
        #         activations[str(l)] = x
        #     # Multiply the output of the readout by alpha
        #     activations[str(l)] = self.alpha * x # (batch_size, rep_dim*)
        # # FC
        # x = self.beta * self.fc(x) # (batch_size, output_dim*)
        # l+=1
        # activations[str(l)] = x

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        x = self.input_transform(x)
        activations = {layer_names[id(self.input_transform)]: x}
        # Readout
        if len(self.widths) > 2:
            for layer in self.readout:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x
            # Multiply the output of the readout by alpha
            activations[layer_names[id(layer)]] = self.alpha * x  # (batch_size, rep_dim*)
        # FC
        x = self.beta * self.fc(x)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = x

        return activations

    def reduce_to_linear(self, m:int=None):
        assert (m is None) or (m>0)
        W = self.fc.weight.data.detach() # (C, rep_dim)
        if self.fc.bias is not None: 
            b = self.fc.bias.data.detach() # (C,) 
        else :
            b = torch.zeros((W.shape[0],), dtype=W.dtype) # (C,)

        if len(self.widths)==2 or ((m is not None) and (m==1)):
            return W, b, [W], [b]
        else :
            if m is not None: m=m-1
            W_readout, b_readout, all_W_readout, all_b_readout = MLP.reduce_linear_mlp(self.readout, m=m) # (rep_dim, d_0), (rep_dim,)
            return W @ W_readout, W @ b_readout + b, [W] + all_W_readout, [b] + all_b_readout # (C, d_0), (C,), _, _

    @staticmethod
    def reduce_linear_mlp(layers, m:int=None):
        """
        For and MLP (W^{(1)}, b^{(1)}) -> ... -> (W^{(M)}, b^{(M)}), 
        We have h^{(0)} = x, h^{(i)} = W^{(i)} h^{(i-1)} + b^{(i)} for i in {1, ..., M}, and \hat{y} = h^{(L)}
        We can write \hat{y} = Wx + b 
        with :
            * W = W^{(M)}...W^{(1)} = \prod_{i=M}^1 W^{(i)}
            * b = W^{(M)}...W^{(2)} b^{(1)} + W^{(M)}...W^{(3)} b^{(2)} + ... + W^{(M)} W^{(M-1)} b^{(M-2)} + W^{(M)} b^{(M-1)} + b^{(M)}
                = \sum_{i=1}^M W^{(M)}...W^{(i+1)} b^{(i)}
        
        If m is provide, we return the result just for the m top layers : $W = W^{(M)}...W^{(M-m+1)} \in \mathbb{R}^{ C x d_{M-m+1} }$
        """
        assert (m is None) or (m>0)

        W = None
        b = None
        i = 0
        all_W = []
        all_b = []
        for layer in layers:
            if isinstance(layer, nn.Linear):
                if i==0:
                    W = layer.weight.data.detach() # W^{(1)} : (d_1, d_0) 
                    if layer.bias is not None: 
                        b = layer.bias.data.detach() # b^{(1)} : (d_1,) 
                    else :
                        b = torch.zeros((W.shape[0],), dtype=W.dtype) # b^{(1)} : (d_1,)
                    
                    # append at beginning
                    all_W.insert(0, W+0)
                    all_b.insert(0, b+0)
                else :
                    W_iplus1 = layer.weight.data.detach() # W^{(i+1)} : (d_{i+1}, d_{i})
                    if layer.bias is not None: 
                        b_iplus1 = layer.bias.data.detach() # b^{(i+1)} : (W^{(i+1)},)
                    else :
                        b_iplus1 = torch.zeros((W_iplus1.shape[0],), dtype=W_iplus1.dtype) # b^{(i+1)} : (W^{(i+1)},)
                        #b_iplus1 = 0 

                    W = W_iplus1 @ W # W^{(i+1)}...W^{(1)} : (d_{i+1}, d_{i}) x (d_i, d_0)
                    # W^{(i+1)}...W^{(2)} b^{(1)} + ... + W^{(L)} b^{(L-1)} + b^{(L)}
                    b = W_iplus1 @ b + b_iplus1 # (d_{i+1}, d_{i}) x (d_i,) + (d_{i+1},)

                    # append at beginning
                    all_W.insert(0, W_iplus1+0)
                    all_b.insert(0, b_iplus1+0)

                i+=1
                if (m is not None) and (i==m): break

        return W, b, all_W, all_b # (d_L, d_0), (d_L,), _, _

########################################################################################
###################################### Encoder Decoder #################################
########################################################################################

class Encoder_Decoder(Feed_Forward_Neural_Network):
    """
    Encoder Decoder architecture
    """
    def __init__(
        self, encoder, decoder, alpha=1.0, beta=1.0):
        super(Encoder_Decoder, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.beta=beta
        self.alpha=alpha

    def get_representation(self, x) :
        """
        x : (batch_size, input_dim*)
        """
        return self.alpha * self.encoder(x) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        return self.beta * self.decoder(representation) # (batch_size, output_dim*)

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """
        activations = {}
        activations.update(self.encoder.get_activations(x))
        activations.update(self.decoder.get_activations(activations[self.encoder.layer_names[-1]]))
        return activations

########################################################################################

class Encoder_Decoder_MLP(Feed_Forward_Neural_Network):
    """
    Encoder Decoder architecture
    """
    def __init__(
        self, widths_encoder, widths_decoder, activation_class_encoder=nn.ReLU, activation_class_decoder=nn.ReLU, bias_encoder=True, bias_decoder=True, bias_classifier=True, 
        dropout=0.0, init_scale=None, init_params=False, type_init='normal', seed=None, last_layer_zero_init=False, 
        alpha=1.0, beta=1.0):
        super(Encoder_Decoder_MLP, self).__init__()

        assert widths_encoder[-1] == widths_decoder[0]

        self.widths_encoder = widths_encoder
        self.widths_decoder = widths_decoder

        # Input transformation
        self.input_transform = nn.Flatten()

        # Encoder
        self.encoder = make_mlp(
            widths=widths_encoder, activation_class=activation_class_encoder, bias=bias_encoder, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class_encoder()] if activation_class_encoder is not None else []))

        # Decoder = readout + fc
        self.readout = make_mlp(
            widths=widths_decoder[:-1], activation_class=activation_class_decoder, bias=bias_decoder, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class_decoder()] if activation_class_decoder is not None else []))

        self.fc = nn.Linear(widths_decoder[-2], widths_decoder[-1], bias=bias_classifier)

        self.beta=beta
        self.alpha=alpha

        initialize_weights(self, init_params, widths_encoder, self.encoder, None, type_init, None, last_layer_zero_init, seed)
        initialize_weights(self, init_params, widths_decoder, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def get_representation(self, x) :
        """
        x : (batch_size, input_dim*)
        """
        #return self.alpha * self.encoder(self.self.input_transform(x)) # (batch_size, rep_dim*)
        return self.readout(
            self.alpha * self.encoder(
                self.input_transform(x)
                )
            ) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        #return self.beta * self.fc(self.readout(representation)) # (batch_size, output_dim*)
        return self.beta * self.fc(representation) # (batch_size, output_dim*)

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        x = self.input_transform(x)
        activations = {layer_names[id(self.input_transform)]: x}

        # Encoder
        if len(widths_encoder) > 1:
            for layer in self.encoder:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x
            # Multiply the output of the encoder by alpha
            activations[layer_names[id(layer)]] = self.alpha * x  # (batch_size, rep_dim*)
        
        # Readout
        if len(self.widths_decoder) > 2:
            for layer in self.readout:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x

        # FC
        x = self.beta * self.fc(x)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = x

        return activations

    def reduce_to_linear(self, ignore_encoder:bool=False, m:int=None):
        assert (m is None) or (m>0)
        W = self.fc.weight.data.detach() # (C, ?)
        if self.fc.bias is not None: 
            b = self.fc.bias.data.detach() # (C,) 
        else :
            b = torch.zeros((W.shape[0],), dtype=W.dtype) # (C,)

        all_W, all_b = [W], [b]

        if len(self.widths_decoder)>=3 or ((m is not None) and (m>1)) :
            if m is not None: m=m-1
            W_readout, b_readout, all_W_readout, all_b_readout = MLP.reduce_linear_mlp(self.readout, m=m) # (?, rep_dim), (?,)
            W, b = W @ W_readout, W @ b_readout + b # (C, rep_dim), (C,)
            all_W, all_b = all_W + all_W_readout, all_b + all_b_readout
            if m is not None: m=m-len(all_W_readout)

        if ignore_encoder :
            return W, b, all_W, all_b # (C, rep_dim), (C,), _, _

        if len(self.widths_encoder) >= 2 :
            W_enc, b_enc, all_W_enc, all_b_enc = MLP.reduce_linear_mlp(self.encoder, m=m) # (rep_dim, d_0), (rep_dim,)
            W, b = W @ W_enc, W @ b_enc + b # (C, d_0), (C,)
            all_W, all_b = all_W + all_W_enc, all_b + all_b_enc

        return W, b, all_W, all_b # (C, d_0), (C,), _, _

########################################################################################
###################################### Encoder Decoder #################################
########################################################################################


class Multilinear_Encoder_Decoder(Feed_Forward_Neural_Network):
    """
    Encoder Decoder architecture
    """
    def __init__(
        self, num_encoders:int, tie_encoder:bool, aggregation_mode:str, widths_encoder:List, widths_decoder:List, activation_class_encoder=None, activation_class_decoder=nn.ReLU, 
        bias_encoder:bool=True, bias_decoder:bool=True, bias_classifier:bool=True, 
        dropout:float=0.0, init_scale:float=None, init_params:bool=False, type_init:str='normal', seed:int=None, last_layer_zero_init:bool=False, 
        alpha:float=1.0, beta:float=1.0):
        super(Multilinear_Encoder_Decoder, self).__init__()

        assert widths_encoder[-1] == widths_decoder[0]
        assert aggregation_mode in ['sum', 'concat', 'matrix_product', 'hadamard_product', 'kronecker_product', 'face-splitting_product']

        rep_dim = widths_encoder[-1]
        if aggregation_mode == 'concat':    
            widths_decoder[0] = num_encoders * widths_decoder[0]   
        elif aggregation_mode in ['matrix_product', 'kronecker_product']:  
            s = 2  
            self.rep_dim_sqrt = int(rep_dim**(1/s))
            assert self.rep_dim_sqrt**s == rep_dim, f"rep_dim ({rep_dim}) must be a perfect square for {aggregation_mode} mode."
        elif aggregation_mode == 'kronecker_product':
            widths_decoder[0] = rep_dim ** num_encoders
        elif aggregation_mode in ['face-splitting_product']:
            widths_decoder[0] = widths_decoder[0] ** num_encoders

        self.tie_encoder = tie_encoder
        self.num_encoders = num_encoders
        self.aggregation_mode = aggregation_mode
        self.activation_class_encoder = activation_class_encoder
        self.widths_encoder = widths_encoder
        self.widths_decoder = widths_decoder

        # Encoders
        if self.tie_encoder :
            self.encoder = make_mlp(
                widths=widths_encoder, activation_class=activation_class_encoder, bias=bias_encoder, head=[nn.Flatten()], 
                tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class_encoder()] if activation_class_encoder is not None else []))
        else :
            self.encoder = nn.ModuleList([
                make_mlp(
                    widths=widths_encoder, activation_class=activation_class_encoder, bias=bias_encoder, head=[nn.Flatten()], 
                    tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class_encoder()] if activation_class_encoder is not None else [])) 
                for _ in range(num_encoders)])

        # Decoder = readout + fc
        self.readout = make_mlp(
            widths=widths_decoder[:-1], activation_class=activation_class_decoder, bias=bias_decoder, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_class_decoder()] if activation_class_decoder is not None else []))

        self.fc = nn.Linear(widths_decoder[-2], widths_decoder[-1], bias=bias_classifier)

        self.beta=beta
        self.alpha=alpha

        if self.tie_encoder :
            initialize_weights(self, init_params, widths_encoder, self.encoder, None, type_init, None, last_layer_zero_init, seed)
        else :
            for encoder in self.encoder :
                initialize_weights(self, init_params, widths_encoder, encoder, None, type_init, None, last_layer_zero_init, seed)
        initialize_weights(self, init_params, widths_decoder, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def aggregate(self, h):
        """
        h : n_tokens * (batch_size, rep_dim*)
        """
        if self.aggregation_mode == 'sum':
            # Sum the tensors 
            h_aggreg = torch.stack(h, dim=0).sum(dim=0) # (batch_size, rep_dim*)
        elif self.aggregation_mode == 'concat':
            # Concatenate the tensors along the last dimension
            h_aggreg = torch.cat(h, dim=-1)  # (batch_size, n_tokens * rep_dim)
        elif self.aggregation_mode == 'matrix_product':
            # Product of all tensors 
            # Reshape each tensor to (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            reshaped_h = [tensor.reshape(-1, self.rep_dim_sqrt, self.rep_dim_sqrt) for tensor in h]
            #reshaped_h = [tensor.contiguous().view(-1, self.rep_dim_sqrt, self.rep_dim_sqrt) for tensor in h]
            if self.num_encoders == 2 : 
                #h_aggreg = reshaped_h[0] @ reshaped_h[1] # (batch_size, rep_dim_sqrt, rep_dim_sqrt)
                h_aggreg = torch.bmm(reshaped_h[0], reshaped_h[1]) # (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            else :
                # Multiply matrices sequentially
                h_aggreg = reshaped_h[0]
                for tensor in reshaped_h[1:]:
                    h_aggreg = torch.bmm(h_aggreg, tensor)  # Batch matrix multiplication

            # Flatten the result back to (batch_size, rep_dim)
            h_aggreg = h_aggreg.flatten(1, -1) # (batch_size, rep_dim*)
            #h_aggreg = h_aggreg.view(-1, self.rep_dim_sqrt ** 2) # (batch_size, rep_dim*)

        elif self.aggregation_mode == 'hadamard_product':
            # Hadamard (element-wise) product of all tensors 
            if self.num_encoders == 2 : 
                h_aggreg = h[0] * h[1]
            else :
                # h_aggreg = torch.prod(torch.stack(h), dim=0)  # (batch_size, rep_dim)
                h_aggreg = h[0]
                for tensor in h[1:]: h_aggreg = h_aggreg * tensor

        elif self.aggregation_mode == 'kronecker_product':
            # Kronecker product of all tensors 
            # Reshape each tensor to (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            reshaped_h = [tensor.reshape(-1, self.rep_dim_sqrt, self.rep_dim_sqrt) for tensor in h]
            if self.num_encoders == 2 : 
                h_aggreg = kron_batch(reshaped_h[0], reshaped_h[1]) # (batch_size, rep_dim, rep_dim)
            else :
                # Multiply matrices sequentially
                h_aggreg = reshaped_h[0]
                for tensor in reshaped_h[1:]:
                    h_aggreg = kron_batch(h_aggreg, tensor)  # Batch matrix multiplication

            # Flatten the result back to (batch_size, *)
            h_aggreg = h_aggreg.flatten(1, -1) # (batch_size, rep_dim_sqrt**num_encoders)

        elif self.aggregation_mode == 'face-splitting_product':
            h_aggreg = h[0]
            # Face splitting product of all tensors 
            if self.num_encoders == 2 : 
                h_aggreg = face_splitting_product(h[0], h[1]) # (batch_size, rep_dim^2)
            else :
                h_aggreg = h[0]
                for tensor in h[1:]: h_aggreg = face_splitting_product(h_aggreg, tensor)
        else:
            raise ValueError(f"Invalid aggregation_mode '{self.aggregation_mode}'.")

        return h_aggreg

    def tokens_to_embeddings(self, x):
        """
        x : (batch_size, n_tokens, input_dim*)
        """
        assert x.dim() >= 3
        assert x.shape[1] == self.num_encoders
        if self.tie_encoder :
            h = [self.encoder(x[:,i]) for i in range(self.num_encoders)] # num_encoders * (batch_size, rep_dim*)
        else :
            h = [self.encoder[i](x[:,i]) for i in range(self.num_encoders)] # num_encoders * (batch_size, rep_dim*)
        return self.aggregate(h) # (batch_size, rep_dim*)

    def get_representation(self, x) :
        """
        x : (batch_size, n_tokens, input_dim*)
        """
        #return self.alpha * self.tokens_to_embeddings(x) # (batch_size, rep_dim*)
        return self.alpha * self.readout(self.tokens_to_embeddings(x)) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        #return self.beta * self.fc(self.readout(representation)) # (batch_size, output_dim*)
        return self.beta * self.fc(representation) # (batch_size, output_dim*)

    def get_activations(self, x) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        # Encoder
        x = self.tokens_to_embeddings(x)
        activations = {layer_names[id(self.encoder)]: x}

        # Readout
        if len(self.widths_decoder) > 2:
            for layer in self.readout:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x
            # Multiply the output of the readout by alpha
            activations[layer_names[id(layer)]] = self.alpha * x  # (batch_size, rep_dim*)

        # FC
        x = self.beta * self.fc(x)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = x

        return activations
        
    def reduce_to_linear(self, ignore_encoder:bool=False, m:int=None):
        assert (m is None) or (m>0)
        W = self.fc.weight.data.detach() # (C, ?)
        if self.fc.bias is not None: 
            b = self.fc.bias.data.detach() # (C,) 
        else :
            b = torch.zeros((W.shape[0],), dtype=W.dtype) # (C,)

        all_W, all_b = [W], [b]

        if len(self.widths_decoder)>=3 or ((m is not None) and (m>1)) :
            if m is not None: m=m-1
            W_readout, b_readout, all_W_readout, all_b_readout = MLP.reduce_linear_mlp(self.readout, m=m) # (?, rep_dim), (?,)
            W, b = W @ W_readout, W @ b_readout + b # (C, rep_dim), (C,)
            all_W, all_b = all_W + all_W_readout, all_b + all_b_readout
            if m is not None: m=m-len(all_W_readout)

        if ignore_encoder :
            return W, b, all_W, all_b # (C, rep_dim), (C,), _, _

        if len(self.widths_encoder) >= 2 :
            W_enc = self.get_encoders(aggregate=True).T
            W = W @ W_enc # (C, rep_dim) x (rep_dim, d_0) =  (C, d_0)
            all_W = all_W + [W_enc]

        return W, b, all_W, all_b # (C, d_0), (C,), _, _

    def get_encoder(self, encoder_index:int):
        assert len(self.widths_encoder) == 2 or self.activation_class_encoder is None or self.activation_class_encoder==nn.Identity

        if self.tie_encoder : 
            #return self.encoder[1].weight.data.detach().cpu().T # (vocab_size, rep_dim*)
            W, b, _, _  = MLP.reduce_linear_mlp(self.encoder) # (rep_dim, vocab_size), (rep_dim,)
            vocab_size = W.shape[1]
            return W.cpu().T + torch.outer(torch.ones(vocab_size), b) # (vocab_size, rep_dim*)
        else : 
            assert 0 <= encoder_index < self.num_encoders
            #return self.encoder[encoder_index][1].weight.data.detach().cpu().T # (vocab_size, rep_dim*)
            W, b, _, _ = MLP.reduce_linear_mlp(self.encoder[encoder_index]) # (rep_dim, vocab_size), (rep_dim,)
            vocab_size = W.shape[1]
            return W.cpu().T + torch.outer(torch.ones(vocab_size), b) # (vocab_size, rep_dim*)

    def get_encoders(self, aggregate:bool=True):
        if self.tie_encoder:
            encoder = self.get_encoder(encoder_index=0)
            encoders = [encoder for _ in range(self.num_encoders)] # num_encoders * (vocab_size, rep_dim*)
        else :    
            encoders = [self.get_encoder(encoder_index=i) for i in range(self.num_encoders)] # num_encoders * (vocab_size, rep_dim*)

        if aggregate :
            return self.aggregate(encoders) # (vocab_size, rep_dim*)
        else :
            return torch.stack(encoders, dim=1) #  (vocab_size, num_encoders, rep_dim*)

    def get_encoders_all(self):

        # Get the encoders as weights
        all_encoders = self.get_encoders(aggregate=False) # num_encoders * (q, rep_dim*)

        # if len(all_encoders) == 2 :
        #     enc_left, enc_right = all_encoders[0], all_encoders[1] # (vocab_size, m^2)
        #     vocab_size, rep_dim = enc_left.shape # (vocab_size, rep_dim)
        #     m = int(rep_dim**0.5)
        #     enc_left = enc_left.reshape(-1, m, m)  # (vocab_size, m, m)
        #     enc_right = enc_right.reshape(-1, m, m)  # (vocab_size, m, m)
        #     #matrix = torch.stack([enc_left[x] @ enc_right[y] for x in range(enc_left.shape[0]) for y in range(enc_right.shape[0])])#.view(vocab_size, vocab_size, m, m)
        #     # $E_{ij} = A_i @ B_j$ implies $E_{ijkl} = (A_iB_j)_{kl} = sum_m A_{ikm} B_{jml}$
        #     matrix = torch.einsum('ikm, jml -> ijkl', enc_left, enc_right).reshape(vocab_size * vocab_size, m, m) # (vocab_size^2, rep_dim*)
        #     return matrix.flatten(1, -1) # (vocab_size^2, rep_dim*)
  
        vocab_size = all_encoders[0].shape[0]  # Number of rows (vocab_size) in each tensor
        matrix = []
        # Generate all combinations of indices for selecting rows from each tensor
        for indices in itertools.product(range(vocab_size), repeat=self.num_encoders):
            # indices in {0, ..., vocab_size-1}^num_encoders
            # Select the rows from each tensor according to the current combination of indices
            encoders = [all_encoders[i][indices[i]].unsqueeze(dim=0) for i in range(self.num_encoders)] # num_encoders * (1, rep_dim*)
            encoders = self.aggregate(encoders) # (1, rep_dim*))
            matrix.append(encoders.squeeze()) # (rep_dim*,)
        return torch.stack(matrix, dim=0) # (vocab_size^num_encoders, rep_dim*)

########################################################################################
########################################################################################

class Multilinear_Encoder_Decoder_prime(Multilinear_Encoder_Decoder):
    """
    Encoder Decoder architecture
    """
    def __init__(
        self, num_encoders:int, tie_encoder:bool, aggregation_mode:str, widths_encoder:List, widths_decoder:List, 
        activation_class_encoder=None, activation_class_decoder=nn.ReLU, 
        bias_encoder:bool=True, bias_decoder:bool=True, bias_classifier:bool=True, 
        dropout:float=0.0, init_scale:float=None, init_params:bool=False, type_init:str='normal', seed:int=None, last_layer_zero_init:bool=False, 
        alpha:float=1.0, beta:float=1.0):
        super(Multilinear_Encoder_Decoder_prime, self).__init__(
            num_encoders, tie_encoder, aggregation_mode, widths_encoder, widths_decoder, 
            activation_class_encoder, activation_class_decoder,
            bias_encoder, bias_decoder, bias_classifier,
            dropout, init_scale, init_params, type_init, seed, last_layer_zero_init, alpha, beta)

    def aggregate(self, h):
        """
        h : n_tokens * (batch_size, rep_dim*)
        """
        if self.aggregation_mode != 'matrix_product' or self.num_encoders != 2:
            return super().aggregate(h) # (batch_size, rep_dim*)
        else :
            # Reshape each tensor to (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            reshaped_h = [tensor.reshape(-1, self.rep_dim_sqrt, self.rep_dim_sqrt) for tensor in h]
            h_aggreg = torch.bmm(reshaped_h[0], reshaped_h[1]) # (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            h_aggreg = h_aggreg + torch.bmm(reshaped_h[1], reshaped_h[0]) # (batch_size, rep_dim_sqrt, rep_dim_sqrt)
            h_aggreg = h_aggreg.flatten(1, -1) # (batch_size, rep_dim*)
            return h_aggreg

########################################################################################
########################################################################################

# # TODO 
# def get_loss_with_penalty(model, batch_x, batch_y, criterion) :
#     scores = model(batch_x)
    
#     batch_y = batch_y.squeeze()
#     scores = scores.squeeze()
#     loss = criterion(scores, batch_y)


#     ###
#     x_y_one_hot, z = batch_x,  batch_y
#     x_one_hot = x_y_one_hot[:,0] # (bs, q)
#     y_one_hot = x_y_one_hot[:,1] # (bs, q)
#     x = one_hot_to_token(x_one_hot) # (bs,)
#     y = one_hot_to_token(y_one_hot) # (bs,)
#     W = model.Dec.weight.reshape(-1, d, d) # (q, d, d)
#     Epsilon_x_y = W[x] @ W[y] - W[z] # (bs, d, d)
#     error_reps = torch.linalg.norm(Epsilon_x_y, dim=(-2, -1)).mean()
#     loss = loss + 0.5 * error_reps
#     ###

#     return loss
    
########################################################################################
# TODO : https://pytorch.org/docs/stable/generated/torch.nn.Bilinear.html
########################################################################################


if __name__ == "__main__":

    input_dim = 3
    batch_size = 10

    ## MLP
    # widths = [input_dim, 2, 2, 2]
    # model = MLP(
    #     widths, activation_class=nn.ReLU, bias=True, bias_classifier=True, dropout=0.0, 
    #     init_scale=1.0, init_params=True, type_init='normal', last_layer_zero_init=True, seed=None, alpha=1.0, beta=1.0)
    # print(model)
    # x = torch.randn(size=(batch_size, input_dim)) # (batch_size, input_dim)
    # print(x.shape)
    # logits, h = model(x, activation=True)
    # print(logits.shape, h.shape)
    # W, b, all_W, all_b = model.reduce_to_linear() # (C, input_dim), (C,)
    # print(W.shape, b.shape)

    ## Encoder Decoder
    widths_encoder = [input_dim, 6, 6]
    widths_decoder = [6, 7, 3]
    model = Encoder_Decoder_MLP(
        widths_encoder, widths_decoder, activation_class_encoder=None, activation_class_decoder=nn.ReLU, bias_encoder=False, bias_decoder=True, bias_classifier=True,
        dropout=0.0, init_scale=1.0, init_params=False, type_init='normal', seed=None, last_layer_zero_init=False, alpha=1.0, beta=1.0)
    x = torch.randn(size=(batch_size, input_dim)) # (batch_size, input_dim)
    print(model)
    logits, h = model(x, activation=True)
    print(logits.shape, h.shape)
    W, b, all_W, all_b = model.reduce_to_linear(ignore_encoder=True) # (C, input_dim), (C,)
    print(W.shape, b.shape)
    activations = model.get_activations(x)
    print(activations.keys())


    ## Multilinear Encoder Decoder
    num_encoders = 3
    tie_encoder=True
    aggregation_mode = 'sum' # 'sum', 'concat', 'matrix_product', 'hadamard_product', 'kronecker_product', 'face-splitting_product'
    widths_encoder = [input_dim, 5]
    widths_decoder = [5, 7, 3]
    model = Multilinear_Encoder_Decoder(
        num_encoders, tie_encoder, aggregation_mode, widths_encoder, widths_decoder, 
        activation_class_encoder=None, activation_class_decoder=None, 
        bias_encoder=True, bias_decoder=True, bias_classifier=True, 
        dropout=0.0, init_scale=None, init_params=False, type_init='normal', seed=None, last_layer_zero_init=False, 
        alpha=1.0, beta=1.0)
    print(model)
    vocab_size, n_tokens = input_dim, num_encoders
    x = torch.randint(low=0, high=vocab_size, size=(batch_size, n_tokens)) # (batch_size, n_tokens)
    x = torch.nn.functional.one_hot(x, num_classes=vocab_size).float() # (batch_size, n_tokens, vocab_size)
    print(model)
    logits, h = model(x, activation=True)
    print(logits.shape, h.shape)
    W, b, all_W, all_b = model.reduce_to_linear(ignore_encoder=False) # (C, input_dim), (C,)
    print(W.shape, b.shape)
    R = model. get_encoders()
    print(R.shape)
    R = model. get_encoders_all()
    print(R.shape)
    activations = model.get_activations(x)
    print(activations.keys())