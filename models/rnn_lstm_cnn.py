import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple, List, Dict, Union
from torch import Tensor

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.mlp import make_mlp, Feed_Forward_Neural_Network, initialize_weights
from models.lstm import LSTM as custom_LSTM

########################################################################################
########################################### FNN ########################################
########################################################################################

class Feed_Forward_Neural_Network_with_Embedding(Feed_Forward_Neural_Network):
    """
    Feed Forward Neural Network with Embedding
    """
    def __init__(self):
        super(Feed_Forward_Neural_Network_with_Embedding, self).__init__()
        self.embedding = nn.Identity()
        self.beta = 1.0
        #self.fc = nn.Identity()

    def tokens_to_embeddings(self, indices: Tensor) -> Tensor:
        """
        indices : (batch_size, sentence_length)
        """
        return self.embedding(indices) # (batch_size, sentence_length, embedding_dimension)

    def embeddings_to_representation(self, x: Tensor) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dimension)
        """
        raise NotImplementedError("embeddings_to_representation must be implemented in the child class")

    def get_representation(self, indices: Tensor) -> Tensor:
        """
        indices : (batch_size, sentence_length)
        """
        return self.embeddings_to_representation(self.tokens_to_embeddings(indices)) # (batch_size, rep_dim*)

    def get_logits(self, representation: Tensor) -> Tensor:
        """
        representation : (batch_size, rep_dim*)
        """
        return self.beta * self.fc(representation) # (batch_size, output_dim*)
    
########################################################################################
########################################### RNN ########################################
########################################################################################



class BaseRNN(Feed_Forward_Neural_Network_with_Embedding):
    """
    RNN class (not feed forward, but ...)
    This model have 04 block of layers : embedding layer, RNN, readout layers and a linear layer.
    """
    def __init__(
        self, vocab_size, embedding_dim, hidden_dim, output_dim, base_model_name,
        n_layers=1, 
        nonlinearity='tanh', # 'relu'
        bidirectional=False, pad_idx=None, dropout=0.0, 
        widths_readout=[], activation_readout=None, bias_readout=True, bias_classifier=True, bias_rnn=True,
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None,
        alpha=1.0, beta=1.0,
        ):
        """
        vocab_size (int) : vocabulary size
        embedding_dim (int) : size of the dense word vectors
        hidden_dim (int) : size of the hidden states
        output_dim (int) : usually the number of classes (or 1 for binary classification)
        n_layers (int) : Number of recurrent layers. 
        nonlinearity (str) : The non-linearity to use. Can be either 'tanh' or 'relu'.
        bidirectional (bool) : If True, becomes a bidirectional RNN
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the readout layer
        bias_rnn (bool) : bias or not for the RNN layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """
        super().__init__()

        assert base_model_name in ['RNN', 'LSTM', 'GRU'], "base_model_name must be in ['RNN', 'LSTM', 'GRU']"

        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim, padding_idx=pad_idx)

        if base_model_name == 'RNN' :
            self.rnn = nn.RNN(
                input_size=embedding_dim, hidden_size=hidden_dim, num_layers=n_layers, nonlinearity=nonlinearity, 
                bias=bias_rnn, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        elif base_model_name == 'LSTM' :
            self.rnn = nn.LSTM(
                input_size=embedding_dim, hidden_size=hidden_dim, num_layers=n_layers, 
                bias=bias_rnn, batch_first=True, dropout=dropout, bidirectional=bidirectional)
            # self.rnn = custom_LSTM(
            #     input_size=embedding_dim, hidden_size=hidden_dim, num_layers=n_layers, bias=bias_rnn, dropout=dropout
            # )

        elif base_model_name == 'GRU' :
            self.rnn = nn.GRU(
                input_size=embedding_dim, hidden_size=hidden_dim, num_layers=n_layers, 
                bias=True, batch_first=True, dropout=dropout, bidirectional=bidirectional)

        widths = [hidden_dim * (2 if bidirectional else 1)] + widths_readout + [output_dim]
        self.widths_decoder = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
       
        self.alpha=alpha
        self.beta=beta

        initialize_weights(self, init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        raise NotImplementedError("main_block must be implemented in the child class")
    
    def embeddings_to_representation(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        hidden = self.main_block(x, text_lengths=text_lengths) # (batch_size, hidden_dim * bidirectional)
        return self.alpha * self.readout(hidden) # (batch_size, rep_dim*)
    
    def get_activations(self, x, text_lengths: Tensor=None) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        # Embedding
        x = self.tokens_to_embeddings(x) # (batch_size, rep_dim*)
        activations = {layer_names[id(self.embedding)]: x}
        
        # Main block
        x = self.main_block(x, text_lengths=text_lengths) # (batch_size, rep_dim*)
        activations[layer_names[id(self.rnn)]] = x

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


class RNN(BaseRNN):
    """
    RNN class (not feed forward, but ...)
    This model have 04 block of layers : embedding layer, RNN, readout layers and a linear layer.
    """
    def __init__(
        self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, 
        nonlinearity='tanh', # 'relu'
        bidirectional=False, pad_idx=None, dropout=0.0, 
        widths_readout=[], activation_readout=None, bias_readout=True, bias_classifier=True, bias_rnn=True,
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None,
        alpha=1.0, beta=1.0,
        ):
        """
        vocab_size (int) : vocabulary size
        embedding_dim (int) : size of the dense word vectors
        hidden_dim (int) : size of the hidden states
        output_dim (int) : usually the number of classes (or 1 for binary classification)
        n_layers (int) : Number of recurrent layers. 
        nonlinearity (str) : The non-linearity to use. Can be either 'tanh' or 'relu'.
        bidirectional (bool) : If True, becomes a bidirectional RNN
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the classifier layer
        bias_rnn (bool) : bias or not for the RNN layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """
        super().__init__(
            vocab_size, embedding_dim, hidden_dim, output_dim, base_model_name='RNN',
            n_layers=n_layers, nonlinearity=nonlinearity, bidirectional=bidirectional, pad_idx=pad_idx, dropout=dropout,
            widths_readout=widths_readout, activation_readout=activation_readout, 
            bias_readout=bias_readout, bias_classifier=bias_classifier, bias_rnn=bias_rnn,
            init_scale=init_scale, init_params=init_params, type_init=type_init, last_layer_zero_init=last_layer_zero_init, seed=seed,
            alpha=alpha, beta=beta
        )

    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        output, hidden = self.rnn(x) # (batch_size, sentence_length, num_layers * num_directions), (num_layers * num_directions, batch_size, hidden_dim)

        #assert torch.equal(output[:,-1,:], hidden.squeeze(0))

        # TODO : sum?
        hidden = output[:,-1,:] # (batch_size, hidden_dim * bidirectional)

        return hidden # (batch_size, hidden_dim * bidirectional)

########################################################################################
########################################### LSTM #######################################
########################################################################################
 
class LSTM(BaseRNN):
    """
    LSTM class  (not feed forward, but ...)
    This model have 04 block of layers : embedding layer, RNN, readout layers and a linear layer.
    """
    def __init__(
        self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, 
        bidirectional=False, pad_idx=None, dropout=0.0, 
        widths_readout=[], activation_readout=None, bias_readout=True, bias_classifier=True, bias_rnn=True,
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None,
        alpha=1.0, beta=1.0,
        ):
        """
        vocab_size (int) : vocabulary size
        embedding_dim (int) : size of the dense word vectors
        hidden_dim (int) : size of the hidden states
        output_dim (int) : usually the number of classes (or 1 for binary classification)
        n_layers (int) : Number of recurrent layers. 
        bidirectional (bool) : If True, becomes a bidirectional LSTM
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the classifier layer
        bias_rnn (bool) : bias or not for the RNN layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """
        super().__init__(
            vocab_size, embedding_dim, hidden_dim, output_dim, base_model_name='LSTM',
            n_layers=n_layers, nonlinearity=None, bidirectional=bidirectional, pad_idx=pad_idx, dropout=dropout,
            widths_readout=widths_readout, activation_readout=activation_readout, 
            bias_readout=bias_readout, bias_classifier=bias_classifier, bias_rnn=bias_rnn,
            init_scale=init_scale, init_params=init_params, type_init=type_init, last_layer_zero_init=last_layer_zero_init, seed=seed,
            alpha=alpha, beta=beta
        )

    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        #pack sequence
        if text_lengths is not None :
            x = nn.utils.rnn.pack_padded_sequence(x, text_lengths)

        output, (hidden, cell) = self.rnn(x) # (batch_size, sentence_length, hidden_dim), (num_layers * num_directions, batch_size, hidden_dim) * 2

        #unpack sequence
        if text_lengths is not None :
            output, output_lengths = nn.utils.rnn.pad_packed_sequence(output) # (sentence_length, batch_size, hidden_dim * num_directions)

        #concat the final forward (hidden[-2,:,:]) and backward (hidden[-1,:,:]) hidden layers
        # hidden = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim = 1) # (batch_size, sentence_length, hidden_dim * bidirectional)

        # TODO : sum?
        hidden = output[:,-1,:] # (batch_size, hidden_dim * bidirectional)

        return hidden # (batch_size, hidden_dim * bidirectional)
    
########################################################################################
########################################### CNN #######################################
########################################################################################

class CNN(Feed_Forward_Neural_Network_with_Embedding):
    """
    CNN
    """
    def __init__(
        self, vocab_size, embedding_dim, n_filters, filter_sizes, output_dim, dropout=0.0, pad_idx=None, 
        widths_readout=[], activation_readout=None, bias_readout=True, bias_classifier=True, bias_cnn=True,
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None, 
        alpha=1.0, beta=1.0):
        """
        vocab_size (int) : vocabulary size
        embedding_dim (int) : size of the dense word vectors
        n_filters (int) : number of filter
        filter_sizes (list) : size of the filters or kernel, is going to be [n x emb_dim] where n is the size of the n-grams.
        output_dim (int) : usually the number of classes (or 1 for binary classification)
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the classifier layer
        bias_cnn (bool) : bias or not for the CNN layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx = pad_idx)

        self.convs = nn.ModuleList([nn.Conv2d(in_channels=1, out_channels=n_filters, kernel_size = (fs, embedding_dim), bias=bias_cnn) for fs in filter_sizes])

        self.dropout = nn.Dropout(dropout)

        widths = [len(filter_sizes) * n_filters] + widths_readout + [output_dim]
        self.widths_decoder = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
       
        self.alpha=alpha
        self.beta=beta

        initialize_weights(self, init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        x = x.unsqueeze(1) # (batch_size, 1, sentence_length, embedding_dim)
        conved = [F.relu(conv(x)).squeeze(3) for conv in self.convs] # conved[i] ~ (batch_size, n_filters, sentence_length - filter_sizes[i] + 1]
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved] # pooled[i] ~ (batch_size, n_filters)
        cat = self.dropout(torch.cat(pooled, dim = 1)) # (batch_size, n_filters * len(filter_sizes))
        return cat # (batch_size, n_filters * len(filter_sizes))
    
    def embeddings_to_representation(self, x) :
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        cat = self.main_block(x) # (batch_size, n_filters * len(filter_sizes))
        return self.alpha * self.readout(cat) # (batch_size, rep_dim*)
    
    def get_activations(self, x, text_lengths: Tensor=None) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        # Embedding
        x = self.tokens_to_embeddings(x) # (batch_size, rep_dim*)
        activations = {layer_names[id(self.embedding)]: x}
        
        # Main block
        x = self.main_block(x, text_lengths=text_lengths) # (batch_size, rep_dim*)
        activations[layer_names[id(self.convs)]] = x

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


########################################################################################

class CNN1d(Feed_Forward_Neural_Network_with_Embedding):
    """
    CNN1d class
    We can also implement the above model using 1-dimensional convolutional layers,
    where the embedding dimension is the "depth" of the  filter and the number of  tokens in the sentence is the width.
    """
    def __init__(self, vocab_size, embedding_dim, n_filters, filter_sizes, output_dim, dropout=0.0, pad_idx=None, 
        widths_readout=[], activation_readout=None, bias_readout=True, bias_classifier=True, bias_cnn=True,
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None,
        alpha=1.0, beta=1.0):
        """
        vocab_size (int) : vocabulary size
        embedding_dim (int) : size of the dense word vectors
        n_filters (int) : number of filter
        filter_sizes (list) : size of the filters or kernel, is going to be [n x emb_dim] where n is the size of the n-grams.
        output_dim (int) : usually the number of classes (or 1 for binary classification)
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the classifier layer
        bias_cnn (bool) : bias or not for the CNN layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """

        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        self.convs = nn.ModuleList([nn.Conv1d(in_channels=embedding_dim, out_channels=n_filters, kernel_size=fs, bias=bias_cnn) for fs in filter_sizes])

        self.dropout = nn.Dropout(dropout)

        widths = [len(filter_sizes) * n_filters] + widths_readout + [output_dim]
        self.widths_decoder = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
       
        self.alpha=alpha
        self.beta=beta

        initialize_weights(self, init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        x = x.permute(0, 2, 1) # (batch_size, embedding_dim, sentence_length)
        conved = [F.relu(conv(x)) for conv in self.convs] # conved[i] ~ (batch_size, n_filters, sentence_length - filter_sizes[i] + 1)
        pooled = [F.max_pool1d(conv, conv.shape[2]).squeeze(2) for conv in conved] # pooled[i] ~ (batch_size, n_filters)
        cat = self.dropout(torch.cat(pooled, dim = 1)) # (batch_size, n_filters * len(filter_sizes))
        return cat # (batch_size, n_filters * len(filter_sizes))
    
    def embeddings_to_representation(self, x) :
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        cat = self.main_block(x) # (batch_size, n_filters * len(filter_sizes))
        return self.alpha * self.readout(cat) # (batch_size, rep_dim*)
    
    def get_activations(self, x, text_lengths: Tensor=None) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        # Embedding
        x = self.tokens_to_embeddings(x) # (batch_size, rep_dim*)
        activations = {layer_names[id(self.embedding)]: x}
        
        # Main block
        x = self.main_block(x, text_lengths=text_lengths) # (batch_size, rep_dim*)
        activations[layer_names[id(self.convs)]] = x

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

########################################################################################
######################################## Transformer ###################################
########################################################################################

class Tranformer4Classification(Feed_Forward_Neural_Network_with_Embedding):
    """
    Transformer
    """
    def __init__(
        self, transformer, dropout=0.0, widths_readout=[], activation_readout=None, bias_readout=True,  bias_classifier=True, 
        init_scale=None, init_params=False, type_init='normal', last_layer_zero_init=False, seed=None, 
        alpha=1.0, beta=1.0):
        """
        transformer : transformer model
        pad_idx (None, int) : If specified, the entries at padding_idx do not contribute to the gradient; therefore, the embedding vector at padding_idx is not updated during training
        dropout (float) : If non-zero, introduces a Dropout layer on the outputs of each RNN layer except the last layer
        widths_readout (list) : hidden dimensions for the readout layer
        activation_readout : activation function class for the readout layer (nn.ReLU, ...)
        bias_readout (bool) : bias or not for the readout layer
        bias_classifier (bool) : bias or not for the classifier layer
        init_scale (float) : initialization scale for the model
        beta (float) : the logit is multiplied by beta
        """
        super().__init__()
        self.embedding = self.transformer.embedding
        self.transformer = transformer
        widths = [transformer.fc.in_features] + widths_readout + [transformer.fc.out_features]

        #delattr(self.transformer, 'linear')
        self.transformer.fc = nn.Identity()

        self.widths_decoder = widths
        self.readout = make_mlp(
            widths=widths[:-1], activation_class=activation_readout, bias=bias_readout, head=[], 
            tail=([nn.Dropout(p=dropout)] if dropout>0 else []) + ([activation_readout()] if activation_readout is not None else []))
        self.fc = nn.Linear(widths[-2], widths[-1], bias=bias_classifier)
       
        self.alpha=alpha
        self.beta=beta

        initialize_weights(self, init_params, widths, self.readout, self.fc, type_init, init_scale, last_layer_zero_init, seed)

    # def get_representation(self, indices: Tensor) -> Tensor:
    #     """
    #     indices : (batch_size, sentence_length)
    #     """
    #     # NOTE : hidden_states[-1] = decoded

    #     # _, hidden_states, _, _ =  self.transformer(indices) # (n_layers+1) * (batch_size, sentence_length, embedding_dimension)
    #     # TODO : sum?
    #     # h = hidden_states[-1][:, -1, :] # (batch_size, embedding_dimension)

    #     decoded, _, _, _ =  self.transformer(indices) # (batch_size, sentence_length, embedding_dimension)
    #     # TODO : sum?
    #     h = decoded[:, -1, :] # (batch_size, embedding_dimension)

    #     return self.alpha * self.readout(h)

    def tokens_to_embeddings(self, indices: Tensor) -> Tensor:
        """
        indices : (batch_size, sentence_length)
        """
        #return self.transformer.embedding(indices) # (batch_size, sentence_length, embedding_dimension)
        return self.transformer.tokens_to_embeddings(indices) # (batch_size, sentence_length, embedding_dimension)
    
    def main_block(self, x: Tensor, text_lengths: Tensor=None) -> Tensor:
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        # NOTE : hidden_states[-1] = decoded

        # _, hidden_states, _, _ =  self.transformer.embeddings_to_representation(x) # (n_layers+1) * (batch_size, sentence_length, embedding_dim)
        # TODO : sum?
        # h = hidden_states[-1][:, -1, :] # (batch_size, embedding_dimension)

        decoded, _, _, _ =  self.transformer.embeddings_to_representation(x) # (batch_size, sentence_length, embedding_dim)
        # TODO : sum?
        h = decoded[:, -1, :] # (batch_size, embedding_dim)
        return h # (batch_size, embedding_dim)

    def embeddings_to_representation(self, x) :
        """
        x : (batch_size, sentence_length, embedding_dim)
        """
        h = self.main_block(x) # (batch_size, embedding_dim)
        return self.alpha * self.readout(h) # (batch_size, rep_dim*)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        if representation.dim() == 2 :
            representation = representation.unsqueeze(dim=1) # (batch_size, 1, rep_dim*)
        return self.beta * self.fc(representation[:,-1,:]) # (batch_size, output_dim*)
    
    def get_activations(self, x, text_lengths: Tensor=None) :
        """
        Return the activations of each layer of the network
        x : (batch_size, input_dim*)
        """

        layer_names = {id(layer): name for name, layer in self.named_modules()}

        # Embedding
        x = self.tokens_to_embeddings(x) # (batch_size, rep_dim*)
        activations = {layer_names[id(self.embedding)]: x}
        
        # Main block
        x = self.main_block(x, text_lengths=text_lengths) # (batch_size, rep_dim*)
        activations[layer_names[id(self.transformer)]] = x

        # Readout
        if len(self.widths_decoder) > 2:
            for layer in self.readout:
                x = layer(x)  # (batch_size, _*)
                activations[layer_names[id(layer)]] = x
            # Multiply the output of the readout by alpha
            activations[layer_names[id(layer)]] = self.alpha * x  # (batch_size, rep_dim*)

        # FC
        x = self.get_logits(x)  # (batch_size, output_dim*)
        activations[layer_names[id(self.fc)]] = x

        return activations

########################################################################################
########################################################################################

if __name__ == "__main__":

    vocab_size, embedding_dim, hidden_dim, output_dim = 10, 8, 7, 6 
    widths_readout = [2, 3] 

    model = RNN(vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, nonlinearity='tanh', # 'relu'
        bidirectional=False, pad_idx=None, dropout=0.0, 
        widths_readout=widths_readout, activation_readout=None, bias_readout=True, bias_classifier=True,
        init_scale=None, init_params=True, type_init='normal', last_layer_zero_init=True, seed=None,
        alpha=1.0, beta=1.0
        )

    model = LSTM(vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, 
        bidirectional=False, pad_idx=None, dropout=0.0, 
        widths_readout=widths_readout, activation_readout=None, bias_readout=True, bias_classifier=False,
        init_scale=None, init_params=True, type_init='normal', last_layer_zero_init=True, seed=None,
        alpha=1.0, beta=1.0
        )

    n_filters, filter_sizes = 2, [3]
    #model = CNN(
    model = CNN1d(
        vocab_size, embedding_dim, n_filters, filter_sizes, output_dim, dropout=0.0, pad_idx=None, 
        widths_readout=widths_readout, activation_readout=None, bias_readout=True, bias_classifier=True,
        init_scale=None, init_params=True, type_init='normal', last_layer_zero_init=True, seed=None,
        alpha=1.0, beta=1.0)

    #from transformer import Transformer
    from transformer_hg import Transformer   
    transformer = Transformer(
            n_layers=2, n_heads=2, d_model=128, multiplier=4,
            dropout=0.1, max_context_len=20, vocab_len=vocab_size, output_dim=output_dim, non_linearity="relu", bias_classifier=True).float()
    model = Tranformer4Classification(
        transformer, dropout=0.0, widths_readout=widths_readout, activation_readout=None, bias_readout=True, bias_classifier=True, 
        init_scale=None, init_params=True, type_init='normal', last_layer_zero_init=True, seed=None,
        alpha=1.0, beta=1.0)
    
    
    print(model)

    batch_size, sentence_length = 4, 5
    text = torch.randint(low=0, high=vocab_size, size=(batch_size, sentence_length)) # (batch_size, sentence_length)
    logits, h = model(text, activation=True)
    print(logits.shape, h.shape)


    activations = model.get_activations(text)
    print(activations.keys())
    for layer, activation in activations.items():
        print(f"{layer:30} : {activation.shape}")
