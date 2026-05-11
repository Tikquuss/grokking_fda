import torch
import torch.nn as nn

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.mlp import Feed_Forward_Neural_Network

########################################################################################
########################################################################################

class VectorQuantizer(nn.Module):
    """
    Discretization for latent vectors.

    Adapted from https://github.com/MishaLaskin/vqvae/blob/master/models/quantizer.py

    Inputs:
    - n_segments : number of segments
    - n_codebooks : number of codebooks
    - hidden_dim : hidden dimension of the input
    - codebook_size : size of each vector in the codebooks ==  hidden_dim // n_segments
    - beta : commitment cost used in loss term, beta * ||z_e(x)-sg[e]||^2
    """

    def __init__(self, n_segments, n_codebooks, hidden_dim, beta):
        super(VectorQuantizer, self).__init__()
        self.n_segments = n_segments
        self.n_codebooks = n_codebooks
        self.hidden_dim = hidden_dim
        assert hidden_dim%n_segments == 0
        self.codebook_size = hidden_dim // n_segments
        self.beta = beta

        self.embedding = nn.Embedding(self.n_codebooks, self.codebook_size)
        #self.embedding = nn.Linear(self.codebook_size, self.n_codebooks, bias=False)
        self.embedding.weight.data.uniform_(-1.0 / self.n_codebooks, 1.0 / self.n_codebooks)

    def forward(self, z):
        """
        Inputs the embedding z and maps it to a discrete one-hot vector that is the index of the closest embedding vector e_j
        z (continuous) -> z_q (discrete)

        z.shape = (batch_size, dim_1, ..., dim_n, hidden_dim)
        * Examples :
          * embedding for token in a sequence ... : z.shape = (batch_size, seq_length, embedding_dim)
          * features from images : z.shape = (batch_size, height, width, n_channels)
        """
        z_flattened = z.reshape(-1, self.codebook_size) # (batch_size*dim_1*...*dim_n*n_segments, codebook_size=hidden_dim//n_segments)

        # distances from z to embeddings e_j : (z - e)^2 = z^2 - 2 e * z + e^2
        distances = torch.sum(z_flattened**2, dim=1, keepdim=True) \
                    - 2 * torch.matmul(z_flattened, self.embedding.weight.t()) \
                    + torch.sum(self.embedding.weight**2, dim=1) # (batch_size*dim_1*...*dim_n*n_segments, n_codebooks)

        # find closest encodings
        min_encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1) # (batch_size*dim_1*...*dim_n*n_segments, 1)
        # create a null tensor, fill the positions corresponding to the chosen e_i with 1s
        min_encodings = torch.zeros(min_encoding_indices.shape[0], self.n_codebooks).to(z.device) # (batch_size*dim_1*...*dim_n*n_segments, n_codebooks)
        min_encodings.scatter_(1, min_encoding_indices, 1)

        # get quantized latent vectors
        z_q = torch.matmul(min_encodings, self.embedding.weight) # (batch_size*dim_1*...*dim_n*n_segments, n_codebooks)
        # concatenate the segments
        z_q = z_q.view(z.shape) # (batch_size, dim_1, ..., dim_n, hidden_dim)

        # compute loss for embedding
        loss = torch.mean((z_q.detach()-z)**2) + self.beta * torch.mean((z_q - z.detach())**2)

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # perplexity
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        return loss, z_q, perplexity, min_encodings, min_encoding_indices

########################################################################################
########################################################################################

class ModelVQ(Feed_Forward_Neural_Network):
    """
    VQ model with a Feed Forward Neural Network
    """
    def __init__(model:Feed_Forward_Neural_Network, vq_model:VectorQuantizer):
        """
        model (nn.Module) : model
        vq_model (nn.Module) : vq model
        """
        super().__init__()
        self.model = model
        self.vq_model = vq_model

    def get_representation(self, x) :
        """
        x : (batch_size, input_dim*)
        """
        h = self.model.get_representation(x) # (batch_size, rep_dim*)
        vq_loss, h, _, _, _ = self.vq_model(h)
        return h, vq_loss # (batch size, out dim)

    def get_logits(self, representation) :
        """
        representation : (batch_size, rep_dim*)
        """
        return self.beta * self.model.fc(representation) # (batch_size, output_dim*)

    def forward(self, x, activation=False):
        """
        x : (batch size, input_dim*)
        """
        h, vq_loss = self.get_representation(x) # (batch_size, rep_dim*)
        logits = self.get_logits(h) # (batch_size, output_dim*)
        if activation : return logits, h, vq_loss
        return logits, vq_loss

########################################################################################
########################################################################################

if __name__ == "__main__":
    n_segments = 2 # Number of segments
    hidden_dim = 4 # Hidden Dim
    n_codebooks = 3
    beta = 1.0

    vq_model = VectorQuantizer(n_segments, n_codebooks, hidden_dim, beta)

    batch_size = 3
    seq_length = 2
    z = torch.randn(batch_size, seq_length, hidden_dim)
    loss, z_q, perplexity, min_encodings, min_encoding_indices = vq_model(z)
    print(loss)
    print(z_q.shape)
    print(z_q)
    print(perplexity)