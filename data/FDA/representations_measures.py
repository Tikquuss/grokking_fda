import torch
import numpy as np
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def variance_explained(E, n_components=3):
    """
    Variance Explained by the First Few Principal Components
    E ~ Torch tensor of shape (bs, m, m)
    """
    # Vectorize the matrices
    # flattened_matrices = np.array([matrix.flatten() for matrix in E]) # (bs, m^2)
    flattened_matrices = E.flatten(start_dim=1, end_dim=-1).numpy() # (bs, m^2)
    pca = PCA(n_components=n_components)
    pca.fit(flattened_matrices)
    # Sum of explained variance ratios of the first few components
    return np.sum(pca.explained_variance_ratio_)

# def entropy_singular_values(E):
#     """
#     Entropy of Singular Value Distribution
#     E ~ Torch tensor of shape (bs, m, m)
#     """
#     # Stack matrices and perform SVD
#     #stacked_matrices = np.vstack([matrix.flatten() for matrix in E]) # (bs, m^2)
#     stacked_matrices = E.flatten(start_dim=1, end_dim=-1).numpy() # (bs, m^2)
#     u, s, vh = np.linalg.svd(stacked_matrices, full_matrices=False)
#     # Normalize singular values
#     normalized_singular_values = s / np.sum(s)
#     entropy = -np.sum(normalized_singular_values * np.log(normalized_singular_values))
#     return entropy

def entropy_singular_values(E):
    """
    Compute the entropy of the singular value distribution for a batch of matrices
    E: a torch tensor of shape (bs, m, m) 
    """
    # Compute the SVD for a batch of matrices
    U, S, V = torch.svd(E)  # (bs, m, m), (bs, m), (bs, m, m)

    # Normalize singular values to get probabilities
    sum_S = S.sum(dim=1, keepdim=True) # (bs, 1)
    normalized_S = S / sum_S # (bs, 1)

    # Add a small constant to avoid log(0)
    eps = 1e-10
    normalized_S = normalized_S + eps # (bs, 1)

    # Calculate entropy for each matrix
    entropy = -torch.sum(normalized_S * torch.log(normalized_S), dim=1) # (bs,)

    # Optionally, return the average entropy across all matrices
    average_entropy = torch.mean(entropy) # (bs,)
    return average_entropy.item()

def average_pairwise_distance(E):
    """
    Average Pairwise Distance
    E ~ Torch tensor of shape (bs, m, m)
    """
    # Vectorize and compute pairwise distances
    #flattened_matrices = np.array([matrix.flatten() for matrix in E]) (bs, m^2)
    flattened_matrices = E.flatten(start_dim=1, end_dim=-1).numpy() # (bs, m^2)
    distances = pdist(flattened_matrices, 'euclidean')
    return np.mean(distances)

def clustering_quality(E, n_clusters=3, n_init=10):
    """
    Clusterability
    E ~ Torch tensor of shape (bs, m, m)
    """
    #flattened_matrices = np.array([matrix.flatten() for matrix in E])
    flattened_matrices = E.flatten(start_dim=1, end_dim=-1).numpy() # (bs, m^2)
    kmeans = KMeans(n_clusters=n_clusters, n_init=n_init).fit(flattened_matrices)
    score = silhouette_score(flattened_matrices, kmeans.labels_)
    return score