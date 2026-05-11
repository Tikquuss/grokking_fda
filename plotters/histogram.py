import numpy as np
import matplotlib.pyplot as plt
from statsmodels.distributions.empirical_distribution import ECDF

import os
DIR_PATH_FIGURES="../figures"
os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

###################### Plot cdf ###################### 

def plot_cdf(samples, label = None, ax = None, fileName=None, dpf=None):
    """Plot the cumulative distributuion"""
    samples = np.sort(samples)
    y = np.arange(len(samples))/float(len(samples))
    if ax :
        ax.plot(samples, y, label=label)
        ax.grid()
    else :
        plt.plot(samples, y, label=label)
        plt.grid()
    if dpf is None : dpf=DIR_PATH_FIGURES
    if fileName is not None : plt.savefig(f"{dpf}/{fileName}"  + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    return samples, y

def get_index_cdf(samples, proba = 80):
    """0 < proba < 1"""
    assert 0 <= proba <= 1
    # Sort the data to ensure cumulative behavior matches expectation
    sorted_samples = np.sort(samples)[::-1]  # Sort descending
    # Calculate the cumulative sum
    cumulative_sum = np.cumsum(sorted_samples)
    # Calculate the total sum and find the proba% threshold
    total_sum = cumulative_sum[-1]
    p_percent_threshold = proba * total_sum
    # Find the smallest index where the cumulative sum exceeds proba% of the total
    index_p_percent = np.where(cumulative_sum >= p_percent_threshold)[0][0]
    return index_p_percent