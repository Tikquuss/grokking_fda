import os
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
#print(default_colors)


# Set the working directory to the parent directory of your top-level package
import os, sys
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
#sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))
from plotters.utils import get_twin_axis, FIGSIZE, LINEWIDTH, FIGSIZE_SMALL, FIGSIZE_LARGE, FIGSIZE_MEDIUM, FONTSIZE, LABEL_FONTSIZE, TICK_LABEL_FONTSIZE, MARKERSIZE
from plotters.img_show import custom_imshow


def plot_representation_metrics(
    ax, all_prob_metrics, # {'steps':[], 'train': {'L_rep': [], 'A_rep': []}, 'test': {'L_rep': [], 'A_rep': []}, 'total': {'L_rep': [], 'A_rep': []}}
    ax2=None, statistics=None,  # {'all_steps':[], 'train': {'loss': [], 'accuracy': []}, 'test': {'loss': [], 'accuracy': []}}
    key1='A_rep', key2='accuracy',
    color_1='tab:blue', # #1f77b4
    color_2='tab:red', # #d62728
    color_1_plot=None,
    linewidth_1=LINEWIDTH, linewidth_2=LINEWIDTH, fontsize=FONTSIZE,
    show_x_label=True, show_y_label_1=True, show_y_label_2=True,
    log_x=False, log_y=False,
    ):
    #_, ax, _ = get_twin_axis(ax=ax, no_twin=True)
    if ax2 is None : 
        _, ax, ax2 = get_twin_axis(ax=ax, color_1=color_1, color_2=color_2, no_twin=False)

    max_T = None
    if color_1_plot is None : color_1_plot = color_1
    #ax.plot(all_prob_metrics['steps'][:max_T], all_prob_metrics['train'][key1][:max_T], label=f'Probe Train {key1}', color=color_1_plot, linewidth=LINEWIDTH)
    #ax.plot(all_prob_metrics['steps'][:max_T], all_prob_metrics['test'][key1][:max_T], label=f'Probe Test {key1}', color=color_1_plot, linewidth=LINEWIDTH)
    ax.plot(all_prob_metrics['steps'][:max_T], all_prob_metrics['total'][key1][:max_T], label=f'Probe Total {key1}', color=color_1_plot, linewidth=LINEWIDTH)
    ax.set_xlabel('Steps', fontsize=LABEL_FONTSIZE)
    key1_label = '$\mathcal{A}_{\\text{rep}}$' if key1=='A_rep' else '$\mathcal{L}_{\\text{rep}}$'
    ax.set_ylabel(f'{key1_label}', color=color_1, fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis='x', labelsize=TICK_LABEL_FONTSIZE)
    ax.tick_params(axis='y', labelcolor=color_1, labelsize=TICK_LABEL_FONTSIZE)
    #ax.set_title('{k} and Model Accuracy vs Steps')
    #ax.legend(loc='upper left')
    if log_x : ax.set_xscale('log')
    if log_y : ax.set_yscale('log')
    
    if statistics is None : return ax, None

    key2_label='Loss' if key2=='loss' else 'Accuracy'
    ax2.plot(statistics['all_steps'][:max_T], statistics['train'][key2][:max_T], "--" ,  label=f'Train {key2_label}', color=color_2, linewidth=LINEWIDTH)
    ax2.plot(statistics['all_steps'][:max_T], statistics['test'][key2][:max_T], "-", label=f'Test {key2_label}', color=color_2, linewidth=LINEWIDTH)
    ax2.set_ylabel(f"{key2_label}", color=color_2, fontsize=LABEL_FONTSIZE)
    ax2.tick_params(axis='y', labelcolor=color_2, labelsize=TICK_LABEL_FONTSIZE)
    #ax2.legend(loc='upper right')
    if log_y : ax2.set_yscale('log')
    return ax, ax2