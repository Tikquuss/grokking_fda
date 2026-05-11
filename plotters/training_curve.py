import matplotlib.pyplot as plt

from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D, HandlerTuple

#from mpl_toolkits.axes_grid.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import numpy as np

# import os
# DIR_PATH_FIGURES="../figures"
# os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

# import os, sys
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plotters.utils import get_training_phases, get_twin_axis, add_legend
from plotters.utils import FIGSIZE, LINEWIDTH, FONTSIZE

###################### Plot training curves ###################### 

def plot_training_curve(epochs, train_losses, train_accs, val_losses, val_accs, fileName=None, dpf=None, show=True, log=True):
    """Plot the training/validation losses & acc per epoch of training"""
    rows, cols = 1, 2
    figsize=(6, 4)
    figsize=(cols*figsize[0], rows*figsize[1])
    fig = plt.figure(figsize=figsize)
    type_c = '-o'
    type_c = '-'

    ax = fig.add_subplot(rows, cols, 1)
    linewidth = 0.2
    ax.plot(epochs, train_losses, type_c, label="train")
    if val_losses : ax.plot(epochs, val_losses, type_c, label="val")
    ax.tick_params(axis='y')
    ax.set_xlabel('epochs')
    ax.set_ylabel('loss')
    if log : ax.set_xscale('log')
    ax.legend()
    ax.grid()

    ax = fig.add_subplot(rows, cols, 2)
    linewidth = 0.2
    ax.plot(epochs, train_accs, type_c, label="train")
    if val_accs : ax.plot(epochs, val_accs, type_c, label="val")
    ax.tick_params(axis='y')
    ax.set_xlabel('epochs')
    ax.set_ylabel('accuracy')
    if log : ax.set_xscale('log')
    ax.legend()
    ax.grid()

    if fileName is not None :
        if dpf is None : dpf=DIR_PATH_FIGURES
        os.makedirs(dpf, exist_ok=True)
        plt.savefig(f"{dpf}/{fileName}"  + '.pdf', dpi=300, bbox_inches='tight', format='pdf')

    if show : plt.show()

###################### Goods plots ###################### 

def plot_times_function(ax, t_1, t_2, t_3, t_4, log):

    for t in [t_1, t_2, t_3, t_4] :
        if t is None : continue
        ax.axvline(x=t, ymin=0.01, ymax=1., color='b', linestyle='--', lw=1.)
        ax.plot([t, t], [0, 0], 'o', color='b')

    for t, lab in zip([t_1, t_2, t_3, t_4], ['t_1', 't_2', 't_3', 't_4']) :
        if t is None : continue
        a = -0.05 # bottom
        a = 1.15 # top
        ax.text(t, a, f"${lab}$", ha='center', va='top', color="b", fontsize=20)

    ########### Arrow
    if (t_2 is not None) and (t_4 is not None) : 
        y_position = 0.5
        # Drawing a two-sided arrow
        ax.annotate('', xy=(t_2, y_position), xytext=(t_4, y_position), arrowprops=dict(arrowstyle='<->', lw=2))
        # Adding a label above the arrow
        mid_x = (t_2 + t_4) / 2
        if log : mid_x = np.exp((np.log(t_2) + np.log(t_4)) / 2)
        ax.text(mid_x, y_position, r'$\Delta t_{gen}$', va='bottom', ha='center', fontsize=20)

    #ax2.set_ylim(0.5, 1.5)  # Adjust y-axis limits for better visibility

# def plot_loss_accs(ax, all_steps, train_losses, test_losses, train_accs=None, test_accs=None,
#                     do_twin_ax=True, ax2=None,
#                     # https://matplotlib.org/stable/tutorials/colors/colors.html
#                     color_1='tab:blue', # #1f77b4
#                     color_2='tab:red', # #d62728
#                     linewidth_1=3., linewidth_2=3.,
#                     show_x_label=True, show_y_label_1=True, show_y_label_2=True,
#                     plot_times=True, min_acc=0.05, max_acc=0.99,
#                     log=True):
#     """Plot the training/validation losses & acc per steps of training"""
#     plot_accs = (train_accs is not None) or (test_accs is not None)

#     if do_twin_ax :
#         _, ax1, ax2 = get_twin_axis(ax, color_1, color_2, no_twin=not plot_accs)
#     else :
#         ax1 = ax
#         if ax2 is None : ax2 = ax

#     epochs = list(range(len(train_losses)))
#     fontsize = 15
#     ax1.plot(all_steps, train_losses, '-', color=color_1, lw=linewidth_1)
#     ax1.plot(all_steps, test_losses, '--', color=color_1, lw=linewidth_1)
#     # if show_x_label : ax1.set_xlabel("Training steps ($t$)", fontsize=fontsize)
#     # if show_y_label_1 : ax1.set_ylabel("Loss $(\mathcal{L})$", color=color_1, fontsize=fontsize)
#     if show_x_label : ax1.set_xlabel("Training steps", fontsize=fontsize)
#     if show_y_label_1 : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
#     ax1.tick_params(axis='y', colors=color_1, labelsize='x-large')
#     ax1.tick_params(axis='x', labelsize='x-large')
#     # ax1.legend()
#     # ax1.set_title("xxx", fontsize=fontsize)

#     if train_accs is not None:
#         ax2.plot(all_steps, train_accs, '-', color=color_2, lw=linewidth_2)
#     if test_accs is not None:
#         ax2.plot(all_steps, test_accs, '--', color=color_2, lw=linewidth_2)
#     if plot_accs :
#         #if show_x_label : ax2.set_xlabel("Training steps ($t$)", fontsize=fontsize)
#         #if show_y_label_2 : ax2.set_ylabel("Accuracy $(\mathcal{A})$", color=color_2, fontsize=fontsize)
#         if show_x_label : ax2.set_xlabel("Training steps", fontsize=fontsize)
#         if show_y_label_2 : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
#         ax2.tick_params(axis='y', colors=color_2, labelsize='x-large')
#         ax2.tick_params(axis='x', labelsize='x-large')
#         # ax2.legend()
#         # ax2.set_title("xxx", fontsize=fontsize)

#     # Times
#     if plot_times :
#         t_1, t_2, t_3, t_4 = get_training_phases(all_steps, train_accs, test_accs, min_acc, max_acc)
#         print(t_1, t_2, t_3, t_4)
#         plot_times_function(ax2, t_1, t_2, t_3, t_4, log)

#     ########### log scale

#     if log : ax2.set_xscale('log')
#     #ax2.set_yscale('log')

#     # Create a single legend for line styles
#     lw = (linewidth_1+linewidth_2)/2
#     legend_elements = [Line2D([0], [0], color='k', lw=lw, linestyle='-', label='Train'),
#                       Line2D([0], [0], color='k', lw=lw, linestyle='--', label='Test')]
#     ax1.legend(handles=legend_elements, fontsize=15)

#     return ax1, ax2


def plot_loss_accs(ax, all_steps, train_losses=None, test_losses=None, train_accs=None, test_accs=None,
                    do_twin_ax=True, ax2=None,
                    # https://matplotlib.org/stable/tutorials/colors/colors.html
                    color_1='tab:blue', # #1f77b4
                    color_2='tab:red', # #d62728
                    linewidth_1=LINEWIDTH, linewidth_2=LINEWIDTH, fontsize=FONTSIZE,
                    show_x_label=True, show_y_label_1=True, show_y_label_2=True,
                    plot_times=True, min_acc=0.05, max_acc=0.99,
                    log=True):
    """Plot the training/validation losses & acc per steps of training"""
    plot_accs = (train_accs is not None) or (test_accs is not None)
    plot_losses = (train_losses is not None) or (test_losses is not None) 

    plot_type_train, plot_type_test = '-', '--'
    color_1_train, color_1_test = color_1, color_1
    color_2_train, color_2_test = color_2, color_2

    if do_twin_ax :
        if plot_accs : 
            _, ax1, ax2 = get_twin_axis(ax, color_1, color_2, no_twin=False)
        else :
            color_1_test = color_2
            plot_type_train, plot_type_test = '-', '-'

            color_1, color_2 = "k", "k"
            _, ax1, ax2 = get_twin_axis(ax, color_1="k", color_2="k", no_twin=True)
           
    else :
        ax1 = ax
        if ax2 is None : ax2 = ax

    if not plot_losses:
        ax2 = ax1
        color_2_train = color_1_train
        plot_type_test = plot_type_train


    if train_losses is not None :
        ax1.plot(all_steps, train_losses, plot_type_train, color=color_1_train, lw=linewidth_1, label="Train")
    if test_losses is not None :
        ax1.plot(all_steps, test_losses, plot_type_test, color=color_1_test, lw=linewidth_1, label="Test")
    if plot_losses :
        # if show_x_label : ax1.set_xlabel("Training steps ($t$)", fontsize=fontsize)
        # if show_y_label_1 : ax1.set_ylabel("Loss $(\mathcal{L})$", color=color_1, fontsize=fontsize)
        if show_x_label : ax1.set_xlabel("Training steps", fontsize=fontsize)
        if show_y_label_1 : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
        ax1.tick_params(axis='y', colors=color_1, labelsize='x-large')
        ax1.tick_params(axis='x', labelsize='x-large')
        # ax1.legend()
        # ax1.set_title("xxx", fontsize=fontsize)

    if train_accs is not None:
        ax2.plot(all_steps, train_accs, plot_type_train, color=color_2_train, lw=linewidth_2)
    if test_accs is not None:
        ax2.plot(all_steps, test_accs, plot_type_test, color=color_2_test, lw=linewidth_2)
    if plot_accs :
        #if show_x_label : ax2.set_xlabel("Training steps ($t$)", fontsize=fontsize)
        #if show_y_label_2 : ax2.set_ylabel("Accuracy $(\mathcal{A})$", color=color_2, fontsize=fontsize)
        if show_x_label : ax2.set_xlabel("Training steps", fontsize=fontsize)
        if show_y_label_2 : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
        ax2.tick_params(axis='y', colors=color_2, labelsize='x-large')
        ax2.tick_params(axis='x', labelsize='x-large')
        # ax2.legend()
        # ax2.set_title("xxx", fontsize=fontsize)

    ax = ax2 if plot_accs else ax1
  
    # Times
    if plot_times :
        t_1, t_2, t_3, t_4 = get_training_phases(all_steps, train_accs, test_accs, min_acc, max_acc)
        print(t_1, t_2, t_3, t_4)
        plot_times_function(ax, t_1, t_2, t_3, t_4, log)

    ########### log scale
    
    if log : ax.set_xscale('log')
    #ax.set_yscale('log')

    if plot_accs :
        # Create a single legend for line styles
        lw = (linewidth_1+linewidth_2)/2
        c1=c2='k'
        if not plot_losses: c1, c2 = color_2_train, color_2_test
        legend_elements = [Line2D([0], [0], color=c1, lw=lw, linestyle=plot_type_train, label='Train'),
                          Line2D([0], [0], color=c2, lw=lw, linestyle=plot_type_test, label='Test')]
        ax1.legend(handles=legend_elements, fontsize=fontsize)
    else :
        ax1.legend(fontsize=fontsize)

    return ax1, ax2
