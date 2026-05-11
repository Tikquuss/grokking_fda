import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D, HandlerTuple

#from mpl_toolkits.axes_grid.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from collections import defaultdict
import os

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.utils import create_data_loader
from trainers.trainer import run_experiments
from trainers.utils import get_extrema_performance_steps
from plotters.utils import get_twin_axis, add_legend
from plotters.utils import FIGSIZE, LINEWIDTH, FONTSIZE


#import os
DIR_PATH_FIGURES="../figures"

########################################################################################
########################################################################################

def scale_random(args):
    """
    args = {
        "run_experiments": Callable,  # Callable to run the experiments
        "T": int, # Number of trials
        "M": int, # Number of models per trials
        "fractions": list, # Fractions of training data to consider
        "data_seed": int, # Seed for data selection

        "X_train" : torch.Tensor,  # Training data
        "y_train" : torch.Tensor,  # Training labels
        "X_test" : torch.Tensor,  # Test/Val data
        "y_test" : torch.Tensor,  # Test/Val labels
        "batch_size":  int,  # Batch size
        "eval_batch_size" : int,  # Evaluation batch size

        "init_scale": float,  # Float value for the initialization scale
        "exp_dir": str,  # Experiment directory path ("/path/to/experiment")
        "fileName": str,  # Filename (CNN, MLP, etc.)
        "exp_id": object,  # Experiment ID (e.g., 0, 1, etc.)
        "device": str ,  # device (cpu, cuda, cuda:0, etc)
        "get_exp_name_function": Callable,  # Function to get the experiment name
        "create_model": Callable,  # Callable to create the model
        "optimizer_str": str,  # Optimizer name and params (e.g., 'sgd,lr=0.1,momentum=0,weight_decay=0.1')
        "scheduler_str": str,  # Scheduler name and params (e.g., 'step_lr,step_size=30,gamma=0.1')
        "criterion_str": str,  # Loss criterion (eg., 'cross_entropy')
        "get_loss": get_loss,  # Callable to get the loss
        "eval_model": eval_model,  # Callable to evaluate the model
        "n_epochs": int,  # Number of training epochs
        "update_function": Callable(default=basic_update_function),  # Update function
        "get_other_metrics": Callable(default=None),  # Callable for additional metrics, if needed
        "seed": int(default=0),  # Seed for reproducibility
        "eval_first": int(default=1),  # Number of consecutive evaluation step at the beginning of training
        "eval_period": int(default=1),  # Evaluation frequency
        "print_step": int(default=1),  # Print frequency
        "save_model_step": int(default=1),  # Step interval to save model checkpoints
        "save_statistic_step": int(default=1),  # Step interval to statistics (train/test loss, accuracy, etc.)
        "early_stopping_str": str(default=""),  # Early stopping configuration (if applicable)
        "loss_threshod": float(default=1e-6),  # Threshold for loss in the regression case

        "min_acc": float (default=0.05), # Minimum accuracy to compute the training  phases (confusion, memorization, comprehension, etc)
        "max_acc": float (default=0.99), # Maximum accuracy to compute the training  phases (confusion, memorization, comprehension, etc) 
        "just_files": bool (default=True), # Whether to return just the files or the whole model 
        "best_metric" : str (default="accuracy"), # Metric to select the best model

        "verbose": bool(default=True),  # Verbosity of the training
        "show": bool(default=True),  # Whether to show plots or not
        "log": bool(default=False),  # Whether to plot the loss in log scale or not
    }
    """
    show = args.get('show', True)
    args['show'] = False

    exp_dir = os.path.join(args['exp_dir'], "random")

    # Collect performance metrics
    performance_metrics = defaultdict(lambda: defaultdict(list))

    N_train = len(args['X_train'])
    
    T, M, data_seed = args['T'], args['M'], args.get("data_seed", None)
    for t in range(T):
        print(f"Trial {t+1}/{T}")
        # Generate new dataset for each trial
        for r in args["fractions"]:
            print(f"Trial {t+1}/{T}, r={r}")
            N_train_current = int(N_train * r)
            args['exp_dir'] = os.path.join(exp_dir, f"t={t}_r={r}") 

            for m_ in range(M):
                print(f"Trial {t+1}/{T}, r={r}, trial {m_+1}/{M}")
                args['exp_id'] = m_

                # Generate different subsets of data for each model
                if data_seed is not None :
                    subset_seed = data_seed + t * 100 + m_
                    rng = np.random.default_rng(subset_seed)
                    indices = rng.permutation(N_train)[:N_train_current]
                else:
                    indices = np.random.permutation(N_train)[:N_train_current]
         
                args['train_loader'], args['train_loader_for_eval'], args['test_loader'] = create_data_loader(
                    args['X_train'][indices], args['y_train'][indices], 
                    args['X_test'], args['y_test'], batch_size=args['batch_size'], eval_batch_size=args['eval_batch_size'], verbose=False)
                
                args_, model, all_metrics = args["run_experiments"](args)

                performances = get_extrema_performance_steps(all_metrics)
                for k, v in performances.items():
                    performance_metrics[r][k].append(v)

    ## save
    fileName = f"scaling_performance_order=random_selection=random"
    torch.save(dict(performance_metrics), os.path.join(exp_dir, f"{fileName}.pth"))

    # TODO : 'log_y_1' in args and docstring
    plot_performances_vs_datasize(
        args["fractions"], performance_metrics, do_twin_ax=True, log_y_1=args.get('log_y_1', False), log_y_time=args.get('log_y_time', False),
        x_label='Training Data Size Fraction', show=show, fileName=fileName, dpf=exp_dir)

    return performance_metrics

########################################################################################
########################################################################################

def scale_order(args):
    """
    args = {
        "run_experiments": Callable,  # Callable to run the experiments
        "T": int, # Number of trials
        "M": int, # Number of models per trials
        "fractions": list, # Fractions of training data to consider
        "data_seed": int, # Seed for data selection
        data_frequencies : np.array, # Data frequencies (same length as the training data)
        ascending : bool, # Whether to sort the data in ascending order or in descending order
        random_selection : bool, # Whether to select the data randomly at each trial or not

        "X_train" : torch.Tensor,  # Training data
        "y_train" : torch.Tensor,  # Training labels
        "X_test" : torch.Tensor,  # Test/Val data
        "y_test" : torch.Tensor,  # Test/Val labels
        "batch_size":  int,  # Batch size
        "eval_batch_size" : int,  # Evaluation batch size

        "init_scale": float,  # Float value for the initialization scale
        "exp_dir": str,  # Experiment directory path ("/path/to/experiment")
        "fileName": str,  # Filename (CNN, MLP, etc.)
        "exp_id": object,  # Experiment ID (e.g., 0, 1, etc.)
        "device": str ,  # device (cpu, cuda, cuda:0, etc)
        "get_exp_name_function": Callable,  # Function to get the experiment name
        "create_model": Callable,  # Callable to create the model
        "optimizer_str": str,  # Optimizer name and params (e.g., 'sgd,lr=0.1,momentum=0,weight_decay=0.1')
        "scheduler_str": str,  # Scheduler name and params (e.g., 'step_lr,step_size=30,gamma=0.1')
        "criterion_str": str,  # Loss criterion (eg., 'cross_entropy')
        "get_loss": get_loss,  # Callable to get the loss
        "eval_model": eval_model,  # Callable to evaluate the model
        "n_epochs": int,  # Number of training epochs
        "update_function": Callable(default=basic_update_function),  # Update function
        "get_other_metrics": Callable(default=None),  # Callable for additional metrics, if needed
        "seed": int(default=0),  # Seed for reproducibility
        "eval_first": int(default=1),  # Number of consecutive evaluation step at the beginning of training
        "eval_period": int(default=1),  # Evaluation frequency
        "print_step": int(default=1),  # Print frequency
        "save_model_step": int(default=1),  # Step interval to save model checkpoints
        "save_statistic_step": int(default=1),  # Step interval to statistics (train/test loss, accuracy, etc.)
        "early_stopping_str": str(default=""),  # Early stopping configuration (if applicable)
        "loss_threshod": float(default=1e-6),  # Threshold for loss in the regression case

        "min_acc": float (default=0.05), # Minimum accuracy to compute the training  phases (confusion, memorization, comprehension, etc)
        "max_acc": float (default=0.99), # Maximum accuracy to compute the training  phases (confusion, memorization, comprehension, etc) 
        "just_files": bool (default=True), # Whether to return just the files or the whole model 
        "best_metric" : str (default="accuracy"), # Metric to select the best model

        "verbose": bool(default=True),  # Verbosity of the training
        "show": bool(default=True),  # Whether to show plots or not
        "log": bool(default=False),  # Whether to plot the loss in log scale or not
    }
    """
    show = args.get('show', True)
    args['show'] = False

    exp_dir = os.path.join(args['exp_dir'], 'ascending' if args['ascending'] else 'descending')

    # Collect performance metrics
    performance_metrics = defaultdict(lambda: defaultdict(list))

    N_train = len(args['X_train'])
    
    T, M, data_seed = args['T'], args['M'], args.get("data_seed", None)

    data_frequencies = torch.from_numpy(args['data_frequencies']) 
    if args['random_selection'] :
        ## 1 : Normalize the probabilities and draw indices according to the probabilities
        probabilities = data_frequencies / data_frequencies.sum()
    else :
        ## 2 : or sorted the training data
        sorted_indices = torch.argsort(data_frequencies, descending=not args['ascending'])
        X_train_full_sorted, y_train_full_sorted = args['X_train'][sorted_indices], args['y_train'][sorted_indices]

    for t in range(T):
        print(f"Trial {t+1}/{T}")
        # Generate new dataset for each trial
        for r in args["fractions"]:
            print(f"Trial {t+1}/{T}, r={r}")
            N_train_current = int(N_train * r)
            args['exp_dir'] = os.path.join(exp_dir, f"t={t}_r={r}") 

            for m_ in range(M):
                print(f"Trial {t+1}/{T}, r={r}, trial {m_+1}/{M}")
                args['exp_id'] = m_

                # Generate different subsets of data for each model
                if args['random_selection'] :
                    ## 1 : Draw indices according to the probabilities
                    if data_seed is not None:
                        subset_seed = data_seed + t * 100 + m_
                        generator = torch.Generator().manual_seed(subset_seed)
                        indices = torch.multinomial(probabilities, N_train_current, replacement=False, generator=generator)
                    else:
                        indices = torch.multinomial(probabilities, N_train_current, replacement=False)
                    X_train_m = args['X_train'][indices]
                    y_train_m = args['y_train'][indices]
                else :
                    ## 2 : Pick the first
                    X_train_m = X_train_full_sorted[:N_train_current]
                    y_train_m = y_train_full_sorted[:N_train_current]

                args['train_loader'], args['train_loader_for_eval'], args['test_loader'] = create_data_loader(
                    X_train_m, y_train_m, 
                    args['X_test'], args['y_test'], batch_size=args['batch_size'], eval_batch_size=args['eval_batch_size'], verbose=False)
                
                args_, model, all_metrics = args['run_experiments'](args)

                performances = get_extrema_performance_steps(all_metrics)
                for k, v in performances.items():
                    performance_metrics[r][k].append(v)

    ## save
    fileName = f"scaling_performance_order={'ascending' if args['ascending'] else 'descending'}"
    fileName += f"_selection={'random' if args['random_selection'] else 'deterministic'}"
    torch.save(dict(performance_metrics), os.path.join(exp_dir, f"{fileName}.pth"))

    # TODO : 'log_y_1' in args and docstring
    plot_performances_vs_datasize(
        args["fractions"], performance_metrics, do_twin_ax=True, log_y_1=args.get('log_y_1', False), log_y_time=args.get('log_y_time', False),
        x_label='Training Data Size Fraction', show=show, fileName=fileName, dpf=exp_dir)

    return performance_metrics

########################################################################################
########################################################################################

def scale_all(args):
    """
    args = {
        scenarios : dict, # Dictionary of scenarios to consider, eg., {'Random':'load', 'Ascending':'train', 'Descending':'train'}
        "run_experiments": Callable,  # Callable to run the experiments
        "T": int, # Number of trials
        "M": int, # Number of models per trials
        "fractions": list, # Fractions of training data to consider
        "data_seed": int, # Seed for data selection
        data_frequencies : np.array, # Data frequencies (same length as the training data)
        ascending : bool, # Whether to sort the data in ascending order or in descending order
        random_selection : bool, # Whether to select the data randomly at each trial or not

        "X_train" : torch.Tensor,  # Training data
        "y_train" : torch.Tensor,  # Training labels
        "X_test" : torch.Tensor,  # Test/Val data
        "y_test" : torch.Tensor,  # Test/Val labels
        "batch_size":  int,  # Batch size
        "eval_batch_size" : int,  # Evaluation batch size

        "init_scale": float,  # Float value for the initialization scale
        "exp_dir": str,  # Experiment directory path ("/path/to/experiment")
        "fileName": str,  # Filename (CNN, MLP, etc.)
        "exp_id": object,  # Experiment ID (e.g., 0, 1, etc.)
        "device": str ,  # device (cpu, cuda, cuda:0, etc)
        "get_exp_name_function": Callable,  # Function to get the experiment name
        "create_model": Callable,  # Callable to create the model
        "optimizer_str": str,  # Optimizer name and params (e.g., 'sgd,lr=0.1,momentum=0,weight_decay=0.1')
        "scheduler_str": str,  # Scheduler name and params (e.g., 'step_lr,step_size=30,gamma=0.1')
        "criterion_str": str,  # Loss criterion (eg., 'cross_entropy')
        "get_loss": get_loss,  # Callable to get the loss
        "eval_model": eval_model,  # Callable to evaluate the model
        "n_epochs": int,  # Number of training epochs
        "update_function": Callable(default=basic_update_function),  # Update function
        "get_other_metrics": Callable(default=None),  # Callable for additional metrics, if needed
        "seed": int(default=0),  # Seed for reproducibility
        "eval_first": int(default=1),  # Number of consecutive evaluation step at the beginning of training
        "eval_period": int(default=1),  # Evaluation frequency
        "print_step": int(default=1),  # Print frequency
        "save_model_step": int(default=1),  # Step interval to save model checkpoints
        "save_statistic_step": int(default=1),  # Step interval to statistics (train/test loss, accuracy, etc.)
        "early_stopping_str": str(default=""),  # Early stopping configuration (if applicable)
        "loss_threshod": float(default=1e-6),  # Threshold for loss in the regression case

        "min_acc": float (default=0.05), # Minimum accuracy to compute the training  phases (confusion, memorization, comprehension, etc)
        "max_acc": float (default=0.99), # Maximum accuracy to compute the training  phases (confusion, memorization, comprehension, etc) 
        "just_files": bool (default=True), # Whether to return just the files or the whole model 
        "best_metric" : str (default="accuracy"), # Metric to select the best model

        "verbose": bool(default=True),  # Verbosity of the training
        "show": bool(default=True),  # Whether to show plots or not
        "log": bool(default=False),  # Whether to plot the loss in log scale or not
    }
    """

    show = args.get('show', True)
    args['show'] = False

    exp_dir = args['exp_dir']

    scenarios = args.get('scenarios', {})
    s_keys = scenarios.keys()
    for s in ['Random', 'Ascending', 'Descending']:
        if s not in s_keys: scenarios[s] = None

    all_performance_metrics = {}

    if scenarios.get('Random', '')=='load' :
        perf_fileName = f"scaling_performance_order=random_selection=random"
        f = os.path.join(exp_dir, 'random',  f"{perf_fileName}.pth")
        assert os.path.isfile(f), 'Make sure this file exists : {f}'
        all_performance_metrics["Random"] = torch.load(f)
    elif scenarios.get('Random', '')=='train' :
        print("*"*20, "Random", "*"*20)
        args['exp_dir'] = exp_dir # It may have been changed in the previous scenario
        all_performance_metrics["Random"] = scale_random(args)
        
    if scenarios.get('Ascending', '')=='load' :
        perf_fileName = f"scaling_performance_order=ascending_selection={'random' if args['random_selection'] else 'deterministic'}"
        f = os.path.join(exp_dir, 'ascending', f"{perf_fileName}.pth")
        assert os.path.isfile(f), 'Make sure this file exists : {f}'
        all_performance_metrics["Ascending"] = torch.load(f)
    elif scenarios.get('Ascending', '')=='train' :
        print("*"*20, "Ascending", "*"*20)
        args['ascending'] = True
        args['exp_dir'] = exp_dir # It may have been changed in the previous scenario
        all_performance_metrics["Ascending"] = scale_order(args)

    if scenarios.get('Descending', '')=='load' :
        perf_fileName = f"scaling_performance_order=descending_selection={'random' if args['random_selection'] else 'deterministic'}"
        f = os.path.join(exp_dir, 'descending', f"{perf_fileName}.pth")
        assert os.path.isfile(f), 'Make sure this file exists : {f}'
        all_performance_metrics["Descending"] = torch.load(f)
    elif scenarios.get('Descending', '')=='train' :
        print("*"*20, "Descending", "*"*20)
        args['ascending'] = False
        args['exp_dir'] = exp_dir # It may have been changed in the previous scenario
        all_performance_metrics["Descending"] = scale_order(args)
    
    fileName = f"scaling_performance_comparative_selection={'random' if args['random_selection'] else 'deterministic'}"

    # TODO : 'log_y_1' in args and docstring
    if args.get('plot', True) :
        rows, cols = 1, 2
        figsize=FIGSIZE 
        fontsize=FONTSIZE
        for i, plot_function in enumerate([plot_performances_vs_datasize_comparative_1, plot_performances_vs_datasize_comparative_2]):
            fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
            # Plot performances
            ax = fig.add_subplot(rows, cols, 1)
            plot_function(ax, args['fractions'], all_performance_metrics, training=False, log_y_1=args.get('log_y_1', False))
            ax.set_title('Test', fontsize=fontsize)
            #
            ax = fig.add_subplot(rows, cols, 2)
            plot_function(ax, args['fractions'], all_performance_metrics, training=True, log_y_1=args.get('log_y_1', False))
            ax.set_title('Training', fontsize=fontsize)
            # title
            fig.suptitle('Model Performance vs Training Data Size', fontsize=fontsize)

            # Adjust layout at the end
            fig.tight_layout()
            # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
            plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)
            
            # Save
            plt.savefig(os.path.join(exp_dir, f"scaling_{args['fileName']}_{i}.pdf"), dpi=300, bbox_inches='tight', format='pdf')
            # Show
            #plt.show()
        
        if show : plt.show()
        else : plt.close()

    return all_performance_metrics

########################################################################################
########################################################################################

def load_all_performance(exp_dir, random_selection):
    fileName_dic = {
        "Random":f"scaling_performance_order=random_selection=random",
        "Ascending": f"scaling_performance_order=ascending_selection={'random' if random_selection else 'deterministic'}",
        "Descending":f"scaling_performance_order=descending_selection={'random' if random_selection else 'deterministic'}"
    }
    all_performance_metrics = {}
    for scenario, fileName in fileName_dic.items():
        f = os.path.join(exp_dir, f"{fileName}.pth")
        if os.path.isfile(f):
            all_performance_metrics[scenario] = torch.load(f)
    return all_performance_metrics

########################################################################################

#import os
def load_all_performance_old(exp_dir):
    fileName_dic = {
        "Random":f"performance_metrics_random_order",
        "Ascending": f"performance_metrics_feature_ascending",
        "Descending":f"performance_metrics_feature_descending"
    }
    all_performance_metrics = {}
    for scenario, fileName in fileName_dic.items():
        f = os.path.join(exp_dir, f"{fileName}")
        print(f)
        if os.path.isfile(f):
            all_performance_metrics[scenario] = torch.load(f)
    return all_performance_metrics
    
########################################################################################
########################################################################################

def calculate_mean_and_std(performance_metrics, fractions):

    # mean_train_losses = np.array([np.mean(performance_metrics[r]['min_train_loss']) for r in fractions])
    # std_train_losses = np.array([np.std(performance_metrics[r]['min_train_loss']) for r in fractions])
    # mean_test_losses = np.array([np.mean(performance_metrics[r]['min_test_loss']) for r in fractions])
    # std_test_losses = np.array([np.std(performance_metrics[r]['min_test_loss']) for r in fractions])
    # mean_train_accs = np.array([np.mean(performance_metrics[r]['max_train_accuracy']) for r in fractions])
    # std_train_accs = np.array([np.std(performance_metrics[r]['max_train_accuracy']) for r in fractions])
    # mean_test_accs = np.array([np.mean(performance_metrics[r]['max_test_accuracy']) for r in fractions])
    # std_test_accs = np.array([np.std(performance_metrics[r]['max_test_accuracy']) for r in fractions])
    # return mean_train_losses, std_train_losses, mean_test_losses, std_test_losses, mean_train_accs, std_train_accs, mean_test_accs, std_test_accs


    results = {}
    all_keys = performance_metrics[list(performance_metrics.keys())[0]].keys()
    for key in all_keys:
        metrics = [np.mean(performance_metrics[r][key]) for r in fractions]
        results[key] = {}
        results[key]['mean'] = np.array([np.mean(performance_metrics[r][key]) for r in fractions])
        results[key]['std'] = np.array([np.std(performance_metrics[r][key]) for r in fractions])
    return results


########################################################################################
######################################################################################## 

def plot_performances_vs_datasize(
    fractions, performance_metrics, do_twin_ax=True,
    # https://matplotlib.org/stable/tutorials/colors/colors.html
    color_1='tab:blue', # #1f77b4
    color_2='tab:red', # #d62728
    figsize=FIGSIZE, linewidth=LINEWIDTH, fontsize=FONTSIZE,
    show_x_label=True, show_y_label_1=True, show_y_label_2=True, 
    log_x=False, log_y_1=False, log_y_2=False, log_y_time=False,
    x_label = f'Training Data Size Fraction',
    show=True, fileName=None, dpf=None,
    ):
    """
    Plot the performance as a function of training data size fraction
    """

    # Calculate mean and standard deviation for each fraction
    fractions = np.array(fractions)
    results = calculate_mean_and_std(performance_metrics, fractions)

    rows = 1
    cols = 2 if do_twin_ax else 3
    # figsize=(6, 4)
    # figsize=(8, 6)
    # figsize=(15, 10)
    fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))

    # Plot performances
    ax = fig.add_subplot(rows, cols, 1)
    if do_twin_ax :
        _, ax1, ax2 = get_twin_axis(ax, color_1, color_2)
    else :
        ax1 = ax
        if ax2 is None : ax2 = ax

    ax1.errorbar(fractions, results['min_train_loss']['mean'], yerr=results['min_train_loss']['std'], fmt='-o', color=color_1, lw=linewidth)
    ax1.errorbar(fractions, results['min_test_loss']['mean'], yerr=results['min_test_loss']['std'], fmt='--o', color=color_1, lw=linewidth)
    if show_x_label : ax1.set_xlabel(x_label, fontsize=fontsize)
    if show_y_label_1 : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
    ax1.tick_params(axis='y', colors=color_1, labelsize='x-large')
    ax1.tick_params(axis='x', labelsize='x-large')

    ax2.errorbar(fractions, results['max_train_accuracy']['mean'], yerr=results['max_train_accuracy']['std'], fmt='-s', color=color_2, lw=linewidth)
    ax2.errorbar(fractions, results['max_test_accuracy']['mean'], yerr=results['max_test_accuracy']['std'], fmt='--s', color=color_2, lw=linewidth)
    #if show_x_label : ax2.set_xlabel(x_label, fontsize=fontsize)
    if show_y_label_2 : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
    ax2.tick_params(axis='y', colors=color_2, labelsize='x-large')
    ax2.tick_params(axis='x', labelsize='x-large')

    # log scale
    if log_x : ax2.set_xscale('log')
    if log_y_1 : ax1.set_yscale('log')
    if log_y_2 : ax2.set_yscale('log')

    # Create a single legend for line styles
    legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Train'),
                      Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='Test')]
    ax1.legend(handles=legend_elements, fontsize=fontsize)

    #return ax1, ax2
    ax.set_title('Model Performance vs Training Data Size', fontsize=fontsize)

   
    # Times vs Training Data Size
    ax = fig.add_subplot(rows, cols, 2 if do_twin_ax else 3)
    _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
    ax.errorbar(fractions, results['min_train_loss_step']['mean'], yerr=results['min_train_loss_step']['std'], fmt='-o', color='tab:blue', lw=linewidth, label='Min Train Loss')
    ax.errorbar(fractions, results['min_test_loss_step']['mean'], yerr=results['min_test_loss_step']['std'], fmt='--o', color='tab:blue', lw=linewidth, label='Min Test Loss')
    ax.errorbar(fractions, results['max_train_accuracy_step']['mean'], yerr=results['max_train_accuracy_step']['std'], fmt='-s', color='tab:red', lw=linewidth, label='Max Train Accuracy') 
    ax.errorbar(fractions, results['max_test_accuracy_step']['mean'], yerr=results['max_test_accuracy_step']['std'], fmt='--s', color='tab:red', lw=linewidth, label='Max Test Accuracy')
    ax.set_title('Training Steps vs Training Data Size', fontsize=fontsize)
    if show_x_label : ax.set_xlabel(x_label, fontsize=fontsize)
    ax.yaxis.set_label_position("right") # Move the y-axis label to the right
    ax.set_ylabel("Training Steps", fontsize=fontsize)
    #ax.yaxis.tick_right() # Move y-tick labels to the right
    ax.tick_params(axis='y', labelsize='x-large', labelright=True, labelleft=False) # Move y-tick labels to the right
    ax.tick_params(axis='x', labelsize='x-large')
    if log_x : ax.set_xscale('log')
    if log_y_time : ax.set_yscale('log')
    ax.legend(fontsize=fontsize)

    # # Adjust layout at the end
    # fig.tight_layout()
    # # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
    # plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)


    if fileName is not None :
        if dpf is None : dpf=DIR_PATH_FIGURES
        os.makedirs(dpf, exist_ok=True)
        plt.savefig(f"{dpf}/{fileName}"  + '.pdf', dpi=300, bbox_inches='tight', format='pdf')

    if show : plt.show()
    else : plt.close()


########################################################################################
######################################################################################## 

def plot_performances_vs_datasize_comparative_1(
    ax, fractions, all_performance_metrics, training=False,
    do_twin_ax=True, ax2=None,
    # https://matplotlib.org/stable/tutorials/colors/colors.html
    color_1='tab:blue', # #1f77b4
    color_2='tab:red', # #d62728
    linewidth=LINEWIDTH, fontsize=FONTSIZE,
    show_x_label=True, show_y_label_1=True, show_y_label_2=True, 
    log_x=False, log_y_1=False, log_y_2=False,
    x_label = f'Training Data Size Fraction'
    ):
    """
    Plot the performance as a function of training data size fraction
    """

    if do_twin_ax :
        _, ax1, ax2 = get_twin_axis(ax, color_1, color_2)
    else :
        ax1 = ax
        if ax2 is None : ax2 = ax
    
    plot_types = ['-s',  '--o', '-.', '-o', '-s']
    plot_types_legend = ['-', '--', '-.']
    plot_types = {scenario : plot_types[i] for i, scenario in enumerate(all_performance_metrics.keys())}
    plot_types_legend = {scenario : plot_types_legend[i] for i, scenario in enumerate(all_performance_metrics.keys())}

    for scenario, performance_metrics in all_performance_metrics.items():

        results = calculate_mean_and_std(performance_metrics, fractions)

        if training :
            ax1.errorbar(fractions, results['min_train_loss']['mean'], yerr=results['min_train_loss']['std'], fmt=plot_types[scenario], color=color_1, lw=linewidth)
        else :
            ax1.errorbar(fractions, results['min_test_loss']['mean'], yerr=results['min_test_loss']['std'], fmt=plot_types[scenario], color=color_1, lw=linewidth)
        if show_x_label : ax1.set_xlabel(x_label, fontsize=fontsize)
        #if show_y_label_1 : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
        if show_y_label_1 and (not training) : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
        ax1.tick_params(axis='y', colors=color_1, labelsize='x-large')
        ax1.tick_params(axis='x', labelsize='x-large')
        #ax1.set_yscale('log')

        if training :
            ax2.errorbar(fractions, results['max_train_accuracy']['mean'], yerr=results['max_train_accuracy']['std'], fmt=plot_types[scenario], color=color_2, lw=linewidth)
        else :
            ax2.errorbar(fractions, results['max_test_accuracy']['mean'], yerr=results['max_test_accuracy']['std'], fmt=plot_types[scenario], color=color_2, lw=linewidth)
        if show_x_label : ax2.set_xlabel(x_label, fontsize=fontsize)
        #if show_y_label_2 : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
        if show_y_label_2 and training : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
        ax2.tick_params(axis='y', colors=color_2, labelsize='x-large')
        ax2.tick_params(axis='x', labelsize='x-large')

    # log scale
    if log_x : ax2.set_xscale('log')
    if log_y_1 : ax1.set_yscale('log')
    if log_y_2 : ax2.set_yscale('log')

    # Create a single legend for line styles
    legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle=plot_types_legend[scenario], label=scenario) for scenario in all_performance_metrics.keys()]
    ax1.legend(handles=legend_elements, fontsize=fontsize)

    return ax1, ax2

########################################################################################
######################################################################################## 

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D, HandlerTuple

#from mpl_toolkits.axes_grid.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from collections import defaultdict
import os
def plot_performances_vs_datasize_comparative_2(
    ax, fractions, all_performance_metrics, training=False,
    do_twin_ax=True, ax2=None,
    # https://matplotlib.org/stable/tutorials/colors/colors.html
    color_1='tab:blue', # #1f77b4
    color_2='tab:red', # #d62728
    linewidth=LINEWIDTH, fontsize=FONTSIZE,
    show_x_label=True, show_y_label_1=True, show_y_label_2=True, 
    log_x=False, log_y_1=False, log_y_2=False,
    x_label = f'Training Data Size Fraction'
    ):
    """
    Plot the performance as a function of training data size fraction
    """

    color_1=color_2='black'
    if do_twin_ax :
        _, ax1, ax2 = get_twin_axis(ax, color_1, color_2)
    else :
        ax1 = ax
        if ax2 is None : ax2 = ax
    
    plot_types = ['s', 'o', 'p', 'd', '*', '>']
    plot_types = {scenario : plot_types[i] for i, scenario in enumerate(all_performance_metrics.keys())}


    color_map = ['tab:red', 'tab:blue', 'tab:green'] # #d62728, #1f77b4, ...
    color_map = {scenario : color_map[i] for i, scenario in enumerate(all_performance_metrics.keys())}

    for scenario, performance_metrics in all_performance_metrics.items():

        results = calculate_mean_and_std(performance_metrics, fractions)

        if training :
            ax1.errorbar(fractions, results['min_train_loss']['mean'], yerr=results['min_train_loss']['std'], fmt=f'-{plot_types[scenario]}', color=color_map[scenario], lw=linewidth)
        else :
            ax1.errorbar(fractions, results['min_test_loss']['mean'], yerr=results['min_test_loss']['std'], fmt=f'-{plot_types[scenario]}', color=color_map[scenario], lw=linewidth)
        if show_x_label : ax1.set_xlabel(x_label, fontsize=fontsize)
        #if show_y_label_1 : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
        if show_y_label_1 and (not training) : ax1.set_ylabel("Loss", color=color_1, fontsize=fontsize)
        ax1.tick_params(axis='y', colors=color_1, labelsize='x-large')
        ax1.tick_params(axis='x', labelsize='x-large')
        #ax1.set_yscale('log')

        if training :
            ax2.errorbar(fractions, results['max_train_accuracy']['mean'], yerr=results['max_train_accuracy']['std'], fmt=f'--{plot_types[scenario]}', color=color_map[scenario], lw=linewidth)
        else :
            ax2.errorbar(fractions, results['max_test_accuracy']['mean'], yerr=results['max_test_accuracy']['std'], fmt=f'--{plot_types[scenario]}', color=color_map[scenario], lw=linewidth)
        if show_x_label : ax2.set_xlabel(x_label, fontsize=fontsize)
        #if show_y_label_2 : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
        if show_y_label_2 and training : ax2.set_ylabel("Accuracy", color=color_2, fontsize=fontsize)
        ax2.tick_params(axis='y', colors=color_2, labelsize='x-large')
        ax2.tick_params(axis='x', labelsize='x-large')

    # log scale
    if log_x : ax2.set_xscale('log')
    if log_y_1 : ax1.set_yscale('log')
    if log_y_2 : ax2.set_yscale('log')

    # Create a single legend for line styles
    lw = linewidth
    legend_elements = [Line2D([0], [0], color='k', lw=lw, linestyle='-', label='Loss'),
                      Line2D([0], [0], color='k', lw=lw, linestyle='--', label='Accuracy')]

    legend_elements += [Line2D([0], [0], color=color_map[scenario], lw=lw, linestyle='-', label=scenario) for scenario in all_performance_metrics.keys()]
    ax1.legend(handles=legend_elements, fontsize=fontsize)
    ax1.legend(handles=legend_elements, fontsize=fontsize)

    return ax1, ax2

########################################################################################
########################################################################################

if __name__ == "__main__":
    
    DIR_PATH_FIGURES="D:/Canada/MILA/UdeM/Cours/6_Fall_2024/grokking/Test_scaling"
    os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

    from data.utils import split_and_create_data_loader, create_data_loader, replace_random_elements
    from data.data_teacher_student import generate_data_teacher_student
    from optimizers.optim import get_optimizer_str
    from trainers.mlp_like_algorithmic_data_trainer import get_loss, eval_model_classification, eval_model_regression
    from trainers.utils import get_all_checkpoints, get_all_checkpoints_per_trials
    from models.mlp import MLP

    args = {"get_loss": get_loss}    
    args['seed'] = 42
    
    # ### Regression
    #args["eval_model"] = eval_model_regression
    #args["criterion_str"] = "square_loss_regression,reduction=mean"
    #args["criterion_str"] = "absolute_loss_regression,reduction=mean"
    
    ### Classifition
    args["eval_model"] = eval_model_classification
    args["criterion_str"] = "cross_entropy_loss,reduction=mean"
    #args["criterion_str"] = "square_loss_classification,apply_softmax=False,k=1.0,M=1.0,reduction=mean"
    #args["criterion_str"] = "absolute_loss_classification,apply_softmax=False,k=1.0,M=1.0,reduction=mean"
    #args["criterion_str"] = "hinge_loss,margin=1.0,squared_hinge_loss=False,reduction=mean"

    ### Data
    args["device"] = 'cpu' # "cuda" if torch.cuda.is_available() else "cpu"
    d, C = 10, 5
    N = 10**2 
    data_seed = 42
    r_train = 0.8 # x100%
    noise_proportion = 0.1
    batch_size = 2**13
    eval_batch_size = 2**13

    X, Y, teacher = generate_data_teacher_student(
        N=N, student_d=d, teacher_d=d, C=C,   
        num_hidden_layers_mlp=1, width_multiplier_mlp=2, 
        #activation = torch.nn.ReLU,  
        activation = torch.nn.Tanh,
        init_scale=1.0,  
        balance=True, normalize=True,
        data_seed=data_seed,
        model_seed_teacher=42,
        device=args["device"],
    )
    print(teacher)

    if "regression" in args['criterion_str']:
        with torch.no_grad() :
            Y = teacher(X)

    # Split
    train_loader, train_loader_for_eval, test_loader = split_and_create_data_loader(
        X, Y, r_train=r_train, batch_size=batch_size, eval_batch_size=eval_batch_size, random_state=0, balance=False)
    X_train, y_train_clean = train_loader.dataset.tensors[0], train_loader.dataset.tensors[1]
    X_test, y_test = test_loader.dataset.tensors[0], test_loader.dataset.tensors[1]
    # Noise
    if not ("regression" in args['criterion_str']) :
        y_train = replace_random_elements(y=y_train_clean, p=noise_proportion, C=C, ensure_different=True, seed=data_seed)
    else :
        y_train = y_train_clean + 0 # TODO (noise)
    # Loader
    args['train_loader'], args['train_loader_for_eval'], args['test_loader'] = create_data_loader(X_train, y_train, X_test, y_test, batch_size, eval_batch_size, verbose=True)

    ### Model
    args["init_scale"] = 1.0
    args["bias_classifier"]=False
    def create_model(args):    
        widths = [d, d, C]
        model = MLP(
            widths, activation_class=None, bias=True, bias_classifier=args["bias_classifier"], dropout=0.0, 
            init_scale=args['init_scale'], init_params=True, last_layer_zero_init=True, seed=None, alpha=1.0, beta=1.0)
        return model
    args["create_model"]=create_model
    
    ## Hyperparams
    learning_rate = 1e-1
    weight_decay = 1e-4
    optimizer_name = "sgd"
    #optimizer_name = "momentum"
    #optimizer_name = "adamw"
    args.update({
        "optimizer_str": get_optimizer_str(optimizer_name, learning_rate, weight_decay, momentum=0.9, beta1=0.9, beta2=0.99), 
        "scheduler_str": "none", 
        "get_exp_name_function" : lambda args : f"id={args['exp_id']}-d={d}-C={C}-rtrain={r_train}-init_scale={args['init_scale']}"
    })

    args.update({
        "n_epochs" : 10**1 * 3,
        "eval_first": 10**1,
        "eval_period": 10**1,
        "print_step": 10**1,
        "save_model_step":10**1,  
        "save_statistic_step":10**1, 
        "early_stopping_str": "monitor=test_accuracy,stopping_threshold=1.0,patience=100",
        "loss_threshod": 1e-6,
        "verbose": True,
        "show": True,
    })

    args['fileName'] = "Linear"
    args['exp_dir'] = f"{DIR_PATH_FIGURES}/{args['fileName']}"
    os.makedirs(args['exp_dir'], exist_ok=True)
    args['exp_id'] = 0

    args['get_other_metrics']=None
    def get_other_metrics(model, X, Y, Y_hat, loss):
        r = {}
        theta = torch.cat([W.data.flatten() for W in model.parameters()])
        r["norm_theta"] = torch.norm(theta, p="fro").item()
        theta_grad = torch.cat([W.grad.flatten() for W in model.parameters()])
        r["norm_grad_theta"] = torch.norm(theta_grad, p="fro").item()
        return r
    args['get_other_metrics'] = get_other_metrics


    ######################################################
    #####################################################
    ######################################################
    #####################################################

    args['run_experiments'] = run_experiments
    args.update({
        'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
        'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
    })

    args.update({
        'T': 2, # Number of trials
        'M': 1, # Number of models per trials
        'fractions': [0.1, 1.0], # Fractions of training data to consider
        #'fractions': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0], # Fractions of training data to consider
        'data_seed': None, # Seed for data selection
    })

    #####################################################

    #performance_metrics = scale_random(args)

    ######################################################

    data_frequencies = np.random.randn((X_train.shape[0]))
    data_frequencies = torch.norm(X_train, p="fro", dim=1).numpy()

    args.update({
        'data_frequencies': data_frequencies, # Data frequencies (same length as the training data)
        'ascending': False, # Whether to sort the data in ascending order or in descending order
        'random_selection': False, # Whether to select the data randomly at each trial or not
    })

    #performance_metrics = scale_order(args)

    #args["scenarios"] = {'Random':'train', 'Ascending':'train'}
    #args["scenarios"] = {'Random':'train', 'Ascending':'train', 'Descending':'train'}
    args["scenarios"] = {'Random':'load', 'Ascending':'load', 'Descending':'load'}
    all_performance_metrics = scale_all(args)
    
    ######################################################
    ######################################################
