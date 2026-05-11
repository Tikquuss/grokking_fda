import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import random

import copy
from tqdm import tqdm
import os
from collections import defaultdict
import inspect
from typing import List, Dict, Tuple, Set, Optional, Union, Any, Callable

try:
    import wandb
except ImportError as e:
    print(e)

# Set the working directory to the parent directory of your top-level package
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from plotters.training_curve import plot_loss_accs
from plotters.utils import get_twin_axis
from optimizers.optim import get_optimizer, configure_optimizers, get_params_from_string
from data.utils import create_data_loader
from trainers.utils import get_all_checkpoints_per_trials
#from features.rank_data import get_feature_count
from trainers.early_stopping import EarlyStopping, EarlyStoppingNone, get_early_stopping

from loss_functions.utils import get_criterion

#import os
DIR_PATH_FIGURES="../figures"
os.makedirs(DIR_PATH_FIGURES, exist_ok=True)

plus_inf = float('inf')
minus_inf = -plus_inf

from plotters.utils import FIGSIZE, LINEWIDTH, FONTSIZE

########################################################################################
########################################################################################

def basic_update_function(model, criterion, optimizer, scheduler, get_loss, X, Y):
    loss, Y_hat = get_loss(model, X, Y, criterion)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # TODO : closure for lbfgs
    optimizer.step(closure=None)
    # scheduler.step() : Batch/Step-based Schedulers (e.g., OneCycleLR, CyclicLR)
    return loss, Y_hat

def train(
    model, train_loader, train_loader_for_eval, test_loader, criterion, optimizer, scheduler, 
    device, n_steps:int,
    get_loss:Callable, eval_model:Callable,
    fileName:str, checkpoint_path:str=None,
    update_function:Callable=basic_update_function,
    get_other_metrics:Callable=None,
    eval_first:int=0,
    eval_period:int=1,
    print_step:int=1,
    save_model_step:int=1,  
    save_statistic_step:int=1,  
    early_stopping:EarlyStopping=EarlyStoppingNone(),
    state_path:str="",
    t_0:int=0,
    loss_threshod:float=1e-6,
     n_decimal = 6,
    verbose=True,
    ):
    """
    model (nn.Module) : The model to train
    train_loader (DataLoader) : Training data loader
    train_loader_for_eval (DataLoader) : Training data loader (for evaluation)
    test_loader (DataLoader) : Test/Val data loader
    criterion (nn.Module) : Loss function
    optimizer (Optimizer) : Optimizer
    scheduler (Scheduler) : Learning rate scheduler
    device (str) : Device (cpu, cuda, cuda:0, etc)
    n_steps (int) : Number of training steps
    get_loss (Callable) : Callable to get the loss
    eval_model (Callable) : Callable to evaluate the model
    fileName (str) : Filename (CNN, MLP, etc.)
    checkpoint_path (str) : Path to save the model checkpoints ("/path/to/experiment")
    update_function (Callable) : Update function
    get_other_metrics (Callable) : Callable for additional metrics, if needed
    eval_first (int) : Number of consecutive evaluation step at the beginning of training
    eval_period (int) : Evaluation frequency
    print_step (int) : Print frequency
    save_model_step (int) : Step interval to save model checkpoints
    save_statistic_step (int) : Step interval to save statistics (train/test loss, accuracy, etc.)
    early_stopping (EarlyStopping) : Early stopping configuration (if applicable)
    state_path (str) : Path to load the model state before training if it exists
    t_0 (int) : Initial step
    loss_threshod (float) : Threshold for loss in the regression case
    verbose (bool) : Verbosity of the training
    show (bool) : Whether to show plots or not
    """

    ##############
    # Checkpoint path
    if checkpoint_path is None : checkpoint_path=DIR_PATH_FIGURES
    os.makedirs(checkpoint_path, exist_ok=True)

    ##############
    # Number of training epochs
    total_epochs = (n_steps + len(train_loader) - 1) // len(train_loader)
    n_steps = total_epochs * len(train_loader)
    
    if verbose :
        print(f"Number of training epochs & steps: {total_epochs} {n_steps}")

    ##############
    # Load the model state if it exists
    if os.path.exists(state_path):
        if verbose : print(f"Loading model state from {state_path}")
        state = torch.load(state_path)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])

    ##############

    all_metrics = defaultdict(lambda: []) # {metric : [value at step 1, ... ]}
    all_metrics["train"] = defaultdict(lambda: []) # {metric : [value at step 1, ... ]}
    all_metrics["test"] = defaultdict(lambda: []) # {metric : [value at step 1, ... ]}
    all_metrics["steps_epoch"] = {}

    ##############

    train_statistics, all_corrects_train = eval_model(model, train_loader_for_eval, criterion, device, loss_threshod)
    for k, v in train_statistics.items() :
        all_metrics["train"][k].append(v)

    test_statistics, all_corrects_test = eval_model(model, test_loader, criterion, device, loss_threshod)
    for k, v in test_statistics.items() :
        all_metrics["test"][k].append(v)

    all_metrics["all_steps"].append(t_0)
    all_metrics["steps_epoch"][t_0] = 0

    # ######################
    other_metrics={}
    # TODO
    if get_other_metrics is not None :
        for i, (batch_x, batch_y) in enumerate(train_loader) :
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            loss, batch_y_hat = get_loss(model, batch_x, batch_y, criterion)
            ##
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            ###
            other_metrics = get_other_metrics(model, batch_x, batch_y, batch_y_hat, loss)
            for k, v in other_metrics.items() :
                all_metrics[k].append(v)
            break
    ######################
    
    STATE_NAME = 'model'
    STATE_NAME = 'state'
    state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
    }
    acc = round(test_statistics['accuracy'], n_decimal)
    loss = round(test_statistics['loss'], n_decimal)
    torch.save(state, f"{checkpoint_path}/{fileName}_{STATE_NAME}_{t_0}_acc={acc}_loss={loss}.pth")
    #torch.save(state, f"{checkpoint_path}/{fileName}-step={t_0}-test_acc={acc}-test_loss={loss}-train_acc={train_statistics['accuracy']}-train_loss={train_statistics['loss']}.pth")

    ##############

    # Tensor to store the first step at which each train/test sample is correctly classified
    # We assume `shuffle=False` in Dataloader, otherwise this can not work
    N_train = len(all_corrects_train)
    N_test = len(all_corrects_test)
    correct_steps_train = torch.full((N_train,), plus_inf)
    correct_steps_test = torch.full((N_test,), plus_inf)
    # Update correct_step tensors
    correct_steps_train[(all_corrects_train == 1) & (correct_steps_train == plus_inf)] = t_0
    correct_steps_test[(all_corrects_test == 1) & (correct_steps_test == plus_inf)] = t_0
    
    ##############

    if verbose :
        to_print = "\n" + " | ".join(f"Train {k} : {v:.6f}" for k, v in train_statistics.items())
        to_print += " | " + " | ".join(f"Test {k} : {v:.6f}" for k, v in test_statistics.items())
        to_print += " | " + " | ".join(f'{k}: {v:.6f}' for k, v in other_metrics.items())
        print(to_print)

    ##############

    cur_step = 1 #+ t_0
    tol_step = 0
    # TODO : KeyboardInterrupt
    for epoch in tqdm(range(1, total_epochs+1), desc="Training (epochs)...", total=total_epochs):
        for i, (batch_x, batch_y) in enumerate(train_loader) :
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            loss, batch_y_hat = update_function(model, criterion, optimizer, scheduler, get_loss, batch_x, batch_y)            
 
            if cur_step in [1, n_steps] or cur_step % eval_period == 0 or cur_step <= eval_first:
                train_statistics, all_corrects_train = eval_model(model, train_loader_for_eval, criterion, device, loss_threshod)
                for k, v in train_statistics.items() :
                    all_metrics["train"][k].append(v)

                test_statistics, all_corrects_test = eval_model(model, test_loader, criterion, device, loss_threshod)
                for k, v in test_statistics.items() :
                    all_metrics["test"][k].append(v)

                all_metrics["all_steps"].append(cur_step+t_0)
                all_metrics["steps_epoch"][cur_step+t_0] = epoch

                if get_other_metrics is not None :
                    other_metrics = get_other_metrics(model, batch_x, batch_y, batch_y_hat, loss)
                    for k, v in other_metrics.items() :
                        all_metrics[k].append(v)
                
                # Update correct_step tensors
                correct_steps_train[(all_corrects_train == 1) & (correct_steps_train == plus_inf)] = cur_step + t_0
                correct_steps_test[(all_corrects_test == 1) & (correct_steps_test == plus_inf)] = cur_step + t_0

                # if args.use_wandb: 
                #     wandb.log(metrics, step=i)

            if  verbose and (cur_step in [1, n_steps] or cur_step%print_step==0) :
                to_print = "\n" + " | ".join(f"Train {k} : {v:.6f}" for k, v in train_statistics.items())
                to_print += " | " + " | ".join(f"Test {k} : {v:.6f}" for k, v in test_statistics.items())
                to_print += " | " + " | ".join(f'{k}: {v:.6f}' for k, v in other_metrics.items())
                print(to_print)

            if cur_step in [1, n_steps] or cur_step%save_model_step==0 or cur_step <= eval_first : 
                #state = model.state_dict()
                state = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict()
                }
                acc = round(test_statistics['accuracy'], n_decimal)
                loss = round(test_statistics['loss'], n_decimal)
                torch.save(state, f"{checkpoint_path}/{fileName}_{STATE_NAME}_{cur_step+t_0}_acc={acc}_loss={loss}.pth")
                #torch.save(state, f"{checkpoint_path}/{fileName}-step={cur_step+t_0}-test_acc={test_statistics['accuracy']}-test_loss={test_statistics['loss']}-train_acc={train_statistics['accuracy']}-train_loss={train_statistics['loss']}.pth")

            if cur_step in [1, n_steps] or cur_step%save_statistic_step==0:
                #to_save = {k:v for k, v in all_metrics.items()}
                to_save = {k: dict(v) if isinstance(v, defaultdict) else v for k, v in all_metrics.items()} # to avoid issues with lambda
                to_save["correct_steps_train"] = correct_steps_train
                to_save["correct_steps_test"] = correct_steps_test
                torch.save(to_save, f"{checkpoint_path}/{fileName}.pth")

            cur_step += 1
            early_stopping(all_metrics)

        # TODO TypeError (ReduceLROnPlateau): step() missing 1 required positional argument: 'metrics'
        scheduler.step() # Epoch-based Schedulers (e.g., StepLR, MultiStepLR, ExponentialLR, ReduceLROnPlateau):

        if early_stopping.step() : break

    state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict()
    }
    acc = round(test_statistics['accuracy'], n_decimal)
    loss = round(test_statistics['loss'], n_decimal)
    torch.save(state, f"{checkpoint_path}/{fileName}_{STATE_NAME}_{cur_step+t_0}_acc={acc}_loss={loss}.pth")
    #torch.save(state, f"{checkpoint_path}/{fileName}-step={cur_step+t_0}-test_acc={test_statistics['accuracy']}-test_loss={test_statistics['loss']}-train_acc={train_statistics['accuracy']}-train_loss={train_statistics['loss']}.pth")

    for k, v in train_statistics.items() : all_metrics["train"][k].append(v)
    for k, v in test_statistics.items() : all_metrics["test"][k].append(v)
    all_metrics["all_steps"].append(cur_step+t_0)
    all_metrics["steps_epoch"][cur_step+t_0] = epoch
    if get_other_metrics is not None :
        for k, v in other_metrics.items() : all_metrics[k].append(v)

    # # Replace inf with an appropriate value
    # correct_steps_train[correct_steps_train == plus_inf] = -11
    # correct_steps_test[correct_steps_test == plus_inf] = -11

    all_metrics["correct_steps_train"]=correct_steps_train
    all_metrics["correct_steps_test"]=correct_steps_test

    #to_save = {k:v for k, v in all_metrics.items()}
    to_save = {k: dict(v) if isinstance(v, defaultdict) else v for k, v in all_metrics.items()} # to avoid issues with lambda
    torch.save(to_save, f"{checkpoint_path}/{fileName}.pth")

    return all_metrics


########################################################################################
########################################################################################

def compute_mean_std_correct_steps(correct_steps, valid_proportion):
    """
    correct_steps : numpy array of shape (N, M)
    * N is the number of data points 
    * M is the number of models
    * Each entry (i, j) of the array content the training step at which the j^th model correctly classify 
    the i^th data point (+inf is the model didn't classify the point correctly).
    
    We want to compute the mean and std correct step for each data point. But we do it naively; 
    then, when a data point is classified incorrectly by one model, the whole mean will be +inf. 
    For datapoint i, if "correct_steps[i]" is less than +inf more than (valid_proportion*100)% of the time, then we compute the 
    average just for non +inf entry. Otherwise, we compute the whole average (which will just give +inf, 
    so we can set it directly to +inf).
    """
    assert 0 <= valid_proportion <= 1

    N = correct_steps.shape[0]

    # Mask to identify entries that are less than plus_inf
    valid_mask = correct_steps < plus_inf
    
    # Calculate the percentage of valid entries for each datapoint
    all_valid_proportion = np.mean(valid_mask, axis=1) # (N,)
    
    # Initialize arrays for the mean and standard deviation
    mean_correct_steps = np.full(N, plus_inf) # (N,)
    std_correct_steps = np.full(N, plus_inf) # (N,)
    
    # Compute mean and std only if the valid percentage is greater than or equal to p
    for i in range(N):
        if all_valid_proportion[i] >= valid_proportion :
            valid_steps = correct_steps[i][valid_mask[i]]
            mean_correct_steps[i] = np.mean(valid_steps)
            std_correct_steps[i] = np.std(valid_steps)
    
    return mean_correct_steps, std_correct_steps


########################################################################################
########################################################################################


def check_integer_and_return(s):
    """
    Checks if the input `s` is an integer or a string that can be cast to an integer.
    
    - If `s` is already an integer, it returns the integer.
    - If `s` is a string that can be cast to an integer, it returns the integer.
    - If `s` is a string but cannot be cast to an integer, it returns `None`.
    
    Parameters:
    s (int or str): The input value to check and possibly convert.
    
    Returns:
    int or None: The integer value if successful, otherwise `None`.
    """
    # Check if it's already an integer
    if isinstance(s, int):
        return s  # Return the integer as is
    
    # If it's a string, check if it can be cast to an integer
    elif isinstance(s, str):
        try:
            # Attempt to convert the string to an integer
            int_value = int(s)
            return int_value  # Return the integer
        except ValueError:
            # If casting to integer fails, return None
            return None

    # If it's neither an integer nor a string, return None
    return None

########################################################################################
########################################################################################

def fix_experiment_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

########################################################################################
########################################################################################


def run_experiments(args) :
    """
    args = {
        "train_loader": DataLoader,  # Training data loader
        "train_loader_for_eval": DataLoader,  # Training data loader (for evaluation)
        "test_loader": DataLoader,  # Test/Val data loader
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
        "state_path": str(default=""), # Path to load the model state before training if it exists
        "t_0": int(default=0),  # Initial step
        "loss_threshod": float(default=1e-6),  # Threshold for loss in the regression case
        "verbose": bool(default=True),  # Verbosity of the training
        "show": bool(default=True),  # Whether to show plots or not
        "log": bool(default=False),  # Whether to plot the loss in log scale or not
    }
    """
    exp_seed = args.get('seed', None)
    if exp_seed is not None :
        fix_experiment_seed(exp_seed)
    verbose = args.get('verbose', True)

    exp_id = args.get('exp_id', None)
    if exp_id is None :
        exp_id = 0
        args['exp_id'] = exp_id
        exp_name = args['get_exp_name_function'](args)

        ## If the experiment id was already use, create another one
        current_id = exp_id
        exp_id_int = check_integer_and_return(current_id)
        args['exp_id'] = current_id if exp_id_int is None else exp_id_int
        i=1
        while os.path.exists(os.path.join(args['exp_dir'], exp_name)):
            args['exp_id'] = f"{current_id}_{i}" if exp_id_int is None else (exp_id_int+i)
            exp_name = args['get_exp_name_function'](args)
            i+=1
    else :
        exp_name = args['get_exp_name_function'](args)

    args['checkpoint_path'] = os.path.join(args['exp_dir'], exp_name)
    os.makedirs(args['checkpoint_path'], exist_ok=True)

    ## Print parameters
    if verbose :
        print("=="*60)
        for k, v in args.items() :
            if k in ["create_model", "get_loss", "eval_model", "get_exp_name_function", "run_experiments", "get_other_metrics"] : continue
            if k in ["X_train", "y_train", "X_test", "y_test", "train_loader", "train_loader_for_eval", "test_loader"] : continue
            print(k, ":", v)
        print("=="*60)

    ## Model
    model = args['create_model'](args)
    
    if type(model) == list or type(model) == tuple :
        if verbose : 
            print("Models :", "\n " + "\n ".join([str(m) for m in model]), "\n")
            n_params = [sum(p.numel() for p in m.parameters() if p.requires_grad) for m in model]
            print(f"Number of model trainable parameters : {n_params}")

        model = [m.to(args['device']) for m in model]

        ## Optimizer & lr schedule 
        parameters = [m.parameters() for i, m in enumerate(model)]
        if type(args['optimizer_str']) != list :
            args['optimizer_str'] = [args['optimizer_str'] for i, m in enumerate(model)]
        else :
            assert len(args['optimizer_str']) == len(model)
            args['optimizer_str'] = [s for i, s in enumerate(args['optimizer_str'])]
        
    else :
        model = model.to(args['device'])
        if verbose : 
            print("Model :", model, "\n")
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Number of model trainable parameters : {n_params}")

        parameters = model.parameters()
    
    ## Optimizer & lr schedule 
    optimizer, scheduler, monitor = configure_optimizers(parameters, s_optim=args['optimizer_str'], s_lr_scheduler=args.get('scheduler_str', ""))

    ## Loss function
    criterion = get_criterion(args['criterion_str']).to(args['device'])
    ## Early stopping
    early_stopping = get_early_stopping(args.get('early_stopping_str', ""))

    ## start wandb
    if args.get('use_wandb', False) :
        run = wandb.init(
            dir=args['checkpoint_path'],
            entity=args['wandb']['entity'], # team name
            project=args['wandb']['project'], # project name
            name=args['wandb'].get('name', exp_name), # A short display name for this run (a random two-word by default)
            config=args.__dict__,
            notes=args['wandb'].get('notes', ""),
            resume=True,
        )

    ## Train
    all_metrics = train(
        model, 
        args['train_loader'], args['train_loader_for_eval'], args['test_loader'], 
        criterion, optimizer, scheduler, 
        device=args['device'], 
        n_steps=args['n_epochs'] * len(args['train_loader']),
        get_loss=args['get_loss'], 
        eval_model=args['eval_model'],
        fileName=args['fileName'], 
        checkpoint_path=f"{args['exp_dir']}/{exp_name}",
        update_function=args.get('update_function', basic_update_function),
        get_other_metrics=args.get('get_other_metrics', None),
        eval_first=args.get('eval_first', 1), 
        eval_period=args.get('eval_period', 1), 
        print_step=args.get('print_step', 1),
        save_model_step=args.get('save_model_step', 1),
        save_statistic_step=args.get('save_statistic_step', 1),
        early_stopping=early_stopping,
        state_path=args.get('state_path', ""),
        t_0=args.get('t_0', 0),
        loss_threshod=args.get('loss_threshod', 1e-6),
        verbose=verbose,
    )

    # end wandb
    if args.get('use_wandb', False) :
        run.finish()

    ###
    rows, cols = 1, 1
    figsize = (6, 4)
    fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
    ax = fig.add_subplot(rows, cols, 1)
    plot_loss_accs(ax, all_metrics["all_steps"], all_metrics["train"]["loss"], all_metrics["test"]["loss"], all_metrics["train"]["accuracy"], all_metrics["test"]["accuracy"], linewidth_1=2.5, linewidth_2=2.5, plot_times=False, log=args.get('log', False))
    
    # # Adjust layout at the end
    # fig.tight_layout()
    # # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
    # plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)
    
    #
    plt.savefig(f"{args['checkpoint_path']}/{args['fileName']}" + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    #if args.get('show', True) :
    if False :
        plt.show()
    else :
        plt.close()

    f = args.get("plot_loss_accs", plot_loss_accs_default)
    f(
        all_metrics, fileName=f"{args['fileName']}_separate", dpf=args['checkpoint_path'], show=args.get('show', True), 
        log_x=args.get('log', False), multiple_runs=False,
        figsize=args.get('figsize', FIGSIZE), linewidth=args.get('linewidth', LINEWIDTH), fontsize=args.get('fontsize', FONTSIZE),
        )

    return args, model, all_metrics
    

########################################################################################
########################################################################################

def train_m_models(args):
    """
    args = {
        "run_experiments": Callable,  # Callable to run the experiments
        "M": int, # Number of models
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
   
    verbose = args.get('verbose', True)
    seed = args.get('seed', None)
    args['show'] = False

    exp_dir = args['exp_dir']

    all_checkpoint_paths = []
    for m in range(args['M']):
        print(f"Model {m+1}/{args['M']}")
        args['exp_id'] = m
        args['seed'] = seed + m if seed is not None else None
        args['train_loader'], args['train_loader_for_eval'], args['test_loader'] = create_data_loader(
            args['X_train'], args['y_train'], args['X_test'], args['y_test'], batch_size=args['batch_size'], eval_batch_size=args['eval_batch_size'], verbose=False) 
        args, model, all_metrics = args.get('run_experiments', run_experiments)(args)
        all_checkpoint_paths.append(args['checkpoint_path'])

    all_models, all_models_per_step, all_statistics = get_all_checkpoints_per_trials(
        all_checkpoint_paths, args['fileName'], 
        args.get('just_files', True), selected_steps=None, best_metric=args.get('best_metric', "accuracy"),
        min_acc=args.get('min_acc', 0.05), max_acc=args.get('max_acc', 0.99), verbose=verbose)

    
    f = args.get("plot_loss_accs", plot_loss_accs_default)
    f(
        all_statistics, fileName=f"{args['fileName']}_separate_m={args['M']}", dpf=exp_dir, show=show, 
        log_x=args.get('log', False), multiple_runs=True,
        figsize=args.get('figsize', FIGSIZE), linewidth=args.get('linewidth', LINEWIDTH), fontsize=args.get('fontsize', FONTSIZE),
        )


    return all_models, all_models_per_step, all_statistics, all_checkpoint_paths

########################################################################################
########################################################################################

def rank_data_experiments(args):
    """
    args = {
        "M": int, # Number of models
        "P" : int, # Number of trials,
        "M" : int, # Number of models per trials
        "S" : int, # Number of chunk
        "n_component" : int, # For PCA
        ## Data
        "X" : torch.Tensor, # Data
        "y" : torch.Tensor, # Labels
        "chunk_seed" : int, # Seed for chunking
        ## Training
        # Same as in train_m_models
        ## Model
        "load_trained" : bool(default=False), # Load trained models or not
        ## Features
        "use_sklearn" : bool(default=True), # Use sklearn or not
        "use_scaler" : bool(default=True),  # Use scaler or not
        "threshold_correlation" : float(default=None), # Threshold for correlation
        "percentile_correlation" : float(default=90), # Percentile for correlation
        "just_max" : bool(default=True), # Just take the max or not for feature frequency
        "threshold_data" : float(default=None), # Threshold for data
        "percentile_data" : float(default=90), # Percentile for data
        "normalizer" : str(default="max"), # Normalizer for data
        "clip" : bool(default=False) # Clip or not
    }
    """

    P = args["P"] # Number of trials
    M = args["M"] # Number of models per trials
    S = args["S"] # Number of chunk
    n_component = args["n_component"] # For PCA
    ## Data
    X, y = args["X"], args["y"] 
    chunk_seed = args["chunk_seed"]
    ## Model
    load_trained = args.get('load_trained', False)
    ## Features
    use_sklearn = args.get('use_sklearn', True) 
    use_scaler = args.get('use_scaler', True)  
    threshold_correlation = args.get('threshold_correlation', None) 
    percentile_correlation = args.get('percentile_correlation', 90) 
    just_max =  args.get('just_max', True) 
    threshold_data = args.get('threshold_data', None) 
    percentile_data = args.get('percentile_data', 90) 
    normalizer = args.get('normalizer', "max")
    clip = args.get('clip', False)

    N = len(X)
    assert N//S >= 2

    ########
    frequencies = np.zeros((N, P), dtype=int) # (N, P)
    correct_steps_train = torch.zeros((N, P, M))#, dtype=int) # (N, P, M)
    correct_steps_test = torch.zeros((N, P, M))#, dtype=int) # (N, P, M)

    for p in range(P):
        # print(f"P {p+1}/{P}")

        # data_indices = torch.arange(N) # deterministic
        rng = None if chunk_seed is None else torch.Generator().manual_seed(chunk_seed + p)
        data_indices = torch.randperm(N, generator=rng)

        # # Split x into S equal-sized chunks chunks
        # assert N % S == 0, "N must be divisible by S for equal-sized chunks"
        # chunks = torch.chunk(data_indices, S)

        # Split x into S chunks, some chunks may be larger by 1 element
        chunk_sizes = [(N // S) + 1 if i < N % S else N // S for i in range(S)]
        chunks = torch.split(data_indices, chunk_sizes)

        for i, current_chunk in enumerate(chunks):
            print(f"P {p+1}/{P}, S {i+1}/{S}")

            exp_dir_tmp=f"{args['exp_dir']}/p={p}_chunk={i}"

            #remaining_chunks = torch.cat([chunk for j, chunk in enumerate(chunks) if j!=i], dim=0)
            remaining_chunks = torch.cat(chunks[:i] + chunks[i+1:], dim=0) # N_train

            X_train, y_train = X[remaining_chunks], y[remaining_chunks] # (N_train, *), (N_train,)
            X_test, y_test = X[current_chunk], y[current_chunk] # (N_test, *), (N_test,)
            
            if load_trained :
                ########## Load trained models
                all_checkpoint_paths = []
                for m in range(args['M']):
                    args['exp_id'] = m
                    exp_name = args['get_exp_name_function'](args)
                    checkpoint_path = f"{args['exp_dir']}/{exp_name}"
                    all_checkpoint_paths.append(checkpoint_path)

                all_models, all_models_per_step, all_statistics = get_all_checkpoints_per_trials(
                    all_checkpoint_paths, args['fileName'], 
                    just_files=True, selected_steps=None, best_metric=args.get('best_metric', "accuracy"),
                    min_acc=args.get('min_acc', 0.05), max_acc=args.get('max_acc', 0.99), verbose=False)
            else :
                ########## Or train M models on (X_train, y_train)
                args.update({
                    'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
                    #'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
                })
                args['show'] = False
                all_models, all_models_per_step, all_statistics = train_m_models(args)
                
            # Use the model of a same training step (the last one)
            all_models = [list_[-1] for list_ in all_models_per_step]
            all_models = [torch.load(f, map_location='cpu') for f in all_models]

            # Compute the feature frequency on (X_test, y_test)
            all_pipelines=None
            all_data_feature_count, interaction_tensor, normalized_all_representations_proj = get_feature_count(
                X_test, y_test, args['eval_batch_size'], all_models, args['device'],
                all_pipelines, n_component, use_sklearn, use_scaler,
                threshold_correlation, percentile_correlation, just_max,
                threshold_data, percentile_data, normalizer, 
                clip,
                exp_dir=exp_dir_tmp, load_correlation=True) # (N_test,), (M, N_test, T), (N_test, K)
            frequencies[current_chunk, p] = all_data_feature_count # (N_test,)

            # Prediction steps
            for i in range(args['M']) :
                correct_steps_test[current_chunk, p, i] = all_statistics[i]["correct_steps_test"] # (N_test,)
                correct_steps_train[remaining_chunks, p, i] = all_statistics[i]["correct_steps_train"] # (N_train,)

    return frequencies, correct_steps_train, correct_steps_test # (N, P), (N, P, M), (N, P, M)


########################################################################################
########################################################################################

def plot_loss_accs_default(
    statistics, fileName=None, dpf=None, show=True, 
    log_x=False, 
    log_y=False,
    multiple_runs=False,
    figsize=FIGSIZE, linewidth=LINEWIDTH, fontsize=FONTSIZE
    ):

    rows = 1
    cols = 3 if ("norm_theta" in statistics.keys() or "norm_grad_theta" in statistics.keys()) else 2
    fig = plt.figure(figsize=(cols * figsize[0], rows * figsize[1]))
    color_1 = 'tab:blue' # #1f77b4
    color_2 = 'tab:red' # #d62728
    
    same_steps = False
    if multiple_runs :
        all_steps = statistics["all_steps"]
        same_steps = all(len(steps) == len(all_steps[0]) for steps in all_steps) # Check if all runs have the same number of steps
        if same_steps :
            all_steps = np.array(all_steps[0]) + 1e-0 # Add 1e-0 to avoid log(0)
        else :
            all_steps = [np.array(steps) + 1e-0 for steps in all_steps] # Add 1e-0 to avoid log(0)
            color_indices = np.linspace(0, 1, len(all_steps))
            colors = plt.cm.viridis(color_indices)
    else :
        all_steps = np.array(statistics["all_steps"]) + 1e-0

    # ax = fig.add_subplot(rows, cols, 1)
    # plot_loss_accs(ax, all_steps, statistics["train"]["loss"], statistics["test"]["loss"], statistics["train"]["accuracy"], statistics["test"]["accuracy"], linewidth_1=2.5, linewidth_2=2.5, plot_times=False, log=log)
    # ax.set_xlabel("", fontsize=15)
    # ax.set_title("Loss & Accuracy", fontsize=fontsize)

    for i, key in enumerate(["accuracy", "loss"]) :
        ax = fig.add_subplot(rows, cols, i+1)
        _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
        if multiple_runs :
            zs = np.array(statistics["train"][key])
            if same_steps :
                zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                #ax.errorbar(all_steps, zs_mean, yerr=zs_std, fmt=f'-', color=color_1, label=f"Train", lw=linewidth)
                ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"Train", lw=linewidth)
                ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
            else :  
                for j, z in enumerate(zs) :
                    ax.plot(all_steps[j], z, '-', color=colors[j], label=f"Train", lw=linewidth/2)

            zs = np.array(statistics["test"][key])
            if same_steps :
                zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                ax.plot(all_steps, zs_mean, '-', color=color_2, label=f"Test", lw=linewidth)
                ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_2, alpha=0.2)
            else :  
                for j, z in enumerate(zs) :
                    ax.plot(all_steps[j], z, '--', color=colors[j], label=f"Test", lw=linewidth/2)

        else :
            ax.plot(all_steps, statistics["train"][key], "-", color=color_1,  label=f"Train", lw=linewidth) 
            ax.plot(all_steps, statistics["test"][key], "-", color=color_2,  label=f"Test", lw=linewidth) 

        if log_x: ax.set_xscale('log')
        if log_y : 
            if key=="loss": ax.set_yscale('log')
        ax.tick_params(axis='y', labelsize='x-large')
        ax.tick_params(axis='x', labelsize='x-large')
        ax.set_xlabel("Training Steps", fontsize=fontsize)
        if key=="accuracy": s = "Accuracy"
        if key=="loss": s = "Loss"
        #ax.set_ylabel(s, fontsize=fontsize)
        ax.set_title(s, fontsize=fontsize)
        if multiple_runs and (not same_steps) :
            legend_elements = [Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Train'),
                            Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='Test')]
            ax.legend(handles=legend_elements, fontsize=fontsize)
        else :
            ax.legend(fontsize=fontsize)

    if "norm_theta" in statistics.keys() or "norm_grad_theta" in statistics.keys() :
        ax = fig.add_subplot(rows, cols, 3)
        _, ax, _ = get_twin_axis(ax=ax, no_twin=True)
        if multiple_runs :
            if "norm_theta" in statistics.keys() :
                zs = np.array(statistics["norm_theta"])
                if same_steps :
                    zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                    ax.plot(all_steps, zs_mean, '-', color=color_1, label=f"Paramater", lw=linewidth)
                    ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_1, alpha=0.2)
                else :
                    for j, z in enumerate(zs) :
                        ax.plot(all_steps[j], z, '-', color=colors[j], label=f"Paramater", lw=linewidth/2)

            if "norm_grad_theta" in statistics.keys() :
                zs = np.array(statistics["norm_grad_theta"])
                if same_steps :
                    zs_mean, zs_std = np.mean(zs, axis=0), np.std(zs, axis=0)
                    ax.plot(all_steps, zs_mean, '-', color=color_2, label=f"Gradient", lw=linewidth)
                    ax.fill_between(all_steps, zs_mean-zs_std, zs_mean+zs_std, color=color_2, alpha=0.2)
                else :
                    for j, z in enumerate(zs) :
                        ax.plot(all_steps[j], z, '--', color=colors[j], label=f"Gradient", lw=linewidth/2)
        else:
            if "norm_theta" in statistics.keys() :
                ax.plot(all_steps, statistics["norm_theta"], "-", color=color_1, label=f"Paramater", lw=linewidth) 
            if "norm_grad_theta" in statistics.keys() : 
                ax.plot(all_steps, statistics["norm_grad_theta"], "-", color=color_2, label=f"Gradient", lw=linewidth) 
        if log_x : ax.set_xscale('log')
        #if log_y : ax.set_yscale('log')
        ax.tick_params(axis='y', labelsize='x-large')
        ax.tick_params(axis='x', labelsize='x-large')
        ax.set_xlabel("Training Steps", fontsize=fontsize)
        #ax.set_ylabel("Norm", fontsize=fontsize)
        ax.set_title("Norm", fontsize=fontsize)
        if multiple_runs and (not same_steps) :
            legend_elements = []
            if "norm_theta" in statistics.keys() :
                legend_elements.append(Line2D([0], [0], color='k', lw=linewidth, linestyle='-', label='Paramater'))
            if "norm_grad_theta" in statistics.keys() :
                legend_elements.append(Line2D([0], [0], color='k', lw=linewidth, linestyle='--', label='Gradient'))
            ax.legend(handles=legend_elements, fontsize=fontsize)
        else :
            ax.legend(fontsize=fontsize)

    # # # Adjust layout at the end
    # fig.tight_layout()
    # # # Adjust spacing manually if needed (left, bottom, right, top, wspace between subplots, hspace between subplots)
    # plt.subplots_adjust(left=0.025, bottom=None, right=0.95, top=None, wspace=0.20, hspace=None)

    if fileName is not None :
        if dpf is None : dpf=DIR_PATH_FIGURES
        os.makedirs(dpf, exist_ok=True)
        plt.savefig(f"{dpf}/{fileName}"  + '.pdf', dpi=300, bbox_inches='tight', format='pdf')

    if show : plt.show()
    else : plt.close()

########################################################################################
########################################################################################

if __name__ == "__main__":
    
    DIR_PATH_FIGURES="D:/Canada/MILA/UdeM/Cours/6_Fall_2024/grokking/Test_Trainer"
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
    args["eval_model"] = eval_model_regression
    args["criterion_str"] = "square_loss_regression,reduction=mean"
    #args["criterion_str"] = "absolute_loss_regression,reduction=mean"
    
    ### Classifition
    # args["eval_model"] = eval_model_classification
    # args["criterion_str"] = "cross_entropy_loss,reduction=mean"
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
        "n_epochs" : 10**2 * 5,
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

    args['log'] = False

    ######################################################
    #####################################################

    show = args.get('show', True)
    args, model, all_metrics = run_experiments(args)

    # # all_models, best_model, best_model_info, all_steps, statistics = get_all_checkpoints(args['checkpoint_path'], args['fileName'], just_files=False, selected_steps=None, best_metric="loss")
    # # print("len(all_steps), all_steps:")
    # # print(len(all_steps), all_steps)
    

    ######################################################
    ######################################################

    # show = args.get('show', True)
    # args['show'] = False

    # args['run_experiments'] = run_experiments
    # args.update({
    #     'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
    #     'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
    # })
    # args.update({"min_acc": 0.05, "max_acc": 0.99, "just_files": True,  "best_metric" : "accuracy"})
    
    # args["M"] = 2
    # all_models, all_models_per_step, statistics, all_exp_ids = train_m_models(args)

    ######################################################
    ######################################################

    # from trainers.scaling import scale_random

    # args['run_experiments'] = run_experiments
    # args.update({
    #     'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
    #     'batch_size': batch_size, 'eval_batch_size': eval_batch_size,
    # })

    # args.update({
    #     'T': 2, # Number of trials
    #     'M': 1, # Number of models per trials
    #     'fractions': [0.1, 1.0], # Fractions of training data to consider
    #     'data_seed': None, # Seed for data selection
    # })

    # performance_metrics = scale_random(args)

    ######################################################
    ######################################################